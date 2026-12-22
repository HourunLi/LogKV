"""Private Beta ladders and a fixed-capacity top tier shared by the clusters of each KV group."""
import numpy as np
import torch

from litgpt.beta_log_kv import make_layout, merge_blocks
from litgpt.log_kv_int8 import ladder_rows, store_rows
from litgpt.log_kv_timing import logkv_cache_diagnostics, logkv_timed


def _cat(a, b):
    return tuple(torch.cat((x, y)) if x is not None else None for x, y in zip(a, b))


def _take(block, idx):
    return tuple(x[idx] if x is not None else None for x in block)


def tier_stats(caches):
    """Snapshot after a request, outside the timed forward. Each merge frees exactly one slot."""
    first = caches[0]
    tags = torch.stack([cache.tier_cluster for cache in caches]).flatten(0, -2).cpu().numpy()
    # Slot owner -1 denotes unused space. Physical slot indices need not match the owner.
    rows = np.stack([np.bincount(row + 1, minlength=first.K_max + 1)[1:] for row in tags])
    inserted = sum(cache.tier_insertions for cache in caches)
    return dict(requests=1, clusters=rows.size, over_quota=int((rows > first.B).sum()),
                insertions=inserted, merges=inserted - int(rows.sum()))


def _tier_plan(tags, weights, ages, cluster, new_weights, new_ages, *, quota=None):
    """Choose same-cluster neighbours in age order, keeping physical slots stable."""
    steps = []
    free = [i for i in reversed(range(len(tags))) if tags[i] < 0]
    if quota is not None:
        # Keep the same physical free-slot order until this owner exhausts its quota.
        room = quota - tags.count(cluster)
        free = free[-room:] if room > 0 else []
    for w, age in zip(new_weights, new_ages):
        left = -1
        if free:
            slot = free.pop()
        else:
            candidates = range(len(tags)) if quota is None else (i for i, tag in enumerate(tags) if tag == cluster)
            ordered = sorted(candidates, key=lambda i: (tags[i], ages[i], i))
            _, _, left, slot = min((weights[a] + weights[b], ages[a], a, b)
                                   for a, b in zip(ordered, ordered[1:]) if tags[a] == tags[b])
            if weights[left] == 0:
                ages[left] = ages[slot]
            weights[left] += weights[slot]
        tags[slot], weights[slot], ages[slot] = cluster, w, age
        steps.append((left, slot))
    return steps


def _tier(cache, lane, rows, plans, replay, *, observe_merge=None):
    b, g, c = lane
    fields = cache._semantic_flat_level_fields()
    device = rows[0].device
    top = cache.L_alloc - 1

    def physical(slot):
        cluster, offset = divmod(slot, cache.B)
        return cache._semantic_lane_base(b, g, cluster) + top * cache.B + offset
    if replay is None:
        tags = cache.tier_cluster[b, g].tolist()
        weights = cache.level_w[b, g, :, top].flatten().tolist()
        ages = cache.level_p_lo[b, g, :, top].flatten().tolist()
        steps = _tier_plan(tags, weights, ages, c, rows[2].tolist(), rows[8].tolist(),
                           quota=cache.B if cache.ablation == "fixed_top" else None)
        plans.append(steps)
        if getattr(cache, "_phase2_merges", None) is not None:
            cache._phase2_merges.jobs.append(([lane], [len(steps)], rows[8], steps))
    else:
        steps = next(replay)
    if len(steps) != len(rows[0]):
        raise RuntimeError("shared tier replay length mismatch")
    diagnostics = logkv_cache_diagnostics(cache)
    if diagnostics is not None:
        counts = diagnostics.rows["route" if replay is None else "replay"]
        counts["computed_rows"] += sum(left >= 0 for left, _ in steps)
        counts["moved_rows"] += len(steps)
    start = 0
    for i in range(len(steps) + 1):
        if i < len(steps) and steps[i][0] < 0:
            continue
        if i > start:
            slots = [slot for _, slot in steps[start:i]]
            dst = torch.tensor([physical(s) for s in slots], device=device)
            store_rows(cache, fields, dst, _take(rows, slice(start, i)))
            cache.tier_cluster[b, g, slots] = c
        if i < len(steps):
            left, slot = steps[i]
            a, z = physical(left), physical(slot)
            pair = ladder_rows(cache, fields, [a, z])
            if observe_merge is not None:
                observe_merge(int(cache.tier_cluster[b, g, left]), pair)
            if cache._copy_candidates is not None:
                from litgpt.log_kv_copy_pool import collect_tier_pair

                collect_tier_pair(cache, b, g, pair)
            merged = cache._semantic_merge_block_pairs(pair)
            store_rows(cache, fields, torch.tensor([a], device=device), merged)
            store_rows(cache, fields, torch.tensor([z], device=device), _take(rows, slice(i, i+1)))
            cache.tier_cluster[b, g, slot] = c
        start = i + 1
    if len(rows[0]):
        cache._shared_tier_started = True


def append_bplus(cache, lanes, counts, block):
    """Divert the first B archived rows of each fixed owner, leaving centroid inputs intact."""
    from litgpt.log_kv_cache import _fused_on, _triton_updates, _upload

    # While an owner has quota, it has never written a private row. Even
    # Alpha's sorted level-0 reinsertion therefore contains only new arrivals
    # for that lane. Once exhausted it can never divert an old row.
    direct, sizes, private, lengths = [], [], [], []
    mask = np.zeros(len(block[0]), dtype=bool)
    start = 0
    for lane, n in zip(lanes, counts):
        remaining = cache._bplus_remaining.get(lane, 0)
        take = min(remaining, n)
        if take:
            direct.append(lane)
            sizes.append(take)
            mask[start:start + take] = True
            if take == remaining:
                del cache._bplus_remaining[lane]
            else:
                cache._bplus_remaining[lane] = remaining - take
        if n > take:
            private.append(lane)
            lengths.append(n - take)
        start += n
    if not direct:
        return append_shared(cache, lanes, counts, block)

    device = block[0].device
    fused = _triton_updates() if _fused_on(device) else None
    indices = _upload(np.concatenate((np.flatnonzero(mask), np.flatnonzero(~mask))), device)
    count = sum(sizes)
    rows = _take(block, indices[:count])
    if fused is None:
        offset = 0
        for lane, n in zip(direct, sizes):
            _tier(cache, lane, _take(rows, slice(offset, offset + n)), [], None)
            offset += n
    else:
        # Preserve seed -> joins -> ordinary overflow order within the flush.
        steps = torch.empty((count, 2), dtype=torch.int32, device=device)
        job = (direct, sizes, rows, steps, False)
        pending = getattr(cache, "_shared_tier_queue", None)
        if pending is None:
            fused.shared_tier_batch(cache, [job])
        else:
            pending.append(job)
    if private:
        append_shared(cache, private, lengths, _take(block, indices[count:]))


def append_shared(cache, lanes, counts, block, replay_data=None):
    """Save writes' source rows and discrete decisions. Recompute only arithmetic in replay."""
    record = cache._update_actions is not None
    decisions = []
    replay = iter(replay_data) if replay_data is not None else None
    if cache._replaying_updates and replay is None:
        raise RuntimeError("missing shared ladder decisions")
    diagnostics = logkv_cache_diagnostics(cache)
    row_counts = diagnostics.rows["route" if replay is None else "replay"] if diagnostics is not None else None
    if row_counts is not None:
        row_counts["appends"] += 1
        row_counts["computed_rows"] += block[0].size(0)
    if record:
        with logkv_timed("route_update_record"):
            saved = tuple(cache._active_updates.save(x) if x is not None else None for x in block)

    from litgpt.log_kv_cache import _fused_on, _triton_updates
    fused = _triton_updates() if _fused_on(block[0]) else None
    fields = cache._semantic_flat_level_fields()

    stage = block
    active = np.flatnonzero(counts)
    lengths = np.asarray(counts, dtype=np.int64)[active]
    bases = np.asarray([cache._semantic_lane_base(*lane) for lane in lanes], dtype=np.int64)
    for ell in range(cache.L_alloc - 1):
        if not len(active):
            break
        top = ell == cache.L_alloc - 2
        # A5 uses the same physical pages above level 0 as one FIFO of first-stage summaries.
        merge = not top and (ell == 0 or cache.ablation != "single_stage")
        first = bases[active] + ell * cache.B
        filled = np.array([cache._semantic_level_count(*lanes[i], ell) for i in active])
        excess = np.maximum(0, filled + lengths - cache.B)
        carry = 2 * ((excess + 1) // 2) if merge else excess
        # Only overflowing lanes need old storage. Other lanes append straight to the tail.
        old = np.where(excess > 0, filled, 0)
        pool_len = lengths + old
        start = np.cumsum(pool_len) - pool_len
        kept = pool_len - carry
        dst = first + filled - old
        n_old = int(old.sum())
        order = np.empty(0, dtype=np.int64)
        if n_old:
            # Address the concatenation [all old rows | all new rows] in lane order.
            owner = np.repeat(np.arange(len(active)), pool_len)
            within = np.arange(pool_len.sum()) - start[owner]
            order = np.where(within < old[owner], (np.cumsum(old) - old)[owner] + within,
                             n_old + (np.cumsum(lengths) - lengths)[owner] + within - old[owner])
        over = carry > 0
        compact_lengths = carry[over]
        extra = order
        if merge and compact_lengths.size:
            layout_cpu = make_layout(compact_lengths, "cpu").numpy().ravel()
            extra = np.concatenate((order, layout_cpu)) if order.size else layout_cpu

        def spans(lo, size):
            return np.stack((lo, lo + size), axis=1)

        stored, take, survive, write, clear, metadata = cache._semantic_index_tensors(
            stage[0].device, spans(first, old), spans(start, carry), spans(start + carry, kept),
            spans(dst, kept), spans(dst + kept, np.maximum(0, first + filled - dst - kept)), extra=extra)
        if n_old:
            pool = _take(_cat(ladder_rows(cache, fields, stored), stage), metadata[:order.size])
        else:
            pool = stage
        store_rows(cache, fields, write, _take(pool, survive))
        if row_counts is not None:
            row_counts["moved_rows"] += write.numel()
        if clear.numel():
            for target in fields:
                if target is not None:
                    target.index_fill_(0, clear, 0)
        cache._set_semantic_level_counts(lanes, active, ell, filled + lengths - carry)
        if not take.numel():
            break
        compact = _take(pool, take)
        active, lengths = active[over], compact_lengths
        if top:
            tier_lanes = [lanes[i] for i in active]
            if cache.tier_insertions is not None:
                cache.tier_insertions += len(compact[0])
            if fused is None:
                offset = 0
                for lane, size in zip(tier_lanes, lengths):
                    _tier(cache, lane, _take(compact, slice(offset, offset + size)), decisions, replay)
                    offset += size
            else:
                steps = None if replay is None else next(replay)
                pending = getattr(cache, "_shared_tier_queue", None)
                if steps is None:
                    steps = torch.empty((len(compact[0]), 2), dtype=torch.int32, device=take.device)
                    decisions.append(steps)
                job = (tier_lanes, lengths, compact, steps, replay is not None)
                if getattr(cache, "_phase2_merges", None) is not None:
                    cache._phase2_merges.jobs.append((tier_lanes, lengths, compact[8], steps))
                if pending is None:
                    fused.shared_tier_batch(cache, [job])
                else:
                    pending.append(job)
            break
        if not merge:
            stage = compact
            continue
        cuts = None if replay is None else next(replay)
        stats = getattr(cache, "beta_cut_stats", None)
        limit = 2 ** (ell + 2)
        layout = metadata[order.size:].view(-1, 3)
        if cache.ablation == "fixed_pairs" and replay is None:
            # Use the existing cut application in both Torch and Triton. Two-row tails use sentinel 1.
            cuts = (layout[:, 1] // 2).to(torch.uint8)
        with logkv_timed("route_beta", enabled=replay is None):
            if fused is None:
                stage, cuts = merge_blocks(compact, lengths, cuts=cuts, mass_limit=limit, cut_stats=stats, layout=layout)
            else:
                stage, cuts = fused.shared_beta(compact, cuts, limit, stats, layout=layout)
        if getattr(cache, "_phase2_merges", None) is not None:
            cache._phase2_merges.beta(compact, stage, layout, cuts, [lanes[i] for i in active], lengths)
        if row_counts is not None:
            row_counts["computed_rows"] += stage[0].size(0)
        if cache._copy_candidates is not None:
            from litgpt.log_kv_copy_pool import collect_beta

            collect_beta(cache, compact, stage, layout, cuts, [lanes[i] for i in active], lengths)
        if replay is None:
            decisions.append(cuts)
        lengths = lengths // 2
    if record:
        with logkv_timed("route_update_record"):
            refs = [cache._active_updates.save(x, owned=True) if torch.is_tensor(x) else x for x in decisions]
            cache._update_actions.append(("shared", (tuple(lanes), tuple(counts), refs), saved))
    if replay is not None and next(replay, None) is not None:
        raise RuntimeError("unused shared ladder replay decision")
