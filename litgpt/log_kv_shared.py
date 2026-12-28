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


def _fill_deferred_tier(cache, lanes, lengths, source):
    """Before the first shared merge, each group's free slots form one contiguous suffix."""
    from litgpt.log_kv_cache import _ranges_to_index_array, _upload_indices

    used = cache._deferred_tier_used
    capacity = cache.K_max * cache.B
    starts, owners = [], []
    for (b, g, c), n in zip(lanes, lengths):
        group = b * cache.n_groups + g
        offset = used.get(group, 0)
        if offset + n > capacity:
            return False
        starts.append(group * capacity + offset)
        owners.append(c)
        used[group] = offset + int(n)

    slots = _ranges_to_index_array(starts, lengths)
    pages, within = np.divmod(slots, cache.B)
    physical = ((pages + 1) * cache.L_alloc - 1) * cache.B + within
    dst, tags, clusters = _upload_indices(source.device, [physical, slots, np.repeat(owners, lengths)])
    for field in _int8_fields(cache, cache._semantic_flat_level_fields()):
        if field is not None:
            field.index_copy_(0, dst, field.index_select(0, source))
    cache.tier_cluster.view(-1).index_copy_(0, tags, clusters.to(cache.tier_cluster.dtype))
    cache._shared_tier_started = True
    diagnostics = logkv_cache_diagnostics(cache)
    if diagnostics is not None:
        diagnostics.rows["route"]["moved_rows"] += source.numel()
    return True


def _append_tier(cache, tier_lanes, lengths, compact, fused, decisions, replay, *, source=None):
    if cache.tier_insertions is not None:
        cache.tier_insertions += len(source) if source is not None else len(compact[0])
    if cache._deferred_tier_used is not None:
        if (source is not None and getattr(cache, "_phase2_merges", None) is None
                and _fill_deferred_tier(cache, tier_lanes, lengths, source)):
            return
        # Once an ordered job is queued, later writes must follow it until reset.
        cache._deferred_tier_used = None
    if source is not None:
        compact = ladder_rows(cache, cache._semantic_flat_level_fields(), source)
    if fused is None:
        offset = 0
        for lane, size in zip(tier_lanes, lengths):
            _tier(cache, lane, _take(compact, slice(offset, offset + size)), decisions, replay)
            offset += size
    else:
        steps = None if replay is None else next(replay)
        pending = getattr(cache, "_shared_tier_queue", None)
        if steps is None:
            steps = torch.empty((len(compact[0]), 2), dtype=torch.int32, device=compact[0].device)
            decisions.append(steps)
        job = (tier_lanes, lengths, compact, steps, replay is not None)
        if getattr(cache, "_phase2_merges", None) is not None:
            cache._phase2_merges.jobs.append((tier_lanes, lengths, compact[8], steps))
        if pending is None:
            fused.shared_tier_batch(cache, [job])
        else:
            pending.append(job)


def _merge_private(cache, fused, compact, lengths, layout, depth, replay):
    cuts = None if replay is None else next(replay)
    stats = getattr(cache, "beta_cut_stats", None)
    limit = 2 ** (depth + 2)
    if cache.ablation == "fixed_pairs" and replay is None:
        # Use the existing cut application in both Torch and Triton. Two-row tails use sentinel 1.
        cuts = (layout[:, 1] // 2).to(torch.uint8)
    with logkv_timed("route_beta", enabled=replay is None):
        if fused is None:
            return merge_blocks(compact, lengths, cuts=cuts, mass_limit=limit, cut_stats=stats, layout=layout)
        return fused.shared_beta(compact, cuts, limit, stats, layout=layout)


def _roll_private(cache, pending, fields, fused, row_counts):
    """Make room for a fresh L0 only on lanes with a full L0 and more arrivals."""
    from litgpt.log_kv_cache import _upload_indices

    width, capacity = cache.B, cache.L_alloc - 1
    merges, shifts, spills, clear = {}, [], [], []
    for lane, start, stop in pending:
        base = cache._semantic_lane_base(*lane)
        # L0 is always the newest, unmerged page. Beta's asymmetric cuts mean
        # page depth cannot be inferred from individual row weights.
        pages = [0, *cache._deferred_depths.get(lane, ())]
        shift = len(pages)
        if len(pages) < capacity:
            cache._set_semantic_level_count(*lane, len(pages), width)
        else:
            # Depths increase with age. Take the oldest two of the first run
            # containing a pair, or spill the oldest page when all are unique.
            shift = next((i for i in range(len(pages) - 1) if pages[i] == pages[i + 1]), None)
            if shift is None:
                shift = len(pages) - 1
                spills.append((lane, base + shift * width))
                pages.pop()
            else:
                depth = pages[shift]
                while shift + 2 < len(pages) and pages[shift + 2] == depth:
                    shift += 1
                merges.setdefault(depth, []).append((lane, base + shift * width))
                pages[shift:shift + 2] = [depth + 1]
        page = base // width
        shifts.extend(range(page, page + shift))
        # A complete next write overwrites all of L0. A5 may leave an odd tail empty.
        if stop - start < width or cache.ablation == "deferred_flat":
            clear.append(page)
        cache._deferred_depths[lane] = pages
        cache._set_semantic_level_count(*lane, 0, 0)

    device = fields[0].device
    for depth, jobs in merges.items():
        # Physical indices increase toward older pages. Beta consumes oldest first.
        src = [(p, p + width) for _, base in jobs for p in (base + width, base)]
        lengths = np.full(len(jobs), 2 * width, dtype=np.int64)
        layout = make_layout(lengths, "cpu").numpy().ravel()
        take, dst, metadata = cache._semantic_index_tensors(device, src, src[::2], extra=layout)
        compact = ladder_rows(cache, fields, take)
        layout = metadata.view(-1, 3)
        stage, cuts = _merge_private(cache, fused, compact, lengths, layout, depth, None)
        if getattr(cache, "_phase2_merges", None) is not None:
            cache._phase2_merges.beta(compact, stage, layout, cuts, [lane for lane, _ in jobs], lengths)
        del compact
        store_rows(cache, fields, dst, stage)
        del stage
        if row_counts is not None:
            row_counts["computed_rows"] += dst.numel()
    if spills:
        (take,) = cache._semantic_index_tensors(device, [(p, p + width) for _, p in spills])
        _append_tier(cache, [lane for lane, _ in spills], [width] * len(spills),
                     None, fused, [], None, source=take)

    # Shift only pages newer than the merge, copying codes and scales verbatim.
    if not shifts and not clear:
        return
    move, empty = _upload_indices(device, [np.asarray(shifts, dtype=np.int64), np.asarray(clear, dtype=np.int64)])
    dst = move + 1
    for i, field in enumerate(_int8_fields(cache, fields)):
        if field is not None:
            field = field.view(-1, width, *field.shape[1:])
            if move.numel():
                field.index_copy_(0, dst, field.index_select(0, move))
            if clear and (fused is None or i >= len(fields)):
                field.index_fill_(0, empty, 0)
    if clear and fused is not None:
        fused.clear(fields, None, empty * width, width)
    if row_counts is not None:
        row_counts["moved_rows"] += move.numel() * width


def _int8_fields(cache, fields):
    return (*fields, cache.level_k_scale.flatten(0, 4), cache.level_v_scale.flatten(0, 4))


def _push_flat(cache, fields, lanes, bases, lengths, stage, fused, row_counts):
    """Treat full upper pages as one FIFO. Only rows leaving the FIFO need decoding."""
    width = cache.B
    # Within each lane pages run oldest to newest, each page in ascending row order.
    starts = bases[:, None] + np.arange(cache.L_alloc - 2, 0, -1) * width
    ends = starts + width
    src = np.stack((starts, ends), axis=-1)
    dst = src.copy()
    src[:, 0, 0] += lengths
    dst[:, -1, 1] -= lengths
    spill = np.stack((starts[:, 0], src[:, 0, 0]), axis=-1)
    tail = np.stack((dst[:, -1, 1], ends[:, -1]), axis=-1)
    take, move, keep, write = cache._semantic_index_tensors(stage[0].device, spill, src, dst, tail)
    _append_tier(cache, lanes, lengths, None, fused, [], None, source=take)
    if move.numel():
        for field in _int8_fields(cache, fields):
            if field is not None:
                field.index_copy_(0, keep, field.index_select(0, move))
    store_rows(cache, fields, write, stage)
    if row_counts is not None:
        row_counts["moved_rows"] += move.numel() + write.numel()


def _append_deferred(cache, lanes, counts, block, fields, fused, row_counts):
    """Fill private pages before merging. Return saturated flat lanes to A5 in input order."""
    flat = cache.ablation == "deferred_flat"
    device = block[0].device
    starts = np.cumsum(counts) - counts
    active = [(lane, int(start), int(start + n)) for lane, start, n in zip(lanes, starts, counts) if n]
    fifo = []
    while active:
        src, dst, pending = [], [], []
        for lane, start, stop in active:
            depths = cache._deferred_depths.get(lane, ())
            if flat and len(depths) == cache.L_alloc - 2 and all(depths):
                fifo.append((lane, start, stop))
                continue
            filled = cache._semantic_level_count(*lane, 0)
            n = min(stop - start, cache.B - filled)
            if n:
                offset = cache._semantic_lane_base(*lane) + filled
                src.append((start, start + n))
                dst.append((offset, offset + n))
                cache._set_semantic_level_count(*lane, 0, filled + n)
            if start + n < stop:
                pending.append((lane, start + n, stop))
        if src:
            if sum(b - a for a, b in src) == len(block[0]):
                (write,) = cache._semantic_index_tensors(device, dst)
                store_rows(cache, fields, write, block)
            else:
                take, write = cache._semantic_index_tensors(device, src, dst)
                store_rows(cache, fields, write, _take(block, take))
            if row_counts is not None:
                row_counts["moved_rows"] += write.numel()
        if pending:
            _roll_private(cache, pending, fields, fused, row_counts)
        active = pending
    if fifo:
        if len(fifo) == len(lanes) and sum(b - a for _, a, b in fifo) == len(block[0]):
            return lanes, counts, block
        fifo.sort(key=lambda job: job[1])
        (take,) = cache._semantic_index_tensors(device, [(a, b) for _, a, b in fifo])
        return [lane for lane, _, _ in fifo], [b - a for _, a, b in fifo], _take(block, take)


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

    if cache._deferred_depths is not None:
        tail = _append_deferred(cache, lanes, counts, block, fields, fused, row_counts)
        if tail is None:
            return
        lanes, counts, block = tail

    stage = block
    active = np.flatnonzero(counts)
    lengths = np.asarray(counts, dtype=np.int64)[active]
    bases = np.asarray([cache._semantic_lane_base(*lane) for lane in lanes], dtype=np.int64)
    for ell in range(cache.L_alloc - 1):
        if not len(active):
            break
        if ell == 1 and cache.ablation == "deferred_flat" and lengths.max() <= cache.B:
            return _push_flat(cache, fields, [lanes[i] for i in active], bases[active], lengths,
                              stage, fused, row_counts)
        top = ell == cache.L_alloc - 2
        # A5 uses the same physical pages above level 0 as one FIFO of first-stage summaries.
        merge = not top and (ell == 0 or cache.ablation not in ("single_stage", "deferred_flat"))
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
            _append_tier(cache, tier_lanes, lengths, compact, fused, decisions, replay)
            break
        if not merge:
            stage = compact
            continue
        layout = metadata[order.size:].view(-1, 3)
        stage, cuts = _merge_private(cache, fused, compact, lengths, layout, ell, replay)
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
