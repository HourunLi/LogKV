"""Private Beta ladders and a fixed-capacity top tier shared by the clusters of each KV group."""
import os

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


def _oldest_pair(depths):
    """Pages are newest first. Pick the oldest pair at the shallowest repeated depth."""
    for i in range(len(depths) - 1):
        if depths[i] == depths[i + 1]:
            while i + 2 < len(depths) and depths[i + 2] == depths[i]:
                i += 1
            return i
    return None


def _roll_borrowed(cache, lane, depths, oldest, moves, merges):
    """Include this owner's older shared pages before recursing in its private ladder."""
    b, g, c = lane
    pool = cache._borrowed_pages.setdefault((b, g), {})
    if pool is None:
        return False
    owned = [slot for slot in reversed(pool) if pool[slot][0] == c]
    combined = depths + [pool[slot][1] for slot in owned]
    pair = _oldest_pair(combined)
    if len(pool) < cache.K_max and (cache._borrow_exact_pages or pair is None or combined[pair] > 0):
        # Reserve before the next lane. Exact-first also defers the first Beta pass.
        slot = next(i for i in range(cache.K_max) if i not in pool)
    elif pair is None:
        # All depths are distinct and the group is full. From the first row-wise
        # spill on, top pages can mix owners and the ordinary DH tier takes over.
        cache._borrowed_pages[b, g] = None
        return False
    elif pair + 1 < len(depths):
        return False
    else:
        # Keep the merged page at the older address. Refill a vacated shared
        # page with the oldest private page, preserving chronological order.
        j = pair - len(depths)
        older = owned[j + 1]
        def offset(i):
            return cache._semantic_lane_base(b, g, i) + (cache.L_alloc - 1) * cache.B

        newer = oldest if j < 0 else offset(owned[j])
        depth = combined[pair]
        merges.setdefault(depth, []).append((lane, (offset(older), newer), 0, cache.B))
        pool[older] = (c, depth + 1)
        if j < 0:
            depths.pop()
            return True
        slot = owned[j]
        del pool[slot]
    pool[slot] = (c, depths.pop())
    moves.append((oldest // cache.B, (b * cache.n_groups + g) * cache.K_max + slot, c))
    return True


def _page_ranges(pages, width, start, stop):
    """Physical slices of [start, stop) in oldest-to-newest page order."""
    while start < stop:
        page, offset = divmod(start, width)
        n = min(stop - start, width - offset)
        yield pages[page] + offset, pages[page] + offset + n
        start += n


def _roll_partial(cache, lane, depths, physical, wanted, merges, spills):
    """Use a full DH ladder as one ordered buffer until a page of arrivals is complete."""
    b, g, c = lane
    width, capacity = cache.B, len(depths)
    progress = cache._on_demand_summaries
    pool = cache._borrowed_pages.setdefault((b, g), {})
    if lane not in progress and pool is not None and len(pool) < cache.K_max:
        return False  # Borrow a free page first.

    base = cache._semantic_lane_base(*lane)
    pages = (base + physical[:capacity] * width).tolist()
    owned = [i for i in reversed(pool) if pool[i][0] == c] if pool else []
    combined = depths + [pool[i][1] for i in owned]
    pair, done = progress[lane] if lane in progress else (_oldest_pair(combined), 0)
    n = min(wanted, width - done)
    if pair is None or pair + 1 >= len(combined):
        # Another owner can switch this group to row-wise storage mid-pair.
        # The remaining oldest private rows then drain to the tier one at a time.
        cache._borrowed_pages[b, g] = None
        pair = None
        spills.append((lane, pages[::-1], n))
    else:
        if pair + 1 >= capacity:
            pages.extend(cache._semantic_lane_base(b, g, i) + capacity * width for i in owned)
            if cache.tier_insertions is not None:
                cache.tier_insertions += n
        depth = combined[pair]
        merges.setdefault(depth, []).append((lane, pages[pair + 1::-1], done, n))

    cache._set_semantic_level_count(*lane, 0, width - n)
    if done + n < width:
        progress[lane] = (pair, done + n)
    else:
        # Until this boundary the physical pages may mix depths. Commit the same
        # logical change as an aligned DH roll, keeping the shifted pages in place.
        progress.pop(lane)
        if pair is None:
            depths.pop()
            cache._deferred_depths[lane] = depths
        else:
            combined[pair:pair + 2] = [depth + 1]
            cache._deferred_depths[lane] = combined[:capacity - 1]
            for slot, level in zip(owned, combined[capacity - 1:]):
                pool[slot] = (c, level)
    return True


def _store_private(cache, fields, dst, rows, fused, ranges):
    from litgpt.log_kv_cache import _ALL_ON_DEMAND, _fused_on

    if (fused is not None and os.getenv("LOGKV_FUSED_LADDER_STORE") == "1" and _fused_on(dst)
            and cache.ablation == _ALL_ON_DEMAND and cache.alpha_swap_policy == "p3"
            and cache.real_int8 and cache.sim_round_ladder is None
            and not cache.allocate_second_order and not torch.is_grad_enabled()
            and fused._store_private_rows(cache, fields, dst, rows, ranges)):
        cache.inference_kernels.add("LOGKV_FUSED_LADDER_STORE")
        return
    store_rows(cache, fields, dst, rows)


def _roll_private(cache, pending, fields, fused, row_counts):
    """Make room in L0 only on lanes with a full L0 and more arrivals."""
    from litgpt.log_kv_cache import _ALL_ON_DEMAND, _upload

    width, capacity = cache.B, cache.L_alloc - 1
    merges, spills, clear, moves = {}, [], [], []
    progress = cache._on_demand_summaries
    for lane, start, stop in pending:
        base = cache._semantic_lane_base(*lane)
        physical = cache._deferred_pages[lane]
        # L0 is always the newest, unmerged page. Beta's asymmetric cuts mean
        # page depth cannot be inferred from individual row weights.
        depths = [0, *cache._deferred_depths.get(lane, ())]
        # Finish a mixed page before borrowing, even if another owner has freed a slot.
        done = progress.get(lane, 0) if progress is not None else 0
        if len(depths) < capacity:
            reuse = len(depths)
            cache._set_semantic_level_count(*lane, reuse, width)
        elif (cache._all_on_demand and (done or stop - start < width)
              and _roll_partial(cache, lane, depths, physical, stop - start, merges, spills)):
            continue
        elif (not done and cache._borrowed_pages is not None
              and (cache._borrow_exact_pages or capacity == 1 or depths[1] > 0)
              and _roll_borrowed(cache, lane, depths, base + physical[capacity - 1] * width, moves, merges)):
            reuse = capacity - 1
            if cache.tier_insertions is not None:
                cache.tier_insertions += width
        else:
            reuse = _oldest_pair(depths)
            if reuse is None:
                reuse = capacity - 1
                spills.append((lane, (base + physical[reuse] * width,), width))
                depths.pop()
            else:
                depth = depths[reuse]
                older = base + physical[reuse + 1] * width
                newer = base + physical[reuse] * width
                if reuse == 0 and progress is not None:
                    # [done summaries | unmerged rows] spans both pages. Beta frees
                    # just enough space for the next append, keeping L0 unmerged.
                    n = min(stop - start, width - done)
                    merges.setdefault(depth, []).append((lane, (older, newer), done, n))
                    cache._set_semantic_level_count(*lane, 0, width - n)
                    if done + n == width:
                        progress.pop(lane, None)
                        cache._deferred_depths[lane][0] = 1
                    else:
                        progress[lane] = done + n
                    continue
                merges.setdefault(depth, []).append((lane, (older, newer), 0, width))
                depths[reuse:reuse + 2] = [depth + 1]
        # Keep the result in the older page and recycle the free page as logical L0.
        cache._deferred_pages_dirty = True
        free = physical[reuse]
        physical[1:reuse + 1] = physical[:reuse]
        physical[0] = free
        # A complete next write overwrites all of L0. A5 may leave an odd tail empty.
        if stop - start < width or cache.ablation == "deferred_flat":
            clear.append(base // width + free)
        cache._deferred_depths[lane] = depths
        cache._set_semantic_level_count(*lane, 0, 0)

    device = fields[0].device
    private = (fused is not None and cache.ablation == _ALL_ON_DEMAND and cache.real_int8
               and not torch.is_grad_enabled() and not cache.allocate_second_order)
    mover = fused if private and os.getenv("LOGKV_FUSED_LADDER_MOVE") == "1" else None
    for depth, jobs in merges.items():
        src, dst, move, keep = [], [], [], []
        for lane, pages, done, n in jobs:
            src.extend(_page_ranges(pages, width, done, done + 2 * n))
            dst.append((pages[0] + done, pages[0] + done + n))
            if n < width:
                end = len(pages) * width
                move.extend(_page_ranges(pages, width, done + 2 * n, end))
                keep.extend(_page_ranges(pages, width, done + n, end - n))
        lengths = np.asarray([2 * job[-1] for job in jobs], dtype=np.int64)
        layout = make_layout(lengths, "cpu").numpy().ravel()
        take, write, move_idx, keep_idx, metadata = cache._semantic_index_tensors(
            device, src, dst, move, keep, extra=layout)
        # The page ranges let us validate indices without synchronizing the device.
        if private and os.getenv("LOGKV_FUSED_LADDER_READ") == "1":
            compact = fused._gather_private_rows(cache, fields, take, src)
        else:
            compact = ladder_rows(cache, fields, take)
        layout = metadata.view(-1, 3)
        stage, cuts = _merge_private(cache, fused, compact, lengths, layout, depth, None)
        if getattr(cache, "_phase2_merges", None) is not None:
            cache._phase2_merges.beta(compact, stage, layout, cuts, [job[0] for job in jobs], lengths)
        del compact
        _store_private(cache, fields, write, stage, fused, dst)
        del stage
        _move_int8_rows(cache, fields, move_idx, keep_idx, mover, (move, keep))
        if row_counts is not None:
            row_counts["computed_rows"] += write.numel()
            row_counts["moved_rows"] += move_idx.numel()
    if moves:
        # Read both Beta inputs before recycling either address. Move raw INT8 and scales once.
        take, slots, owners = _upload(np.asarray(moves, dtype=np.int64).T, device)
        put = (slots + 1) * cache.L_alloc - 1
        for field in _int8_fields(cache, fields):
            if field is not None:
                pages = field.view(-1, width, *field.shape[1:])
                pages.index_copy_(0, put, pages.index_select(0, take))
        cache.tier_cluster.view(-1, width).index_copy_(
            0, slots, owners.to(cache.tier_cluster.dtype)[:, None].expand(-1, width))
        cache._shared_tier_started = True
        if row_counts is not None:
            row_counts["moved_rows"] += len(moves) * width
    if spills:
        src, move, keep = [], [], []
        for lane, pages, n in spills:
            src.append((pages[0], pages[0] + n))
            if n < width:
                end = len(pages) * width
                move.extend(_page_ranges(pages, width, n, end))
                keep.extend(_page_ranges(pages, width, 0, end - n))
        take, move_idx, keep_idx = cache._semantic_index_tensors(device, src, move, keep)
        _append_tier(cache, [job[0] for job in spills], [job[-1] for job in spills],
                     None, fused, [], None, source=take)
        _move_int8_rows(cache, fields, move_idx, keep_idx, mover, (move, keep))
        if row_counts is not None:
            row_counts["moved_rows"] += move_idx.numel()

    if not clear:
        return
    empty = _upload(np.asarray(clear, dtype=np.int64), device)
    targets = _int8_fields(cache, fields)
    if fused is not None:
        fused.clear(fields, None, empty * width, width)
        targets = targets[len(fields):]
    for field in targets:
        if field is not None:
            field.view(-1, width, *field.shape[1:]).index_fill_(0, empty, 0)


def _int8_fields(cache, fields):
    return (*fields, cache.level_k_scale.flatten(0, 4), cache.level_v_scale.flatten(0, 4))


def _move_int8_rows(cache, fields, move, keep, mover=None, ranges=None):
    if not move.numel():
        return
    data = _int8_fields(cache, fields)
    rows = len(fields[0])
    if (mover is not None and ranges is not None
            and all(x.ndim == 1 and x.dtype == torch.long and x.is_contiguous() and x.device == fields[0].device
                    for x in (move, keep))
            and all(x.is_contiguous() and x.device == fields[0].device for x in data[2:] if x is not None)
            and all(x.shape == (rows, 4) and x.dtype == torch.bfloat16 and x.storage_offset() % 4 == 0
                    for x in data[-2:])):
        # These spans generated move and keep. Check them on host, never read indices back.
        dst = sorted(ranges[1])
        if (move.numel() != keep.numel() or any(not 0 <= a < b <= rows for spans in ranges for a, b in spans)
                or any(b > c for (_, b), (c, _) in zip(dst, dst[1:]))):
            raise ValueError("invalid or overlapping private ladder move destinations")
        mover._move_private_metadata(data, move, keep)
        data = data[:2]
    for field in data:
        if field is not None:
            field.index_copy_(0, keep, field.index_select(0, move))


def _push_flat(cache, fields, lanes, starts, lengths, stage, fused, row_counts):
    """Treat full upper pages as one FIFO. Only rows leaving the FIFO need decoding."""
    width = cache.B
    # Within each lane pages run oldest to newest, each page in ascending row order.
    ends = starts + width
    src = np.stack((starts, ends), axis=-1)
    dst = src.copy()
    src[:, 0, 0] += lengths
    dst[:, -1, 1] -= lengths
    spill = np.stack((starts[:, 0], src[:, 0, 0]), axis=-1)
    tail = np.stack((dst[:, -1, 1], ends[:, -1]), axis=-1)
    take, move, keep, write = cache._semantic_index_tensors(stage[0].device, spill, src, dst, tail)
    _append_tier(cache, lanes, lengths, None, fused, [], None, source=take)
    _move_int8_rows(cache, fields, move, keep)
    store_rows(cache, fields, write, stage)
    if row_counts is not None:
        row_counts["moved_rows"] += move.numel() + write.numel()


def _append_on_demand(cache, lanes, counts, block, fields, fused, row_counts):
    """Keep [first-stage summaries | unmerged rows] in age order, newest B rows in L0."""
    width = cache.B
    upper_pages = cache.L_alloc - 2
    capacity = (upper_pages + 1) * width
    old_src, merge_src, merge_dst, lengths, merging = [], [], [], [], []
    move, keep, fresh, write, fifo = [], [], [], [], []
    # Index the concatenation of incoming rows and any old rows needed by Beta.
    old_start = len(block[0])
    for lane, start, count in zip(lanes, (np.cumsum(counts) - counts).tolist(), counts):
        if not count:
            continue
        summaries = cache._on_demand_summaries.get(lane, 0)
        b, g, c = lane
        sizes = cache._semantic_counts[b][g][c]
        upper = sum(sizes[1:-1])
        used = upper + sizes[0]
        # Stop at a full FIFO plus one exact page. A5 handles the rest, including odd tails.
        room = upper_pages * width - summaries
        n = min(int(count), capacity - used + room) if room else 0
        if n < count:
            fifo.append((lane, start + n, start + int(count)))
        if not n:
            continue
        excess = max(0, used + n - capacity)
        total = used + n - excess
        new_upper = max(0, total - width)
        base = cache._semantic_lane_base(*lane)

        def spans(out, lo, hi, boundary):
            # Older pages run from the highest private index down to 1. L0 follows them.
            while lo < min(hi, boundary):
                page, pos = divmod(lo, width)
                size = min(hi - lo, boundary - lo, width - pos)
                begin = base + (upper_pages - page) * width + pos
                out.append((begin, begin + size))
                lo += size
            if lo < hi:
                out.append((base + lo - boundary, base + hi - boundary))

        from_new = 0
        if excess:
            # Compress only the oldest 2e unmerged rows; a large burst may itself supply some.
            from_old = min(used - summaries, 2 * excess)
            from_new = 2 * excess - from_old
            spans(old_src, summaries, summaries + from_old, upper)
            merge_src.append((old_start, old_start + from_old))
            old_start += from_old
            if from_new:
                merge_src.append((start, start + from_new))
            spans(merge_dst, summaries, summaries + excess, new_upper)
            lengths.append(2 * excess)
            merging.append(lane)
            cache._on_demand_summaries[lane] = summaries + excess
        # Without a merge only L0 can shift. Never decode/re-encode surviving rows.
        if excess or upper != new_upper:
            first = summaries + 2 * excess if excess else upper
            spans(move, first, used, upper)
            spans(keep, first - excess, used - excess, new_upper)
        fresh.append((start + from_new, start + n))
        spans(write, used + from_new - excess, total, new_upper)
        cache._set_semantic_level_count(*lane, 0, total - new_upper)
        for page in range(upper // width, (new_upper + width - 1) // width):
            cache._set_semantic_level_count(*lane, upper_pages - page, min(width, new_upper - page * width))

    if fresh:
        layout = make_layout(lengths, "cpu").numpy().ravel() if lengths else ()
        src, inputs, dst, move, keep, fresh, write, layout = cache._semantic_index_tensors(
            block[0].device, old_src, merge_src, merge_dst, move, keep, fresh, write, extra=layout)
        if lengths:
            compact = ladder_rows(cache, fields, src)
            if inputs.numel() != src.numel():
                compact = _take(_cat(block, compact), inputs)
            layout = layout.view(-1, 3)
            stage, cuts = _merge_private(cache, fused, compact, lengths, layout, 0, None)
            if getattr(cache, "_phase2_merges", None) is not None:
                cache._phase2_merges.beta(compact, stage, layout, cuts, merging, np.asarray(lengths))
            store_rows(cache, fields, dst, stage)
        _move_int8_rows(cache, fields, move, keep)
        store_rows(cache, fields, write, block if fresh.numel() == len(block[0]) else _take(block, fresh))
        if row_counts is not None:
            row_counts["computed_rows"] += dst.numel()
            row_counts["moved_rows"] += move.numel() + write.numel()
    return fifo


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
                offset = cache._semantic_lane_base(*lane) + cache._deferred_pages[lane][0] * cache.B + filled
                src.append((start, start + n))
                dst.append((offset, offset + n))
                cache._set_semantic_level_count(*lane, 0, filled + n)
            if start + n < stop:
                pending.append((lane, start + n, stop))
        if src:
            if sum(b - a for a, b in src) == len(block[0]):
                (write,) = cache._semantic_index_tensors(device, dst)
                _store_private(cache, fields, write, block, fused, dst)
            else:
                take, write = cache._semantic_index_tensors(device, src, dst)
                _store_private(cache, fields, write, _take(block, take), fused, dst)
            if row_counts is not None:
                row_counts["moved_rows"] += write.numel()
        if pending:
            _roll_private(cache, pending, fields, fused, row_counts)
        active = pending
    return fifo


def _fifo_tail(cache, lanes, counts, block, fifo):
    if fifo:
        if len(fifo) == len(lanes) and sum(b - a for _, a, b in fifo) == len(block[0]):
            return lanes, counts, block
        fifo.sort(key=lambda job: job[1])
        (take,) = cache._semantic_index_tensors(block[0].device, [(a, b) for _, a, b in fifo])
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

    if cache._deferred_depths is not None or cache._on_demand_summaries is not None:
        append = _append_deferred if cache._deferred_depths is not None else _append_on_demand
        fifo = append(cache, lanes, counts, block, fields, fused, row_counts)
        tail = _fifo_tail(cache, lanes, counts, block, fifo)
        if tail is None:
            return
        lanes, counts, block = tail

    stage = block
    active = np.flatnonzero(counts)
    lengths = np.asarray(counts, dtype=np.int64)[active]
    bases = np.asarray([cache._semantic_lane_base(*lane) for lane in lanes], dtype=np.int64)
    pages = cache._deferred_pages[tuple(zip(*lanes))] if cache.ablation == "deferred_flat" else None
    for ell in range(cache.L_alloc - 1):
        if not len(active):
            break
        if ell == 1 and cache.ablation in ("deferred_flat", "on_demand_flat") and lengths.max() <= cache.B:
            # Both tails have full upper pages. Only deferred_flat rotates their physical locations.
            oldest_first = pages[active, -2:0:-1] if pages is not None else np.arange(cache.L_alloc - 2, 0, -1)
            starts = bases[active, None] + oldest_first * cache.B
            return _push_flat(cache, fields, [lanes[i] for i in active], starts, lengths,
                              stage, fused, row_counts)
        top = ell == cache.L_alloc - 2
        # A5 uses the same physical pages above level 0 as one FIFO of first-stage summaries.
        merge = not top and (ell == 0 or cache.ablation not in ("single_stage", "deferred_flat", "on_demand_flat"))
        first = bases[active] + (ell if pages is None else pages[active, ell]) * cache.B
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
