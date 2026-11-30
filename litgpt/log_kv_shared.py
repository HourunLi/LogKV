"""Private Beta ladders and a fixed-capacity top tier shared by the clusters of each KV group."""
import torch

from litgpt.beta_log_kv import merge_blocks


def _cat(a, b):
    return tuple(torch.cat((x, y)) if x is not None else None for x, y in zip(a, b))


def _take(block, idx):
    return tuple(x[idx] if x is not None else None for x in block)


def _tier_plan(tags, weights, ages, cluster, new_weights, new_ages):
    """Choose same-cluster neighbours in age order, keeping physical slots stable."""
    steps = []
    free = [i for i in reversed(range(len(tags))) if tags[i] < 0]
    for w, age in zip(new_weights, new_ages):
        left = -1
        if free:
            slot = free.pop()
        else:
            ordered = sorted(range(len(tags)), key=lambda i: (tags[i], ages[i], i))
            _, _, left, slot = min((weights[a] + weights[b], ages[a], a, b)
                                   for a, b in zip(ordered, ordered[1:]) if tags[a] == tags[b])
            if weights[left] == 0:
                ages[left] = ages[slot]
            weights[left] += weights[slot]
        tags[slot], weights[slot], ages[slot] = cluster, w, age
        steps.append((left, slot))
    return steps


def _tier(cache, lane, rows, plans, replay):
    from litgpt.log_kv_cache import _triton_updates, _fused_on
    fused = _triton_updates() if _fused_on(rows[0]) else None
    if fused is not None:
        steps = fused.shared_tier(cache, lane, rows, None if replay is None else next(replay))
        if replay is None:
            plans.append(steps)
        return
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
        steps = _tier_plan(tags, weights, ages, c, rows[2].tolist(), rows[8].tolist())
        plans.append(steps)
    else:
        steps = next(replay)
    if len(steps) != len(rows[0]):
        raise RuntimeError("shared tier replay length mismatch")
    start = 0
    for i in range(len(steps) + 1):
        if i < len(steps) and steps[i][0] < 0:
            continue
        if i > start:
            slots = [slot for _, slot in steps[start:i]]
            dst = torch.tensor([physical(s) for s in slots], device=device)
            for f, x in zip(fields, rows):
                if f is not None:
                    f[dst] = x[start:i].to(f.dtype)
            cache.tier_cluster[b, g, slots] = c
        if i < len(steps):
            left, slot = steps[i]
            a, z = physical(left), physical(slot)
            pair = _take(fields, [a, z])
            merged = cache._semantic_merge_block_pairs(pair)
            for field, combined, source in zip(fields, merged, rows):
                if field is not None:
                    field[a] = combined[0]
                    field[z] = source[i]
            cache.tier_cluster[b, g, slot] = c
        start = i + 1


def append_shared(cache, lanes, counts, block, replay_data=None):
    """Save writes' source rows and discrete decisions. Recompute only arithmetic in replay."""
    record = cache._update_actions is not None
    decisions = []
    replay = iter(replay_data) if replay_data is not None else None
    if cache._replaying_updates and replay is None:
        raise RuntimeError("missing shared ladder decisions")
    if cache.kvar_bands and len(block) == 13:
        block = (*block, block[0].new_zeros((len(block[0]), 8), dtype=torch.float32))
    if record:
        saved = tuple(cache._active_updates.save(x) if x is not None else None for x in block)

    from litgpt.log_kv_cache import _fused_on, _triton_updates
    fused = _triton_updates() if _fused_on(block[0]) else None
    fields = cache._semantic_flat_level_fields()
    offset = 0
    for lane, count in zip(lanes, counts):
        stage = _take(block, slice(offset, offset + count))
        offset += count
        base = cache._semantic_lane_base(*lane)
        for ell in range(cache.L_alloc - 1):
            if not len(stage[0]):
                break
            filled = cache._semantic_level_count(*lane, ell)
            first = base + ell * cache.B
            if filled + len(stage[0]) <= cache.B:
                for field, value in zip(fields, stage):
                    if field is not None:
                        field[first + filled:first + filled + len(value)].copy_(value)
                cache._set_semantic_level_count(*lane, ell, filled + len(stage[0]))
                break
            pool = _cat(_take(fields, slice(first, first + filled)), stage)
            overflow = len(pool[0]) - cache.B
            if ell == cache.L_alloc - 2:
                _tier(cache, lane, _take(pool, slice(0, overflow)), decisions, replay)
                keep, stage = _take(pool, slice(overflow, None)), _take(pool, slice(0, 0))
            else:
                pairs = 2 * ((overflow + 1) // 2)
                inputs = _take(pool, slice(0, pairs))
                cuts = None if replay is None else next(replay)
                mass_limit = 2 ** (ell + 2)
                stats = getattr(cache, "beta_cut_stats", None)
                stage, cuts = (fused.shared_beta(inputs, cuts, mass_limit, stats) if fused else
                               merge_blocks(inputs, [pairs], cuts=cuts, mass_limit=mass_limit, cut_stats=stats))
                if replay is None:
                    decisions.append(cuts)
                keep = _take(pool, slice(pairs, None))
            for field, value in zip(fields, keep):
                if field is not None:
                    field[first:first + len(value)].copy_(value)
                    if len(value) < filled:
                        field[first + len(value):first + filled].zero_()
            cache._set_semantic_level_count(*lane, ell, len(keep[0]))
    if record:
        refs = [cache._active_updates.save(x, owned=True) if torch.is_tensor(x) else x for x in decisions]
        cache._update_actions.append(("shared", (tuple(lanes), tuple(counts), refs), saved))
    if replay is not None and next(replay, None) is not None:
        raise RuntimeError("unused shared ladder replay decision")
