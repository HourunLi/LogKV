"""Candidate distortion and selection for fixed per-group LogKV copy slots."""

from itertools import accumulate

import torch


COPY_POLICIES = ("per_token", "one_per_pair", "random", "span")


def beta_parent_rows(block, layout, cuts):
    from litgpt.beta_log_kv import _group_inputs

    indices, _, weights = _group_inputs(block, layout)
    offsets = torch.arange(4, device=layout.device)
    left = (offsets < cuts[:, None]) | (layout[:, 1:2] == 2)
    parent = layout[:, 2:3] + (~left).long()
    return indices, weights, left, parent


def beta_copy_scores(block, parents, layout, cuts):
    indices, weights, left, parent = beta_parent_rows(block, layout, cuts)
    offsets = torch.arange(4, device=layout.device)
    pair_members = (weights == 1) & (parents[2][parent] == 2)
    pair_bounds = []
    for side in (left, ~left):
        pair = side & pair_members
        pair_bounds.append((pair, torch.where(pair, offsets, 3).amin(-1), torch.where(pair, offsets, 0).amax(-1)))
    row = torch.arange(len(layout), device=layout.device)
    scores = []
    for values, means in zip(block[:2], parents[:2]):
        x = values[indices].float()
        energy = (x.square().sum(-1) * weights).sum(-1) / weights.sum(-1).clamp_min(1)
        residual = (x - means[parent]).square().sum(-1)
        for pair, first, last in pair_bounds:
            # Use the same squared half-distance for both children of a unit-mass pair.
            shared = (x[row, first] - x[row, last]).square().sum(-1) * 0.25
            residual = torch.where(pair, shared[:, None], residual)
        scores.append(residual / energy.clamp_min(1e-12)[:, None])
    positions = block[8][indices].long()
    partners = torch.full_like(positions, -1)
    for pair, first, last in pair_bounds:
        partner = torch.where(offsets == first[:, None], positions[row, last][:, None], positions[row, first][:, None])
        partners = torch.where(pair, partner, partners)
    positions = positions.masked_fill((weights != 1) | (parents[2][parent] <= 1), -1)
    return indices, positions, partners, torch.stack(scores, dim=-1)


def tier_distortion(pair):
    weights = pair[2].float()
    fractions = weights / weights.sum()
    scores = []
    for values in pair[:2]:
        x, y = values.float()
        energy = (x.square().sum() * fractions[0] + y.square().sum() * fractions[1]).clamp_min(1e-12)
        scores.append((x - y).square().sum() / energy * fractions.flip(0).square())
    return torch.stack(scores, dim=-1)


def collect_beta(cache, block, parents, layout, cuts, lanes, lengths):
    indices, pos, partner, scores = beta_copy_scores(block, parents, layout, cuts)
    group_counts = [(int(n) + 3) // 4 for n in lengths]
    scores = scores.sum(-1)
    if cache._copy_recenter is not None:
        indices, weights, _, parent = beta_parent_rows(block, layout, cuts)
        child = block[8][indices].masked_fill(weights <= 0, -1)
        root = parents[8][parent]
        cache._copy_recenter.record_links(cache, lanes, group_counts, child, root)
    begin = 0
    for (batch, group, _), n in zip(lanes, group_counts):
        section = slice(begin, begin + n)
        rows = indices[section].reshape(-1)
        cache._copy_candidates.setdefault((batch, group), []).append(
            (pos[section].reshape(-1), partner[section].reshape(-1), scores[section].reshape(-1),
             block[0], block[1], rows))
        begin += n


def collect_tier_pair(cache, batch, group, pair):
    weights = pair[2]
    if cache._copy_recenter is not None:
        lo = pair[8]
        child = lo.masked_fill(weights <= 0, -1)
        root = torch.where((weights > 0).all(), lo.amin(), lo[weights.argmax(dim=0, keepdim=True)]).expand_as(lo)
        cache._copy_recenter.record_links(cache, [(batch, group, 0)], [1], child[None], root[None])
    positions = pair[8].long().masked_fill((weights != 1) | (weights.sum() <= 1), -1)
    partners = positions.flip(0).masked_fill(weights.sum() != 2, -1)
    cache._copy_candidates.setdefault((batch, group), []).append(
        (positions, partners, tier_distortion(pair).sum(-1), pair[0], pair[1]))


def copy_token_priority(positions, seed):
    """Stable integer priorities shared by online selection and the diagnostic."""
    mask = 0xffffffff
    x = (positions ^ (seed & mask)) & mask
    for _ in range(2):
        x = ((x ^ (x >> 16)) * 0x45d9f3b) & mask
    return x ^ (x >> 16)


def _read_candidate_kv(chunk, rows):
    keys, values = chunk[3:5]
    if len(chunk) == 6:
        rows = chunk[5][rows]
    return keys[rows], values[rows]


def gather_candidate_kv(chunks, rows):
    """Read selected rows in admission order, omitting negative indices."""
    if len(chunks) == 1:
        selected = rows[rows >= 0]
        keys, values = _read_candidate_kv(chunks[0], selected)
        return selected, keys, values

    from litgpt.log_kv_cache import _upload

    offsets = list(accumulate((chunk[0].numel() for chunk in chunks), initial=0))
    grouped, order = rows.sort()
    # Read the split points once, including the count of rejected rows.
    stops = torch.searchsorted(grouped, _upload(offsets, rows.device)).tolist()
    begin, end = stops[0], stops[-1]
    if begin == end:
        return rows[:0], None, None
    keys, values = zip(*(_read_candidate_kv(chunk, grouped[lo:hi] - offset)
                         for chunk, offset, lo, hi in zip(chunks, offsets, stops, stops[1:])))
    restore = order[begin:end].argsort()
    return grouped[begin:end][restore], torch.cat(keys)[restore], torch.cat(values)[restore]


def commit_candidates(cache):
    if cache.copy_pool_policy == "span":
        from litgpt.log_kv_span import commit_spans

        return commit_spans(cache, cache._copy_spans)
    quota = cache.copy_pool_tokens
    for (batch, group), chunks in cache._copy_candidates.items():
        pos, partners, scores = (torch.cat(rows) for rows in zip(*(chunk[:3] for chunk in chunks)))
        valid = pos >= 0
        seed = cache.copy_pool_seed
        if cache.copy_pool_policy == "one_per_pair":
            draw = copy_token_priority(pos, seed ^ 0x9e3779b9)
            valid &= (partners < 0) | (draw > copy_token_priority(partners, seed ^ 0x9e3779b9))
        lane = cache._copy_pool_lane(batch, group)
        all_pos = torch.cat((cache.alpha_pos[lane], pos))
        live = torch.cat((cache.alpha_valid[lane], valid))
        tie = copy_token_priority(all_pos, seed)
        if cache.copy_pool_policy == "random":
            ranked = tie.masked_fill(~live, -1).argsort(descending=True, stable=True)
        else:
            tie_order = tie.argsort(descending=True, stable=True)
            priorities = torch.cat((cache.copy_pool_scores[lane], scores)).masked_fill(~live, -torch.inf)
            ranked = tie_order[priorities[tie_order].argsort(descending=True, stable=True)]
        keep = ranked[:quota]
        fresh, keys, values = gather_candidate_kv(chunks, (keep - quota).masked_fill(~live[keep], -1))
        if fresh.numel():
            retained = torch.where((keep < quota) & live[keep], keep, quota)
            replaceable = torch.ones(quota + 1, device=pos.device, dtype=torch.bool)
            replaceable.index_fill_(0, retained, False)
            slots = replaceable[:-1].nonzero().flatten()[:fresh.numel()]
            cache._store_copy_rows(batch, group, slots, pos[fresh], keys, values, scores[fresh])


