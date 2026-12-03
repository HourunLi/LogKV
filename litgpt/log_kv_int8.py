"""Symmetric group-32 storage for the inference ladder and Alpha pool."""

import torch


def encode(values):
    rows = values.float().unflatten(-1, (-1, 32))
    scale = rows.abs().amax(-1) / 127
    codes = (rows / scale.masked_fill(scale == 0, 1)[..., None]).round().clamp_(-127, 127)
    return codes.flatten(-2).to(torch.int8), scale.to(torch.bfloat16)


def decode(codes, scales, dtype):
    return (codes.unflatten(-1, (-1, 32)).float() * scales.float()[..., None]).flatten(-2).to(dtype)


def ladder_rows(cache, fields, indices):
    rows = [x[indices] if x is not None else None for x in fields]
    if cache.real_int8:
        for i, scales in enumerate((cache.level_k_scale, cache.level_v_scale)):
            rows[i] = decode(rows[i], scales.reshape(-1, scales.size(-1))[indices], torch.float32)
    return tuple(rows)


def store_rows(cache, fields, dst, rows):
    if cache.sim_round_ladder is not None:
        cache.sim_round_ladder.flatten().index_fill_(0, dst, True)
    for i, (field, value) in enumerate(zip(fields, rows)):
        if field is None:
            continue
        if cache.real_int8 and i < 2:
            scales = cache.level_k_scale if i == 0 else cache.level_v_scale
            value, scale = encode(value)
            scales.reshape(-1, scales.size(-1)).index_copy_(0, dst, scale)
        field.index_copy_(0, dst, value.to(field.dtype))


def exact_group(cache, g):
    start, stop = cache.exact_offsets[g:g+2]
    return slice(start, stop)


def exact_prefix(cache, width):
    """Padded read workspace for scoring/pack; only the quota sum is resident."""
    if not (cache.real_int8 and cache.group_budgets):
        pos = cache.alpha_pos if cache.group_budgets else cache.alpha_pos[:, None]
        valid = cache.alpha_valid if cache.group_budgets else cache.alpha_valid[:, None]
        keys, values = cache.alpha_k_raw[:, :, :width], cache.alpha_v[:, :, :width]
        if cache.real_int8:
            keys = decode(keys, cache.alpha_k_raw_scale[:, :, :width], cache.recent_k.dtype)
            values = decode(values, cache.alpha_v_scale[:, :, :width], cache.recent_v.dtype)
        return keys, values, pos[..., :width].expand(-1, cache.n_groups, -1), valid[..., :width].expand(-1, cache.n_groups, -1)
    b, g = cache.batch_size, cache.n_groups
    keys = cache.recent_k.new_zeros(b, g, width, cache.k_dim)
    values = cache.recent_v.new_zeros(b, g, width, cache.v_dim)
    positions = cache.alpha_pos.new_zeros(b, g, width)
    valid = cache.alpha_valid.new_zeros(b, g, width)
    for group, quota in enumerate(cache.group_budgets):
        n = min(width, quota)
        start = cache.exact_offsets[group]
        src = slice(start, start + n)
        keys[:, group, :n] = decode(cache.alpha_k_raw[:, src], cache.alpha_k_raw_scale[:, src], keys.dtype)
        values[:, group, :n] = decode(cache.alpha_v[:, src], cache.alpha_v_scale[:, src], values.dtype)
        positions[:, group, :n] = cache.alpha_pos[:, src]
        valid[:, group, :n] = cache.alpha_valid[:, src]
    return keys, values, positions, valid


def read_ladder(cache, gather):
    keys, values = gather(cache.level_k), gather(cache.level_v)
    if cache.real_int8:
        keys = decode(keys, gather(cache.level_k_scale), cache.recent_k.dtype)
        values = decode(values, gather(cache.level_v_scale), cache.recent_v.dtype)
    return keys, values
