"""First-order ladder updates and ordered centroid updates on the current stream.

Merge reads finish before survivor writes launch: an in-place cross-CTA merge
would race with readers of the old slots. No atomics or host readbacks are used.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from litgpt.log_kv_timing import logkv_cache_diagnostics, logkv_timed


_FIELDS = (0, 1, 2, 8, 9, 10, 11, 12)


@triton.jit(do_not_specialize=["N"])
def _move_int8_meta(S, D, INDEX, N, GATHER: tl.constexpr, BT: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    live = r < N
    index = tl.load(INDEX + r, live, 0)
    src = index if GATHER else r
    dst = r if GATHER else index
    for i in tl.static_range(8):
        tl.store(D[i] + dst, tl.load(S[i] + src, live, 0), live)


def _move_private_metadata(fields, move, keep):
    # Each group-32 scale row is exactly four BF16s. Copy its bits as one int64.
    data = tuple(fields[i] for i in _FIELDS[2:]) + tuple(x.view(torch.int64).view(-1) for x in fields[-2:])
    n = move.numel()
    stage = tuple(x.new_empty(n) for x in data)
    grid = (triton.cdiv(n, 256),)
    # All blocks must finish reading before any overlapping destination is written.
    _move_int8_meta[grid](data, stage, move, n, True, 256, num_warps=4)
    _move_int8_meta[grid](stage, data, keep, n, False, 256, num_warps=4)


@triton.jit(do_not_specialize=["N"])
def _gather_int8_rows(F, S, O, INDEX, N, BT: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    live = r < N
    src = tl.load(INDEX + r, live, 0)
    d = tl.arange(0, 128)
    for i in tl.static_range(2):
        codes = tl.load(F[i] + src[:, None] * 128 + d[None, :], live[:, None], 0)
        scales = tl.load(S[i] + src[:, None] * 4 + d[None, :] // 32, live[:, None], 0)
        value = codes.to(tl.float32) * scales.to(tl.float32)
        tl.store(O[i] + r[:, None] * 128 + d[None, :], value, live[:, None])
    for i in tl.static_range(2, 8):
        tl.store(O[i] + r, tl.load(F[i] + src, live, 0), live)


def _gather_private_rows(cache, fields, indices, ranges):
    """Indices are the device expansion of the host page ranges from _roll_private."""
    inputs = tuple(fields[i] for i in _FIELDS)
    scales = (cache.level_k_scale, cache.level_v_scale)
    rows = len(fields[0])
    if (not isinstance(indices, torch.Tensor) or indices.ndim != 1 or indices.dtype != torch.long
            or not indices.is_contiguous() or any(not 0 <= a < b <= rows for a, b in ranges)
            or any(x.shape != (rows, 128) for x in inputs[:2])
            or any(x.shape[-1] != 4 or x.numel() != rows * 4 for x in scales)
            or any(not x.is_contiguous() or x.device != indices.device for x in (*inputs, *scales))):
        from litgpt.log_kv_int8 import ladder_rows
        return ladder_rows(cache, fields, indices)
    n = indices.numel()
    outputs = tuple(x.new_empty((n, *x.shape[1:]), dtype=torch.float32 if i < 2 else x.dtype)
                    for i, x in enumerate(inputs))
    if n:
        _gather_int8_rows[(triton.cdiv(n, 8),)](inputs, scales, outputs, indices, n, 8, num_warps=4)
    result = [None] * len(fields)
    for i, tensor in zip(_FIELDS, outputs):
        result[i] = tensor
    return tuple(result)


@triton.jit
def _read(F, S, SI, GI, index, stored_rows, d, mask, DIM: tl.constexpr):
    stored = index < stored_rows
    fi = tl.load(SI + index, mask & stored, 0).to(tl.int64)
    si = tl.load(GI + index - stored_rows, mask & ~stored, 0).to(tl.int64)
    a = tl.load(F + fi[:, None] * DIM + d[None, :], mask[:, None] & stored[:, None] & (d < DIM)[None, :], 0)
    b = tl.load(S + si[:, None] * DIM + d[None, :], mask[:, None] & ~stored[:, None] & (d < DIM)[None, :], 0)
    # Reference pool construction casts staging rows to the storage dtype.
    return tl.where(stored[:, None], a, b.to(F.dtype.element_ty))


@triton.jit(do_not_specialize=["NS", "NP", "NV"])
def _merge(F, S, O, SI, GI, PI, VI, NS, NP, NV,
           DK: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD).to(tl.int64)
    live, pair = r < NP + NV, r < NP
    a_pair = tl.load(PI + 2 * r, pair, 0).to(tl.int64)
    a_copy = tl.load(VI + r - NP, live & ~pair, 0).to(tl.int64)
    ai = tl.where(pair, a_pair, a_copy)
    bi = tl.load(PI + 2 * r + 1, pair, 0).to(tl.int64)
    zero = tl.arange(0, 1).to(tl.int64)
    wa = _read(F[2], S[2], SI, GI, ai, NS, zero, live, 1).to(tl.float32)
    wb = _read(F[2], S[2], SI, GI, bi, NS, zero, pair, 1).to(tl.float32)
    alpha = tl.div_rn(wa, tl.maximum(wa + wb, 1.e-8))
    for f in tl.static_range(8):
        dim = DK if f == 0 else DV if f == 1 else 1
        a = _read(F[f], S[f], SI, GI, ai, NS, d, live, dim)
        b = _read(F[f], S[f], SI, GI, bi, NS, d, pair, dim)
        if f < 2:
            value = alpha * a.to(tl.float32) + (1.0 - alpha) * b.to(tl.float32)
        elif f == 2 or f == 5:
            value = a + b
        elif f == 3:
            value = tl.where((wa > 0) & (wb > 0), tl.minimum(a, b), tl.where(wa > 0, a, b))
        elif f == 4:
            value = tl.where((wa > 0) & (wb > 0), tl.maximum(a, b), tl.where(wa > 0, a, b))
        elif f == 6:
            value = tl.minimum(a, b)
        else:
            value = a & b
        value = tl.where(pair[:, None], value, a)
        tl.store(O[f] + r[:, None] * dim + d[None, :], value, live[:, None] & (d < dim)[None, :])


@triton.jit(do_not_specialize=["N", "NC", "OFFSET"])
def _scatter(F, S, SRC, DST, CLEAR, N, NC, OFFSET, DIRECT: tl.constexpr,
             DK: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD).to(tl.int64)
    copy = r < N
    clear = (r >= N) & (r < N + NC)
    if DIRECT:
        src = OFFSET + r
    else:
        src = tl.load(SRC + r, copy, 0).to(tl.int64)
    dst = tl.where(copy, tl.load(DST + r, copy, 0), tl.load(CLEAR + r - N, clear, 0)).to(tl.int64)
    for f in tl.static_range(8):
        dim = DK if f == 0 else DV if f == 1 else 1
        value = tl.load(S[f] + src[:, None] * dim + d[None, :], copy[:, None] & (d < dim)[None, :], 0)
        tl.store(F[f] + dst[:, None] * dim + d[None, :], value,
                 (copy | clear)[:, None] & (d < dim)[None, :])


def fill(fields, stage, src, dst):
    if dst.numel():
        f, s = tuple(fields[i] for i in _FIELDS), tuple(stage[i] for i in _FIELDS)
        _scatter[(triton.cdiv(dst.numel(), 8),)](
            f, s, src, dst, dst, dst.numel(), 0, 0, False,
            fields[0].size(1), fields[1].size(1), 8,
            triton.next_power_of_2(max(fields[0].size(1), fields[1].size(1))),
            num_warps=4, enable_fp_fusion=False,
        )


@triton.jit(do_not_specialize=["N", "NL", "START"])
def _stage(F, O, K, V, POS, TB, TG, TT, LROW, PERM, ORDER, N, NL, START,
           SKB, SKG, SKT, SVB, SVG, SVT, SPB,
           TAIL: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    """Staging row START + r: token r, or with TAIL, entry PERM[r] of [ladder rows | tokens]."""
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    live = r < N
    if TAIL:
        j = tl.load(PERM + r, live, 0).to(tl.int64)
        ladder = live & (j < NL)
        row = tl.load(LROW + j, ladder, 0).to(tl.int64)
        t = j - NL
    else:
        ladder = r < 0
        row = r
        t = r
    token = live & ~ladder
    b = tl.load(TB + t, token, 0).to(tl.int64)
    g = tl.load(TG + t, token, 0).to(tl.int64)
    s = tl.load(TT + t, token, 0).to(tl.int64)
    pos = tl.load(POS + b * SPB + s, token, 0)
    order = tl.load(ORDER + r, live, 0)
    out = START + r
    d = tl.arange(0, BD).to(tl.int64)
    for f in tl.static_range(8):
        dim = DK if f == 0 else DV if f == 1 else 1
        mask = (d < dim)[None, :]
        stored = tl.load(F[f] + row[:, None] * dim + d[None, :], ladder[:, None] & mask, 0)
        # A token enters with unit weight at its own position, unpadded.
        if f == 0:
            fresh = tl.load(K + (b * SKB + g * SKG + s * SKT)[:, None] + d[None, :], token[:, None] & mask, 0)
        elif f == 1:
            fresh = tl.load(V + (b * SVB + g * SVG + s * SVT)[:, None] + d[None, :], token[:, None] & mask, 0)
        elif f == 2:
            fresh = tl.full([BT, 1], 1.0, tl.float32)
        elif f < 6:
            fresh = pos[:, None]
        else:
            fresh = tl.zeros([BT, 1], tl.int32)
        kind = O[f].dtype.element_ty
        value = tl.where(ladder[:, None], stored.to(kind), fresh.to(kind))
        if f == 6:
            value = order[:, None].to(kind) + tl.zeros([BT, BD], kind)
        tl.store(O[f] + out[:, None] * dim + d[None, :], value, live[:, None] & mask)


def stage(out, fields, k, v, positions, tokens, order, *, start=0, ladder_rows=None, perm=None):
    """Write first-order staging rows [start, start + len(order)) of `out`.

    Row r is token (tokens[0][r], tokens[1][r], tokens[2][r]) with unit weight
    at its own position, or with `perm`, entry perm[r] of [ladder rows
    `ladder_rows` of the flat `fields` | those tokens]. Its order is order[r].
    Values convert exactly: every staging dtype contains its sources'.
    """
    n = order.numel()
    if not n:
        return
    if k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("staged K/V rows must have a contiguous last dimension")
    if positions.stride(-1) != 1:
        positions = positions.contiguous()
    o, f = tuple(out[i] for i in _FIELDS), tuple(fields[i] for i in _FIELDS)
    tb, tg, tt = tokens
    tail = perm is not None
    dk, dv = fields[0].size(1), fields[1].size(1)
    _stage[(triton.cdiv(n, 8),)](
        f, o, k, v, positions, tb, tg, tt, ladder_rows if tail else tb, perm if tail else tb, order,
        n, ladder_rows.numel() if tail else 0, start,
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), positions.stride(0),
        tail, dk, dv, 8, triton.next_power_of_2(max(dk, dv)), num_warps=4, enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["N"])
def _clear(F, IMP, ROWS, N, W: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BT: tl.constexpr,
           BD: tl.constexpr):
    """Zero W consecutive slots from each ROWS start, including importance when present."""
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    live = r < N * W
    row = tl.load(ROWS + r // W, live, 0).to(tl.int64) + r % W
    d = tl.arange(0, BD).to(tl.int64)
    for f in tl.static_range(8):
        dim = DK if f == 0 else DV if f == 1 else 1
        mask = live[:, None] & (d < dim)[None, :]
        tl.store(F[f] + row[:, None] * dim + d[None, :], tl.zeros([BT, BD], F[f].dtype.element_ty), mask)
    if IMP is not None:
        tl.store(IMP + row, tl.zeros([BT], IMP.dtype.element_ty), live)


def clear(fields, importance, starts, width):
    """`index_fill_(0)` of `width` slots from each flat row in `starts`, one launch for all fields."""
    if starts.numel():
        f = tuple(fields[i] for i in _FIELDS)
        dk, dv = fields[0].size(1), fields[1].size(1)
        _clear[(triton.cdiv(starts.numel() * width, 16),)](
            f, importance, starts, starts.numel(), width, dk, dv, 16, triton.next_power_of_2(max(dk, dv)),
            num_warps=4,
        )


@triton.jit(do_not_specialize=["NS", "NP", "NV", "NG"])
def _beta_merge(F, S, O, SI, GI, PI, VI, LAYOUT, CUTS, CUT_STATS, NS, NP, NV, NG,
                DK: tl.constexpr, DV: tl.constexpr, BD: tl.constexpr, REPLAY: tl.constexpr,
                MASS_LIMIT: tl.constexpr = 0, COUNT_CUTS: tl.constexpr = False):
    group = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD).to(tl.int64)
    zero = tl.arange(0, 1).to(tl.int64)
    if group < NG:
        start = tl.load(LAYOUT + 3 * group)
        width = tl.load(LAYOUT + 3 * group + 1)
        dest = tl.load(LAYOUT + 3 * group + 2)
        row = tl.arange(0, 4).to(tl.int64)
        valid = row < width
        index = tl.load(PI + start + row, valid, 0).to(tl.int64)
        k = _read(F[0], S[0], SI, GI, index, NS, d, valid, DK).to(tl.float32)
        v = _read(F[1], S[1], SI, GI, index, NS, d, valid, DV).to(tl.float32)
        w = tl.reshape(_read(F[2], S[2], SI, GI, index, NS, zero, valid, 1), (4,)).to(tl.float32)
        if REPLAY:
            cut = tl.load(CUTS + group).to(tl.int32)
        else:
            cut = 1
            if width == 4:
                total = tl.maximum(tl.sum(w, 0), 1.e-12)
                ek = tl.maximum(tl.div_rn(tl.sum(tl.sum(k * k, 1) * w, 0), total), 1.e-12)
                ev = tl.maximum(tl.div_rn(tl.sum(tl.sum(v * v, 1) * w, 0), total), 1.e-12)
                best = float("inf")
                raw_best = float("inf")
                raw_cut = 2
                cut = 2
                for option in tl.static_range(3):
                    candidate = 2 if option == 0 else 1 if option == 1 else 3
                    cost = 0.0
                    # Match select_cuts: K left/right, then V left/right, with FP32 division.
                    for field in tl.static_range(2):
                        x = k if field == 0 else v
                        energy = ek if field == 0 else ev
                        for side in tl.static_range(2):
                            member = (row < candidate) if side == 0 else (row >= candidate)
                            ww = tl.where(member & valid, w, 0.0)
                            mass = tl.maximum(tl.sum(ww, 0), 1.e-12)
                            mean = tl.div_rn(tl.sum(x * ww[:, None], 0), mass)
                            delta = x - mean[None, :]
                            cost += tl.div_rn(tl.sum(tl.sum(delta * delta, 1) * ww, 0), energy)
                    if COUNT_CUTS:
                        raw_cut = tl.where(cost < raw_best, candidate, raw_cut)
                        raw_best = tl.minimum(raw_best, cost)
                    if MASS_LIMIT:
                        a = tl.sum(tl.where(row < candidate, w, 0.0), 0)
                        cost = tl.where((a > MASS_LIMIT) | (total - a > MASS_LIMIT), float("inf"), cost)
                    better = cost < best
                    cut = tl.where(better, candidate, cut)
                    best = tl.minimum(best, cost)
                if COUNT_CUTS:
                    tl.atomic_add(CUT_STATS, 1)
                    tl.atomic_add(CUT_STATS + 1, (cut != raw_cut).to(tl.int32))
            tl.store(CUTS + group, cut)
        left = valid & ((width == 2) | (row < cut))
        right = valid & (width == 4) & (row >= cut)
        wl, wr = tl.where(left, w, 0.0), tl.where(right, w, 0.0)
        ml, mr = tl.sum(wl, 0), tl.sum(wr, 0)
        for side in tl.static_range(2):
            ww = wl if side == 0 else wr
            mass = ml if side == 0 else mr
            write = (side == 0) | (width == 4)
            ko = tl.div_rn(tl.sum(k * ww[:, None], 0), tl.maximum(mass, 1.e-12))
            vo = tl.div_rn(tl.sum(v * ww[:, None], 0), tl.maximum(mass, 1.e-12))
            tl.store(O[0] + (dest + side) * DK + d, ko, write & (d < DK))
            tl.store(O[1] + (dest + side) * DV + d, vo, write & (d < DV))
            tl.store(O[2] + dest + side, mass, write)
        # Read each metadata field once and reduce both output segments from
        # registers; preserve the same four-row reduction order as K/V.
        for f in tl.static_range(3, 8):
            x = tl.reshape(_read(F[f], S[f], SI, GI, index, NS, zero, valid, 1), (4,))
            if f == 3 or f == 4 or f == 6:
                # Direct INT8 stores positions and arrival order in int32; the masked extrema use int64 sentinels.
                x = x.to(tl.int64)
            for side in tl.static_range(2):
                member = left if side == 0 else right
                mass = ml if side == 0 else mr
                write = (side == 0) | (width == 4)
                if f == 3:
                    value = tl.min(tl.where(member & (w > 0), x, 9223372036854775807), 0)
                    value = tl.where(mass > 0, value, 0)
                elif f == 4:
                    value = tl.max(tl.where(member & (w > 0), x, -9223372036854775807), 0)
                    value = tl.where(mass > 0, value, 0)
                elif f == 5:
                    value = tl.sum(tl.where(member, x, 0), 0)
                elif f == 6:
                    value = tl.min(tl.where(member, x, 9223372036854775807), 0)
                else:
                    value = tl.min(tl.where(member, x.to(tl.int32), 1), 0)
                tl.store(O[f] + dest + side, value, write)
    else:
        copy_row = (group - NG) * 8 + tl.arange(0, 8).to(tl.int64)
        copy_live = copy_row < NV
        copy_index = tl.load(VI + copy_row, copy_live, 0).to(tl.int64)
        for field in tl.static_range(8):
            copy_dim = DK if field == 0 else DV if field == 1 else 1
            copy_value = _read(F[field], S[field], SI, GI, copy_index, NS, d, copy_live, copy_dim)
            tl.store(O[field] + (NP + copy_row[:, None]) * copy_dim + d[None, :], copy_value,
                     copy_live[:, None] & (d < copy_dim)[None, :])


def shared_beta(block, cuts, mass_limit, cut_stats=None, lengths=None, *, layout=None):
    """Compact one contiguous private-ladder prefix, optionally consuming recorded cuts."""
    from litgpt.beta_log_kv import make_layout
    n, dk = block[0].shape
    dv = block[1].size(-1)
    indices = torch.arange(n, device=block[0].device)
    if layout is None:
        layout = make_layout([n] if lengths is None else lengths, indices.device)
    replay = cuts is not None
    if cuts is None:
        cuts = torch.empty(len(layout), device=indices.device, dtype=torch.uint8)
    elif cuts.shape != (len(layout),) or cuts.dtype != torch.uint8 or cuts.device != indices.device:
        raise ValueError("recorded Beta cuts do not match the compaction layout")
    inputs = tuple(block[i].contiguous() for i in _FIELDS)
    out = tuple(x.new_empty((n // 2, *x.shape[1:]), dtype=torch.float32 if i < 2 else x.dtype)
                for i, x in enumerate(inputs))
    _beta_merge[(len(layout),)](inputs, inputs, out, indices, indices, indices, indices, layout, cuts, cuts if cut_stats is None else cut_stats,
                                 n, n // 2, 0, len(layout), dk, dv, triton.next_power_of_2(max(dk, dv)),
                                 replay, mass_limit, cut_stats is not None, num_warps=4, enable_fp_fusion=False)
    result = [None] * len(block)
    for i, tensor in zip(_FIELDS, out):
        result[i] = tensor
    return tuple(result), cuts


def merge_scatter(fields, stage, si, gi, pi, vi, dst, clear, *, beta_lengths=None, beta_cuts=None,
                  beta_layout=None):
    f, s = tuple(fields[i] for i in _FIELDS), tuple(stage[i] for i in _FIELDS)
    pairs, survivors = pi.numel() // 2, vi.numel()
    n = pairs + survivors
    # Carry K/V remain fp32, as in compact(); each next-level load rounds to
    # storage dtype. Survivor scratch prevents writes racing with merge reads.
    out = tuple(torch.empty((n, *x.shape[1:]), device=x.device,
                            dtype=torch.float32 if i < 2 else x.dtype) for i, x in enumerate(f))
    dk, dv = fields[0].size(1), fields[1].size(1)
    bd = triton.next_power_of_2(max(dk, dv))
    if beta_lengths is None:
        _merge[(triton.cdiv(n, 8),)](f, s, out, si, gi, pi, vi, si.numel(), pairs, survivors,
                                   dk, dv, 8, bd, num_warps=4, enable_fp_fusion=False)
    else:
        from litgpt.beta_log_kv import make_layout

        if sum(beta_lengths) != pi.numel():
            raise ValueError("Beta lane lengths must cover the compaction input")
        # The cache can include this host-known layout in its existing batched
        # index upload instead of paying another pageable transfer per level.
        layout = make_layout(beta_lengths, pi.device) if beta_layout is None else beta_layout
        if (layout.ndim != 2 or layout.shape[1] != 3 or layout.dtype != torch.int64
                or layout.device != pi.device or not layout.is_contiguous()
                or len(layout) != sum((n + 3) // 4 for n in beta_lengths)):
            raise ValueError("Beta layout does not match the compaction lanes")
        replay = beta_cuts is not None
        if not replay:
            beta_cuts = torch.empty(len(layout), dtype=torch.uint8, device=pi.device)
        elif beta_cuts.shape != (len(layout),) or beta_cuts.dtype != torch.uint8 or beta_cuts.device != pi.device:
            raise ValueError("recorded Beta cuts do not match the compaction layout")
        if len(layout) or survivors:
            _beta_merge[(len(layout) + triton.cdiv(survivors, 8),)](
                f, s, out, si, gi, pi, vi, layout, beta_cuts, beta_cuts, si.numel(), pairs, survivors, len(layout),
                dk, dv, bd, replay, num_warps=4, enable_fp_fusion=False)
    if survivors + clear.numel():
        _scatter[(triton.cdiv(survivors + clear.numel(), 8),)](
            f, out, vi, dst, clear, survivors, clear.numel(), pairs, True,
            dk, dv, 8, bd, num_warps=4, enable_fp_fusion=False,
        )
    carry = [None] * 13
    for i, x in zip(_FIELDS, out):
        carry[i] = x[:pairs]
    return tuple(carry) if beta_lengths is None else (tuple(carry), beta_cuts)


@triton.jit(do_not_specialize=["N"])
def _top_lightest(F, S, P, IDS, WS, IMP, META, N, B: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                  BB: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    """One saturated top level per program: m lightest-pair merges, each followed by an append.

    The lane's pool P holds its B level rows, then its m staged rows. Slots name
    pool rows, so a merge rewrites one row (the older of the pair) and shifts B
    ids instead of B rows; slot order stays pool order, as in the reference.
    Slot ids and masses live in registers; each step passes them through IDS/WS
    once to read the left-shifted copies. Steps are sequential, so one warp runs
    a lane and reductions stay in-warp.
    """
    lane = tl.program_id(0).to(tl.int64)
    top = tl.load(META + lane)
    start = tl.load(META + N + lane)
    m = tl.load(META + 2 * N + lane).to(tl.int32)
    pool = tl.load(META + 3 * N + lane)
    d = tl.arange(0, BD).to(tl.int64)
    r = tl.arange(0, BT).to(tl.int64)
    # Staged rows enter in the storage dtypes, like the reference's `.to(f.dtype)`.
    for r0 in range(0, B + m, BT):
        row = r0 + r
        level = row < B
        staged = (row >= B) & (row < B + m)
        for f in tl.static_range(8):
            dim = DK if f == 0 else DV if f == 1 else 1
            mask = (d < dim)[None, :]
            a = tl.load(F[f] + (top + row)[:, None] * dim + d[None, :], level[:, None] & mask, 0)
            s = tl.load(S[f] + (start + row - B)[:, None] * dim + d[None, :], staged[:, None] & mask, 0)
            value = tl.where(level[:, None], a, s.to(F[f].dtype.element_ty))
            tl.store(P[f] + (pool + row)[:, None] * dim + d[None, :], value, (level | staged)[:, None] & mask)
    tl.debug_barrier()
    j = tl.arange(0, BB)
    first = j < B
    ids = j
    w = tl.load(P[2] + pool + j, first, 0.0)
    scratch = lane * BB + j
    for t in range(m):
        tl.store(IDS + scratch, ids, first)
        tl.store(WS + scratch, w, first)
        tl.debug_barrier()  # Also orders the previous step's merged row before its reads.
        later = j < B - 1
        nxt = tl.load(IDS + scratch + 1, later, 0)
        wn = tl.load(WS + scratch + 1, later, 0.0)
        # Masses are >= 0, so float bits order like values: one min over
        # (pair mass bits, slot) finds the first minimal pair, as `argmin`.
        key = ((w + wn).to(tl.int32, bitcast=True).to(tl.int64) << 32) | j.to(tl.int64)
        i = (tl.min(tl.where(later, key, 9223372036854775807), 0) & 0xFFFFFFFF).to(tl.int32)
        pick = j == i
        ia = pool + tl.sum(tl.where(pick, ids, 0), 0).to(tl.int64)
        ib = pool + tl.sum(tl.where(pick, nxt, 0), 0).to(tl.int64)
        wa = tl.sum(tl.where(pick, w, 0.0), 0)
        wb = tl.sum(tl.where(pick, wn, 0.0), 0)
        # The pair merges into the older row: read both rows, then write.
        alpha = tl.div_rn(wa, tl.maximum(wa + wb, 1.e-8))
        ka = tl.load(P[0] + ia * DK + d, d < DK, 0).to(tl.float32)
        kb = tl.load(P[0] + ib * DK + d, d < DK, 0).to(tl.float32)
        va = tl.load(P[1] + ia * DV + d, d < DV, 0).to(tl.float32)
        vb = tl.load(P[1] + ib * DV + d, d < DV, 0).to(tl.float32)
        both = (wa > 0) & (wb > 0)
        lo_a, lo_b = tl.load(P[3] + ia), tl.load(P[3] + ib)
        hi_a, hi_b = tl.load(P[4] + ia), tl.load(P[4] + ib)
        lo = tl.where(both, tl.minimum(lo_a, lo_b), tl.where(wa > 0, lo_a, lo_b))
        hi = tl.where(both, tl.maximum(hi_a, hi_b), tl.where(wa > 0, hi_a, hi_b))
        sum_wp = tl.load(P[5] + ia) + tl.load(P[5] + ib)
        order = tl.minimum(tl.load(P[6] + ia), tl.load(P[6] + ib))
        pad = tl.load(P[7] + ia) & tl.load(P[7] + ib)
        tl.debug_barrier()
        tl.store(P[0] + ia * DK + d, (alpha * ka + (1.0 - alpha) * kb).to(P[0].dtype.element_ty), d < DK)
        tl.store(P[1] + ia * DV + d, (alpha * va + (1.0 - alpha) * vb).to(P[1].dtype.element_ty), d < DV)
        tl.store(P[2] + ia, wa + wb)
        tl.store(P[3] + ia, lo)
        tl.store(P[4] + ia, hi)
        tl.store(P[5] + ia, sum_wp)
        tl.store(P[6] + ia, order)
        tl.store(P[7] + ia, pad)
        # Slots before the pair keep their rows, the pair's slot names the merged
        # row, later slots shift left and the staged entry takes the last slot.
        incoming = tl.load(P[2] + pool + B + t)
        ids = tl.where(j < i, ids, tl.where(pick, (ia - pool).to(tl.int32), tl.where(later, nxt, B + t)))
        w = tl.where(j < i, w, tl.where(pick, wa + wb, tl.where(later, wn, incoming)))
        tl.debug_barrier()  # Every thread has read this step's shifted copies.
    tl.store(IDS + scratch, ids, first)
    tl.debug_barrier()
    for r0 in range(0, B, BT):
        row = r0 + r
        live = row < B
        src = pool + tl.load(IDS + lane * BB + row, live, 0).to(tl.int64)
        for f in tl.static_range(8):
            dim = DK if f == 0 else DV if f == 1 else 1
            mask = live[:, None] & (d < dim)[None, :]
            value = tl.load(P[f] + src[:, None] * dim + d[None, :], mask, 0)
            tl.store(F[f] + (top + row)[:, None] * dim + d[None, :], value, mask)
        tl.store(IMP + top + row, tl.zeros([BT], IMP.dtype.element_ty), live)


def top_lightest(fields, importance, stage, meta, pool_rows, width):
    """Gamma's lightest-pair overflow of saturated top levels, one program per level.

    `meta` [4, n] (int64) holds each level's flat row of slot 0, its first
    staged row in `stage`, its staged count m >= 1 and its offset in a pool of
    `pool_rows` = sum(width + m) rows. Per staged row, the adjacent pair with the
    smallest combined mass merges (ties: the oldest), later slots shift left
    and the row takes the last slot; merged K/V round to the storage dtype each
    step. Importance of the written slots is cleared.
    """
    n = meta.size(1)
    if not n:
        return
    f, s = tuple(fields[i] for i in _FIELDS), tuple(stage[i] for i in _FIELDS)
    pool = tuple(x.new_empty((pool_rows, *x.shape[1:])) for x in f)
    bb = triton.next_power_of_2(width)
    ids = torch.empty((n, bb), dtype=torch.int32, device=meta.device)
    masses = torch.empty((n, bb), dtype=torch.float32, device=meta.device)
    dk, dv = fields[0].size(1), fields[1].size(1)
    _top_lightest[(n,)](
        f, s, pool, ids, masses, importance, meta.contiguous(), n, width, dk, dv, bb, 8,
        triton.next_power_of_2(max(dk, dv)), num_warps=1, enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=["NR", "START"])
def _centroid(K, MU, NE, OUT_MU, OUT_NE, META, NR, START, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr = 1):
    row = tl.program_id(0).to(tl.int64)
    r = START + row
    d = tl.arange(0, BD).to(tl.int64)
    cluster = tl.load(META + r).to(tl.int64)
    begin = tl.load(META + 2 * NR + r).to(tl.int64)
    length = tl.load(META + 3 * NR + r)
    forget = tl.load(META + 4 * NR + r).to(tl.int32).to(tl.float32, bitcast=True)
    acc = tl.full((BD,), 0., tl.float32)
    # BT=1 is the bit-exact reference. BT=32 parallelizes tokens as well as
    # features; fixed tiles avoid atomics and preserve reproducible ordering.
    if BT == 1:
        for i in range(length):
            acc = acc + tl.load(K + (begin + i) * D + d, d < D, 0).to(tl.float32)
    else:
        t = tl.arange(0, BT).to(tl.int64)
        for i in range(0, length, BT):
            values = tl.load(K + (begin + i + t[:, None]) * D + d[None, :],
                             (i + t[:, None] < length) & (d[None, :] < D), 0).to(tl.float32)
            acc = acc + tl.sum(values, axis=0)
    pre = tl.load(NE + cluster) * forget
    n = length.to(tl.float32)
    denom = pre + n
    mu = tl.load(MU + cluster * D + d, d < D, 0)
    value = tl.where(pre > 0, tl.div_rn(pre * mu + acc, denom), tl.div_rn(acc, n))
    # Input state is read-only throughout this launch. A separate launch
    # commits outputs, so no warp/CTA can observe a partially updated count.
    tl.store(OUT_MU + row * D + d, value, d < D)
    tl.store(OUT_NE + row, denom)


@triton.jit(do_not_specialize=["START", "COUNT"])
def _centroid_commit(MU, NE, OUT_MU, OUT_NE, META, START, COUNT,
                     D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD).to(tl.int64)
    live = row < COUNT
    cluster = tl.load(META + START + row, live, 0).to(tl.int64)
    mask = live[:, None] & (d < D)[None, :]
    value = tl.load(OUT_MU + row[:, None] * D + d[None, :], mask, 0)
    denom = tl.load(OUT_NE + row, live, 0)
    tl.store(MU + cluster[:, None] * D + d[None, :], value, mask)
    tl.store(NE + cluster, denom, live)


def centroid(k, mu, n_eff, metadata, start, count, *, token_tile=1):
    # Temporary storage is O(updated clusters * D), independent of token count.
    out_mu = mu.new_empty((count, k.size(1)))
    out_ne = n_eff.new_empty(count)
    bd = triton.next_power_of_2(k.size(1))
    _centroid[(count,)](k, mu, n_eff, out_mu, out_ne, metadata, metadata.size(1), start, k.size(1),
                        bd, token_tile, num_warps=4, enable_fp_fusion=False)
    _centroid_commit[(triton.cdiv(count, 8),)](
        mu, n_eff, out_mu, out_ne, metadata, start, count, k.size(1), bd, 8,
        num_warps=4, enable_fp_fusion=False,
    )


def centroid_parallel(k, mu, n_eff, metadata, start, count):
    centroid(k, mu, n_eff, metadata, start, count, token_tile=32)


@triton.jit(do_not_specialize=["N", "P", "A"])
def _alpha_partition(K, V, POS, INDEX, EK, EV, EP, VALID, AK, AV, AP, N, P, A,
                     G: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                     BT: tl.constexpr, BD: tl.constexpr):
    """Copy exact and archived rows together; masked rows are real zero writes."""
    b, g = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    row = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    live = row < P + A
    src = tl.load(INDEX + b * (P + A) + row, live, -1).to(tl.int64)
    token = live & (src >= 0)
    base = (b * G + g) * N + src
    k = tl.load(K + base[:, None] * DK + d[None, :], token[:, None] & (d < DK)[None, :], 0)
    v = tl.load(V + base[:, None] * DV + d[None, :], token[:, None] & (d < DV)[None, :], 0)
    keep, archive = live & (row < P), live & (row >= P)
    exact_row = (b * G + g) * P + row
    archive_row = (b * G + g) * A + row - P
    tl.store(EK + exact_row[:, None] * DK + d[None, :], k, keep[:, None] & (d < DK)[None, :])
    tl.store(EV + exact_row[:, None] * DV + d[None, :], v, keep[:, None] & (d < DV)[None, :])
    tl.store(AK + archive_row[:, None] * DK + d[None, :], k, archive[:, None] & (d < DK)[None, :])
    tl.store(AV + archive_row[:, None] * DV + d[None, :], v, archive[:, None] & (d < DV)[None, :])
    if g == 0:
        pos = tl.load(POS + b * N + src, token, 0)
        tl.store(EP + b * P + row, pos, keep)
        tl.store(VALID + b * P + row, token, keep)
        tl.store(AP + b * A + row - P, pos, archive)


def alpha_partition(k, v, pos, indices, exact):
    """Contiguous cat inputs are independent of the persistent exact outputs.

    Indices are [batch, exact capacity + archive width], padded with -1.
    No reduction or scoring occurs here: every retained value is copied exactly.
    """
    ek, ev, ep, valid = exact
    b, g, n, dk = k.shape
    p, a, dv = ek.size(2), indices.size(1) - ek.size(2), v.size(-1)
    ak, av = k.new_empty((b, g, a, dk)), v.new_empty((b, g, a, dv))
    ap = pos.new_empty((b, a))
    _alpha_partition[(triton.cdiv(p + a, 16), b, g)](
        k, v, pos, indices, ek, ev, ep, valid, ak, av, ap, n, p, a,
        g, dk, dv, 16, triton.next_power_of_2(max(dk, dv)), num_warps=4,
    )
    return ak, av, ap


@triton.jit
def _round_group32_units(units):
    lower = tl.floor(units)
    part = units - lower
    up = (part > .5) | ((part == .5) & ((lower.to(tl.int32) & 1) != 0))
    return tl.minimum(tl.maximum(lower + up.to(tl.float32), -127.), 127.)


@triton.jit
def _group32_codes(grouped):
    scale = tl.div_rn(tl.max(tl.abs(grouped), 1), 127.)
    units = tl.div_rn(grouped, tl.where(scale > 0, scale, 1.)[:, None])
    return _round_group32_units(units), scale.to(tl.bfloat16)


@triton.jit(do_not_specialize=["N"])
def _store_int8_rows(F, S, X, SCALE, DST, N, BT: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    live = r < N
    dst = tl.load(DST + r, live, 0)
    d = tl.arange(0, 128)
    g = tl.arange(0, 4)
    for i in tl.static_range(2):
        x = tl.load(X[i] + r[:, None] * 128 + d[None, :], live[:, None], 0).to(tl.float32)
        scale = tl.load(SCALE[i] + r[:, None] * 4 + g[None, :], live[:, None], 0)
        divisor = tl.reshape(tl.where(scale == 0, 1., scale), (BT * 4, 1))
        units = tl.div_rn(tl.reshape(x, (BT * 4, 32)), divisor)
        codes = _round_group32_units(tl.where(units == units, units, 0.))
        tl.store(F[i] + dst[:, None] * 128 + d[None, :], tl.reshape(codes, (BT, 128)).to(tl.int8), live[:, None])
        tl.store(S[i] + dst[:, None] * 4 + g[None, :], scale.to(tl.bfloat16), live[:, None])
    for i in tl.static_range(2, 8):
        tl.store(F[i] + dst, tl.load(X[i] + r, live, 0), live)


def _store_private_rows(cache, fields, dst, rows, ranges):
    """Only accept destinations expanded from these private page ranges."""
    from litgpt.log_kv_int8 import _group32_scale

    n, capacity = dst.numel(), len(fields[0])
    outputs = tuple(fields[i] for i in _FIELDS)
    inputs = tuple(rows[i] for i in _FIELDS)
    scales = (cache.level_k_scale, cache.level_v_scale)
    if (not n or dst.ndim != 1 or dst.dtype != torch.long
            or any(x.device != dst.device or not x.is_contiguous() or x.is_neg()
                   for x in (*outputs, *scales, *inputs, dst))
            or any(x.shape != (n, 128) or x.dtype not in (torch.float32, torch.bfloat16) for x in inputs[:2])
            or any(x.shape != (capacity, 128) or x.dtype != torch.int8 for x in outputs[:2])
            or any(x.numel() != capacity * 4 or x.shape[-1] != 4 or x.dtype != torch.bfloat16 for x in scales)
            or any(x.shape != (n,) for x in inputs[2:]) or any(x.shape != (capacity,) for x in outputs[2:])
            or tuple(x.dtype for x in outputs[2:]) != (torch.float32, torch.int32, torch.int32, torch.int64,
                                                      torch.int32, torch.bool)
            or inputs[2].dtype != torch.float32 or inputs[7].dtype != torch.bool
            or any(x.dtype not in (torch.int32, torch.int64) for x in inputs[3:7])):
        return False
    targets = {x.untyped_storage().data_ptr() for x in (*outputs, *scales)}
    if len(targets) != 10 or any(x.untyped_storage().data_ptr() in targets for x in (*inputs, dst)):
        return False
    spans = sorted(ranges)
    if (sum(b - a for a, b in spans) != n or any(not 0 <= a < b <= capacity for a, b in spans)
            or any(b > c for (_, b), (c, _) in zip(spans, spans[1:]))):
        raise ValueError("invalid or overlapping private ladder store destinations")
    # Preserve PyTorch's scalar division by 127, including rounding near half-integer codes.
    fp32 = tuple(_group32_scale(x.float().view(n, 4, 32)) for x in inputs[:2])
    _store_int8_rows[(triton.cdiv(n, 8),)](outputs, scales, inputs, fp32, dst, n, 8,
                                         num_warps=4, enable_fp_fusion=False)
    return True


@triton.jit
def _store_group32(C, S, row, d, value, D: tl.constexpr):
    codes, scale = _group32_codes(tl.reshape(value.to(tl.float32), (D // 32, 32)))
    tl.store(C + row * D + d, tl.reshape(codes, (D,)).to(tl.int8))
    tl.store(S + row * (D // 32) + tl.arange(0, D // 32), scale)


@triton.jit
def _shared_tier(F, S, SCALES, DIRTY, TAG, STEPS, GROUP, OFFSETS, ORDER, CLUSTERS, DISTORTION, COPIES, OWNER_LINKS,
                 K: tl.constexpr, B: tl.constexpr, L: tl.constexpr,
                 CAP: tl.constexpr, WIDTH: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr,
                 BD: tl.constexpr, REPLAY: tl.constexpr, INT8: tl.constexpr, TRACK: tl.constexpr, TRACE: tl.constexpr,
                 CAPTURE: tl.constexpr, SCORE_FIELDS: tl.constexpr, RECENTER: tl.constexpr, FIXED_TOP: tl.constexpr):
    program = tl.program_id(0)
    lane = tl.load(GROUP + program).to(tl.int64)
    BASE = lane * K * L * B
    TAG += lane * CAP
    begin = tl.load(OFFSETS + program)
    end = tl.load(OFFSETS + program + 1)
    slot = tl.arange(0, WIDTH)
    phys = BASE + ((slot // B) * L + L - 1) * B + slot % B
    tag = tl.load(TAG + slot, slot < CAP, -1).to(tl.int32)
    w = tl.load(F[2] + phys, slot < CAP, 0).to(tl.float32)
    age = tl.load(F[3] + phys, slot < CAP, 0).to(tl.int64)
    d = tl.arange(0, BD)
    if not REPLAY:
        # Rebuild register-local links once per occupied group, without persistent metadata.
        key = (tag.to(tl.int64) << 55) | (age << 16) | slot.to(tl.int64)
        ordered = tl.sort(tl.where((slot < CAP) & (tag >= 0), key, 9223372036854710272 | slot.to(tl.int64)))
        ids = (ordered & 65535).to(tl.int32)
        right = tl.gather(ids, tl.minimum(slot + 1, WIDTH - 1), 0)
        tag_order = tl.gather(tag, ids, 0)
        same = (slot + 1 < WIDTH) & (tag_order >= 0) & (tag_order == tl.gather(tag, right, 0))
        by_slot = tl.sort((ids.to(tl.int64) << 16) | tl.where(same, right, 65535).to(tl.int64))
        links = (by_slot & 65535).to(tl.int32)
    for i in range(begin, end):
        step = tl.load(ORDER + i)
        cluster = tl.load(CLUSTERS + step)
        new_age = tl.load(S[3] + step).to(tl.int64)

        if REPLAY:
            left = tl.load(STEPS + step * 2)
            dest = tl.load(STEPS + step * 2 + 1)
        else:
            dest = tl.min(tl.where((slot < CAP) & (tag < 0), slot, WIDTH), 0)
            if FIXED_TOP:
                # The terms include only occupied slots (unused and padded tags are -1).
                owned = tl.sum((tag == cluster).to(tl.int32), 0)
                dest = tl.where(owned >= B, WIDTH, dest)
            left = -1
            if dest == WIDTH:
                live = links < CAP
                if FIXED_TOP:
                    live = live & (tag == cluster)
                right = tl.minimum(links, WIDTH - 1)
                mass = w + tl.gather(w, right, 0)
                smallest = tl.min(tl.where(live, mass, float("inf")), 0)
                oldest = tl.min(tl.where(live & (mass == smallest), age, 9223372036854775807), 0)
                left = tl.min(tl.where(live & (mass == smallest) & (age == oldest), slot, WIDTH), 0)
                dest = tl.sum(tl.where(slot == left, links, 0), 0)
                successor = tl.sum(tl.where(slot == dest, links, 0), 0)
                links = tl.where(slot == left, successor, links)
            # Delayed Alpha evictions may precede existing entries in this cluster.
            member = (slot < CAP) & (slot != dest) & (tag == cluster)
            age_key = (age << 16) | slot.to(tl.int64)
            insert_key = (new_age << 16) | dest.to(tl.int64)
            pred = tl.max(tl.where(member & (age_key < insert_key), age_key, -1), 0)
            succ = tl.min(tl.where(member & (age_key > insert_key), age_key, 9223372036854775807), 0)
            links = tl.where((pred >= 0) & (slot == (pred & 65535)), dest, links)
            links = tl.where(slot == dest, (succ & 65535).to(tl.int32), links)
            tl.store(STEPS + 2 * step, left)
            tl.store(STEPS + 2 * step + 1, dest)
        z = BASE + ((dest // B) * L + L - 1) * B + dest % B
        if TRACK:
            tl.store(DIRTY + z, 1)
        if left >= 0:
            a = BASE + ((left // B) * L + L - 1) * B + left % B
            if TRACK:
                tl.store(DIRTY + a, 1)
            wa = tl.sum(tl.where(slot == left, w, 0.0), 0)
            wz = tl.sum(tl.where(slot == dest, w, 0.0), 0)
            total = wa + wz
            alpha = tl.div_rn(wa, tl.maximum(total, 1.e-8))
            if CAPTURE or RECENTER:
                pa = tl.load(F[3] + a)
                pz = tl.load(F[3] + z)
            if RECENTER:
                if (wa > 0.0) & (wz > 0.0):
                    tl.store(OWNER_LINKS + 2 * step, tl.maximum(pa, pz))
                    tl.store(OWNER_LINKS + 2 * step + 1, tl.minimum(pa, pz))
            if CAPTURE:
                pick_a = (wa == 1.0) & (total > 1.0)
                pick_z = (wz == 1.0) & (total > 1.0)
                tl.store(COPIES[0] + 2 * step, pa, pick_a)
                tl.store(COPIES[0] + 2 * step + 1, pz, pick_z)
                tl.store(COPIES[1] + 2 * step, pz, pick_a & pick_z)
                tl.store(COPIES[1] + 2 * step + 1, pa, pick_a & pick_z)
            for f in tl.static_range(2):
                dim = DK if f == 0 else DV
                x = tl.load(F[f] + a * dim + d, d < dim, 0).to(tl.float32)
                y = tl.load(F[f] + z * dim + d, d < dim, 0).to(tl.float32)
                if INT8:
                    x *= tl.load(SCALES[f] + a * (dim // 32) + d // 32).to(tl.float32)
                    y *= tl.load(SCALES[f] + z * (dim // 32) + d // 32).to(tl.float32)
                if TRACE or CAPTURE:
                    if (wa == 1.0) | (wz == 1.0):
                        energy = tl.sum(wa * x * x + wz * y * y, 0) / total
                        delta = x - y
                        diff2 = tl.sum(delta * delta, 0)
                        residual = diff2 / tl.maximum(energy, 1.e-12)
                        dst = DISTORTION + 2 * SCORE_FIELDS * step
                        tl.store(dst + f, residual * (1.0 - alpha) * (1.0 - alpha))
                        tl.store(dst + SCORE_FIELDS + f, residual * alpha * alpha)
                        if SCORE_FIELDS == 3 and f == 0:
                            # Live resident keys, before either slot is overwritten.
                            tl.store(dst + 2, diff2 / DK)
                if CAPTURE:
                    tl.store(COPIES[f + 2] + (2 * step) * dim + d, x, pick_a & (d < dim))
                    tl.store(COPIES[f + 2] + (2 * step + 1) * dim + d, y, pick_z & (d < dim))
                combined = alpha*x + (1.-alpha)*y
                if INT8:
                    _store_group32(F[f], SCALES[f], a, d, combined, BD)
                else:
                    tl.store(F[f] + a * dim + d, combined, d < dim)
            tl.store(F[2] + a, total)
            for f in tl.static_range(3, 8):
                x, y = tl.load(F[f] + a), tl.load(F[f] + z)
                if f == 3 or f == 4:
                    merged = tl.minimum(x, y) if f == 3 else tl.maximum(x, y)
                    m = tl.where((wa > 0) & (wz > 0), merged, tl.where(wa > 0, x, y))
                    if f == 3:
                        age = tl.where(slot == left, m, age)
                elif f == 5:
                    m = x + y
                else:
                    m = tl.minimum(x.to(tl.int64), y.to(tl.int64))
                tl.store(F[f] + a, m)
            w = tl.where(slot == left, total, w)
        tl.debug_barrier()
        for f in tl.static_range(8):
            dim = DK if f == 0 else DV if f == 1 else 1
            val = tl.load(S[f] + step * dim + d, d < dim, 0)
            if INT8 and f < 2:
                _store_group32(F[f], SCALES[f], z, d, val, BD)
            else:
                tl.store(F[f] + z * dim + d, val, d < dim)
        tag = tl.where(slot == dest, cluster.to(tl.int32), tag)
        age = tl.where(slot == dest, new_age, age)
        w = tl.where(slot == dest, tl.load(S[2] + step), w)
        tl.debug_barrier()
    tl.store(TAG + slot, tag, slot < CAP)


def shared_tier_batch(cache, jobs, *, trace_distortion=False, trace_gain=False):
    """One program per (batch, KV group); stable order preserves the serial insertion plan."""
    from litgpt.log_kv_cache import _upload
    fields = cache._semantic_flat_level_fields()
    payload = tuple(torch.cat([block[i] for _, _, block, _, _ in jobs]).contiguous() for i in _FIELDS)
    sizes = [len(block[0]) for _, _, block, _, _ in jobs]
    replay = jobs[0][-1]
    parts = [steps for _, _, _, steps, _ in jobs]
    device = payload[0].device
    if any(x.shape != (n, 2) or x.dtype != torch.int32 or x.device != device for x, n in zip(parts, sizes)):
        raise ValueError("recorded shared tier steps do not match the insertion layout")
    steps = torch.cat(parts) if replay else torch.empty((sum(sizes), 2), dtype=torch.int32, device=device)
    capture = cache._copy_candidates is not None and not replay
    recenter = cache._copy_recenter
    owner_links = (torch.full_like(steps, -1) if recenter is not None else steps)
    trace_distortion = trace_distortion or trace_gain
    distortion = steps
    score_fields = 3 if trace_gain else 2
    if trace_distortion or capture:
        distortion = torch.full((len(steps), 2, score_fields), float("nan"), dtype=torch.float32, device=device)
    copies = (steps,) * 4
    if capture:
        positions = torch.full((len(steps), 2), -1, dtype=torch.int64, device=device)
        copies = (positions, positions.clone(),
                  torch.empty((len(steps), 2, cache.k_dim), dtype=torch.float32, device=device),
                  torch.empty((len(steps), 2, cache.v_dim), dtype=torch.float32, device=device))
    lanes = np.concatenate([np.repeat(np.asarray(lane), counts, axis=0) for lane, counts, _, _, _ in jobs])
    groups = lanes[:, 0] * cache.n_groups + lanes[:, 1]
    unique, counts = np.unique(groups, return_counts=True)
    offsets = np.r_[0, counts.cumsum()]
    order = np.argsort(groups, kind="stable")
    meta = _upload(np.concatenate((unique, offsets, order, lanes[:, 2])).astype(np.int32), device)
    group, offsets, order, clusters = meta.split([len(unique), len(offsets), len(order), len(order)])
    cap = cache.K_max * cache.B
    if cap >= 65536 or cache.K_max > 128 or cache.max_seq_length >= 1 << 39:
        raise ValueError("shared tier sort key exceeds its cluster, position or slot field")
    scales = (cache.level_k_scale, cache.level_v_scale) if cache.real_int8 else (fields[2], fields[2])
    dirty = cache.sim_round_ladder
    with logkv_timed("route_shared_tier", enabled=not replay):
        _shared_tier[(len(unique),)](
            tuple(fields[i] for i in _FIELDS), payload, scales, dirty if dirty is not None else fields[2],
            cache.tier_cluster, steps, group, offsets, order, clusters, distortion, copies, owner_links,
            cache.K_max, cache.B, cache.L_alloc, cap,
            triton.next_power_of_2(cap), cache.k_dim, cache.v_dim,
            triton.next_power_of_2(max(cache.k_dim, cache.v_dim)), replay, cache.real_int8, dirty is not None,
            trace_distortion, capture, score_fields, recenter is not None, cache.ablation == "fixed_top",
            num_warps=8, enable_fp_fusion=False,
        )
    if recenter is not None:
        start = 0
        for lane_rows, lengths, _, _, _ in jobs:
            end = start + sum(lengths)
            child, root = owner_links[start:end].unbind(-1)
            recenter.record_links(cache, lane_rows, lengths, child[:, None], root[:, None])
            start = end
    if len(steps):
        cache._shared_tier_started = True
    diagnostics = logkv_cache_diagnostics(cache)
    if diagnostics is not None:
        phase = "replay" if replay else "route"
        diagnostics.rows[phase]["moved_rows"] += len(steps)
        diagnostics.tier_merges[phase].append(steps[:, 0])
    if not replay:
        with logkv_timed("route_update_record"):
            for dest, source in zip(parts, steps.split(sizes)):
                dest.copy_(source)
    if capture:
        positions, partners, keys, values = copies
        scores = distortion[..., :2].sum(-1)
        start = 0
        for lanes, lengths, _, _, _ in jobs:
            for (batch, group, _), n in zip(lanes, lengths):
                section = slice(start, start + n)
                cache._copy_candidates.setdefault((batch, group), []).append(
                    (positions[section].flatten(), partners[section].flatten(), scores[section].flatten(),
                     keys[section].flatten(0, 1), values[section].flatten(0, 1)))
                start += n
    if trace_distortion:
        return distortion.split(sizes)


@triton.jit
def _round_int8_groups(X, GROUPS, ROWS: tl.constexpr):
    group = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    live = group[:, None] < GROUPS
    values = tl.load(X + idx, live, 0).to(tl.float32)
    codes, scale = _group32_codes(values)
    tl.store(X + idx, codes * scale.to(tl.float32)[:, None], live)


def round_int8_groups(buffer):
    groups = buffer.numel() // 32
    if groups:
        _round_int8_groups[(triton.cdiv(groups, 32),)](buffer, groups, 32, num_warps=4)


@triton.jit
def _round_rows(K, V, FLAGS, N, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = tl.load(FLAGS + row, row < N, 0)
    if tl.sum(active.to(tl.int32), 0) > 0:
        changed = tl.full((BLOCK,), False, tl.int1)
        offset = row[:, None] * D + tl.arange(0, D)[None, :]
        for src in tl.static_range(2):
            x = K if src == 0 else V
            before = tl.load(x + offset, active[:, None], 0)
            groups = tl.reshape(before.to(tl.float32), (BLOCK * D // 32, 32))
            codes, scale = _group32_codes(groups)
            after = tl.reshape(codes * scale.to(tl.float32)[:, None], (BLOCK, D)).to(before.dtype)
            tl.store(x + offset, after, active[:, None])
            changed |= tl.max((after != before).to(tl.int32), 1) != 0
        tl.store(FLAGS + row, changed, active)


def round_rows(keys, values, dirty):
    _round_rows[(triton.cdiv(dirty.numel(), 8),)](keys, values, dirty, dirty.numel(), keys.size(-1), 8,
                                                  num_warps=4, enable_fp_fusion=False)
