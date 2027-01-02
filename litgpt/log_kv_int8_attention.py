"""Tiled group-32 KV reads with online softmax. Short queries split the prefix across CTAs."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _read(C, S, row, d, valid, D: tl.constexpr):
    code = tl.load(C + row[:, None] * D + d[None, :], valid[:, None], 0)
    scale = tl.load(S + row[:, None] * (D // 32) + d[None, :] // 32, valid[:, None], 0)
    return code.to(tl.float32) * scale.to(tl.float32)


@triton.jit
def _decode_reduce(PARTIAL, LSE, OUT, CHUNKS, BLOCK: tl.constexpr):
    # Both GQA launch layouts write contiguous [split, batch * heads, 128].
    head = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * 32 + tl.arange(0, 32)
    s = tl.arange(0, BLOCK)
    row = s * tl.num_programs(0) + head
    log_z = tl.load(LSE + row, s < CHUNKS, -float("inf"))
    peak = tl.max(log_z, 0)
    empty = peak == -float("inf")
    p = tl.exp(log_z - tl.where(empty, 0., peak))
    p = p / tl.where(empty, 1., tl.sum(p, 0))
    values = tl.load(PARTIAL + row[:, None] * 128 + d[None, :], (log_z != -float("inf"))[:, None], 0.)
    tl.store(OUT + head * 128 + d, tl.sum(values * p[:, None], 0))


@triton.jit
def _attention(Q, CK, CV, LK, LV, LKS, LVS, W, PAGE_OFFSETS, AK, AV, AKS, AVS, POS, VALID, OFF,
               COS, SIN, RK, RV, OUT, LSE, N, A, R, T, QT, SCALE,
               Q0, Q1, Q2, Q3, K0, K1, K2, K3, V0, V1, V2, V3,
               G: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DR: tl.constexpr,
               ACAP: tl.constexpr, GROUP_POOL: tl.constexpr, EXACT_POST_ROPE: tl.constexpr,
               COPY_LOGIT_BIAS: tl.constexpr, PAGE_WIDTH: tl.constexpr,
               LOG_SCALE: tl.constexpr, MAX_MASS: tl.constexpr, LARGE_LOG_MASS: tl.constexpr,
               RCAP: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
               CAUSAL: tl.constexpr, SPLIT: tl.constexpr, SLICE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    qi = tl.program_id(0) * BQ + tl.arange(0, BQ)
    head = tl.program_id(1).to(tl.int64)
    batch, h = head // H, head % H
    group = h // (H // G)
    lane = batch * G + group
    rope_dtype: tl.constexpr = tl.float32 if Q.dtype.element_ty == tl.float32 else COS.dtype.element_ty
    d = tl.arange(0, D)
    q = tl.load(Q + batch*Q0 + h*Q1 + qi[:, None]*Q2 + d[None, :]*Q3, qi[:, None] < QT, 0)
    if GROUP_POOL:
        offset = tl.load(OFF + group)
        quota = tl.load(OFF + group + 1) - offset
        base = batch * tl.load(OFF + G) + offset
        meta_base = base
    else:
        quota = ACAP
        base = lane * ACAP
        meta_base = batch * ACAP
    peak = tl.full((BQ,), -float("inf"), tl.float32)
    denom = tl.full((BQ,), 0., tl.float32)
    acc = tl.full((BQ, D), 0., tl.float32)
    end = N + A + R + T
    start = 0
    if SPLIT:
        start = tl.program_id(2) * SLICE
        end = tl.minimum(end, start + SLICE)
    for i in range(start, end, BK):
        s = i + tl.arange(0, BK)
        ladder = (s < N) & (s < end)
        row = lane * N + s
        if PAGE_WIDTH:
            # Preserve the original softmax tile order across private page rotations.
            row += tl.load(PAGE_OFFSETS + row // PAGE_WIDTH, ladder, 0)
        mass = tl.load(W + row, ladder, 0)
        ladder = ladder & (mass > 0)
        if MAX_MASS:
            ladder = ladder & (mass <= MAX_MASS)
        key = _read(LK, LKS, row, d, ladder, D)
        value = _read(LV, LVS, row, d, ladder, D)
        e = s - N
        exact = (e >= 0) & (e < A) & (e < quota) & (s < end)
        erow = base + e
        meta_row = meta_base + e
        exact = exact & tl.load(VALID + meta_row, exact, 0)
        if (i < N + A) & (i + BK > N):
            raw = _read(AK, AKS, erow, d, exact, D).to(q.dtype).to(tl.float32)
            if not EXACT_POST_ROPE:
                pos = tl.load(POS + meta_row, exact, 0).to(tl.int64)
                other = tl.where(d < DR // 2, d + DR // 2, d - DR // 2)
                rot = _read(AK, AKS, erow, other, exact, D).to(q.dtype).to(tl.float32)
                cos = tl.load(COS + pos[:, None]*CS0 + d[None, :]*CS1, exact[:, None] & (d < DR)[None, :], 0)
                sin = tl.load(SIN + pos[:, None]*SS0 + d[None, :]*SS1, exact[:, None] & (d < DR)[None, :], 0)
                # Match the two separately rounded products in PyTorch RoPE.
                rotated = ((raw*cos).to(rope_dtype).to(tl.float32)
                           + (tl.where(d < DR // 2, -rot, rot)*sin).to(rope_dtype).to(tl.float32))
                raw = tl.where(d[None, :] < DR, rotated, raw)
            key += raw
            value += _read(AV, AVS, erow, d, exact, D)
        r = e - A
        recent = (r >= 0) & (r < R) & (s < end)
        t = r - R
        current = (t >= 0) & (t < T) & (s < end)
        if i + BK > N + A:
            key += tl.load(RK + (lane*RCAP+r[:, None])*D + d[None, :], recent[:, None], 0)
            value += tl.load(RV + (lane*RCAP+r[:, None])*D + d[None, :], recent[:, None], 0)
            key += tl.load(CK + batch*K0 + group*K1 + t[:, None]*K2 + d[None, :]*K3, current[:, None], 0)
            value += tl.load(CV + batch*V0 + group*V1 + t[:, None]*V2 + d[None, :]*V3, current[:, None], 0)
        logits = tl.dot(q, tl.trans(key.to(q.dtype)), input_precision="ieee") * SCALE
        if LOG_SCALE != 0.0 and MAX_MASS != 1:
            if i < N:
                if LARGE_LOG_MASS != 0.0:
                    mass = tl.where(mass >= 4, LARGE_LOG_MASS, mass)
                bias = (LOG_SCALE * tl.log(tl.maximum(mass, 1.))).to(q.dtype).to(tl.float32)
                logits += bias[None, :] * ((1. / SCALE).to(q.dtype).to(tl.float32) * SCALE)
        if EXACT_POST_ROPE and COPY_LOGIT_BIAS != 0.0:
            logits += tl.where(exact[None, :], COPY_LOGIT_BIAS, 0.0)
        live = (ladder | exact | recent | current)[None, :]
        if CAUSAL:
            live = live & (~current[None, :] | (t[None, :] <= (T-QT+qi)[:, None]))
        logits = tl.where(live, logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, 1))
        safe = tl.where(new_peak == -float("inf"), 0., new_peak)
        decay = tl.exp(peak-safe)
        prob = tl.exp(logits-safe[:, None])
        acc = acc * decay[:, None] + tl.dot(prob.to(q.dtype), value.to(q.dtype), input_precision="ieee")
        denom = denom * decay + tl.sum(prob, 1)
        peak = new_peak
    dst = head * QT + qi
    if SPLIT:
        dst += tl.program_id(2).to(tl.int64) * tl.num_programs(1) * QT
        tl.store(LSE + dst, peak + tl.log(denom), qi < QT)
    tl.store(OUT + dst[:, None]*D + d[None, :], acc / tl.where(denom > 0, denom, 1.)[:, None], qi[:, None] < QT)


def attention(cache, q, k, v, scale, causal):
    b, h, qt, dim = q.shape
    n = cache.K_max * cache.L_alloc * cache.B if cache.alpha_count or cache.token_count > cache.recent_size else 0
    a, r, t = cache.alpha_count, cache.recent_count, k.size(2)
    split = qt <= 4 and n+a+r+t > 512
    chunks = triton.cdiv(n+a+r+t, 512) if split else 1
    shape = (b, h, qt, dim)
    out = torch.empty((chunks, *shape) if split else shape, device=q.device, dtype=torch.float32 if split else q.dtype)
    lse = torch.empty((chunks, b, h, qt), device=q.device, dtype=torch.float32) if split else out
    # A=0 masks all exact-pool reads. Supply existing buffers as unused pointers.
    pool_pos = getattr(cache, "alpha_pos", cache.recent_pos)
    offsets = cache._semantic_page_offsets() if n else None
    if (split and qt == 1 and t in (1, 2) and h == 4 * cache.n_groups
            and os.environ.get("LOGKV_DECODE_GQA") == "1" and not torch.is_grad_enabled()):
        # One query sees the entire tail, including the pending pair. Treat its four
        # sibling heads as rows of one noncausal tile. H*QT and flat OUT/LSE order
        # stay unchanged, so the split reduction still uses the original layout.
        h, qt, causal = cache.n_groups, 4, False
        q = q.view(b, h, qt, dim)
    _attention[(triton.cdiv(qt, 16), b*h, chunks)](
        q, k, v, cache.level_k, cache.level_v, cache.level_k_scale, cache.level_v_scale,
        cache.level_w, offsets, getattr(cache, "alpha_k_raw", cache.level_k), getattr(cache, "alpha_v", cache.level_v),
        getattr(cache, "alpha_k_raw_scale", cache.level_k_scale), getattr(cache, "alpha_v_scale", cache.level_v_scale),
        pool_pos, getattr(cache, "alpha_valid", cache.pad_mask), getattr(cache, "pool_offsets", pool_pos),
        cache.cos_cache, cache.sin_cache,
        cache.recent_k, cache.recent_v, out, lse, n, a, r, t, qt, scale,
        *q.stride(), *k.stride(), *v.stride(), cache.n_groups, h, dim, cache.rope_n_elem,
        cache.alpha_k_raw.size(-2) if a else 0, bool(cache.group_budgets), bool(cache.copy_pool_tokens),
        cache.copy_pool_logit_bias, cache.B if offsets is not None else 0,
        cache.log_scale, cache.max_read_mass, cache.large_log_mass,
        cache.recent_capacity, *cache.cos_cache.stride(), *cache.sin_cache.stride(), bool(causal), split, 512, 16, 32,
        num_warps=4, enable_fp_fusion=False)
    if split:
        if (shape[1:] == (32, 1, 128) and cache.n_groups == 8 and t in (1, 2) and chunks <= 128
                and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled()
                and os.environ.get("LOGKV_FUSED_DECODE_REDUCE") == "1"):
            result = q.new_empty(shape)
            _decode_reduce[(b * 32, 4)](out, lse, result, chunks, triton.next_power_of_2(chunks),
                                        num_warps=4, enable_fp_fusion=False)
            cache.inference_kernels.add("LOGKV_FUSED_DECODE_REDUCE")
            return result
        return (out * lse.softmax(0)[..., None]).sum(0).to(q.dtype)
    return out
