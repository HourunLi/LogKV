"""One kernel writes pooled RoPE keys, mass bias, recent and current K/V.

No attention implementation lives here. The result goes to PyTorch Flash SDPA.
Compile with enable_fp_fusion=False to match the reference RoPE rounding order.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=[
    "P", "A", "R", "T", "OCAP", "START",
    "CKB", "CKG", "CKT", "CKD", "CVB", "CVG", "CVT", "CVD",
])
def _pack(
    LK, LV, W, IDX, POS, VALID, COS, SIN, RK, RV, CK, CV, OK, OV, AK, AV, AP, AM, LKS, LVS, AKS, AVS, OFF, INT8: tl.constexpr,
    N: tl.constexpr, P, A, R, T, START, ACAP: tl.constexpr, GROUP_POOL: tl.constexpr,
    DK: tl.constexpr, DV: tl.constexpr, DR: tl.constexpr, DA: tl.constexpr,
    GROUPS: tl.constexpr, RCAP: tl.constexpr, OCAP,
    CKB, CKG, CKT, CKD,
    CVB, CVG, CVT, CVD,
    COS0: tl.constexpr, COS1: tl.constexpr, SIN0: tl.constexpr, SIN1: tl.constexpr,
    ROPE_FP32: tl.constexpr, POST_MEAN: tl.constexpr, EXACT_POST_ROPE: tl.constexpr,
    COPY_LOGIT_BIAS: tl.constexpr, LOG_SCALE: tl.constexpr, MAX_MASS: tl.constexpr, LARGE_LOG_MASS: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr,
):
    # Promote before multiplication: large batch/sequence strides can exceed int32.
    lane = tl.program_id(0).to(tl.int64)
    s = START + tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD).to(tl.int64)
    live = s < P + A + R + T
    in_pool = live & (s < P)
    ix = tl.load(IDX + lane * P + s, in_pool, 0)
    pos = tl.load(POS + lane * P + s, in_pool, 0)
    valid = tl.load(VALID + lane * P + s, in_pool, 0)
    mass = tl.load(W + lane * N + ix, in_pool & valid, 1).to(tl.float32)
    if MAX_MASS:
        valid = valid & (mass <= MAX_MASS)
    in_prefix = in_pool
    kp = LK + (lane * N + ix[:, None]) * DK
    vp = LV + (lane * N + ix[:, None]) * DV
    if INT8:
        ks = LKS + (lane * N + ix[:, None]) * (DK // 32)
        vs = LVS + (lane * N + ix[:, None]) * (DV // 32)
    if ACAP > 0:
        in_exact = live & (s >= P) & (s < P + A)
        pool_lane = lane if GROUP_POOL else lane // GROUPS
        meta_row = pool_lane * ACAP + s - P
        kv_row = lane * ACAP + s - P
        readable = in_exact
        if INT8 and GROUP_POOL:
            offset = tl.load(OFF + lane % GROUPS)
            quota = tl.load(OFF + lane % GROUPS + 1) - offset
            readable = in_exact & (s - P < quota)
            kv_row = (lane // GROUPS) * ACAP + offset + s - P
            meta_row = kv_row
        if INT8:
            ks = tl.where(in_exact[:, None], AKS + kv_row[:, None] * (DK // 32), ks)
            vs = tl.where(in_exact[:, None], AVS + kv_row[:, None] * (DV // 32), vs)
        pos = tl.where(in_exact, tl.load(AP + meta_row, readable, 0), pos)
        valid = tl.where(in_exact, tl.load(AM + meta_row, readable, 0), valid)
        in_prefix = in_pool | in_exact
        kp = tl.where(in_exact[:, None], AK + kv_row[:, None] * DK, kp)
        vp = tl.where(in_exact[:, None], AV + kv_row[:, None] * DV, vp)
    kmask = (in_prefix & valid)[:, None] & (d < DK)[None, :]
    raw = tl.load(kp + d[None, :], kmask, 0).to(tl.float32)
    if INT8:
        raw = (raw * tl.load(ks + d[None, :] // 32, kmask, 0).to(tl.float32)).to(CK.dtype.element_ty).to(tl.float32)
    if DR > 0 and not (POST_MEAN and EXACT_POST_ROPE):
        rotate = (in_prefix & valid)[:, None] & (d < DR)[None, :]
        if POST_MEAN:
            # Ladder keys are already rotated; only exact rows need another load.
            rotate &= (~in_pool)[:, None]
        other = tl.where(d < DR // 2, d + DR // 2, d - DR // 2)
        rotated = tl.load(
            kp + other[None, :],
            rotate, 0,
        ).to(tl.float32)
        if INT8:
            rot_scale = tl.load(ks + other[None, :] // 32, rotate, 0)
            rotated = (rotated * rot_scale.to(tl.float32)).to(CK.dtype.element_ty).to(tl.float32)
        rotated = tl.where((d < DR // 2)[None, :], -rotated, rotated)
        cos = tl.load(COS + pos[:, None] * COS0 + d[None, :] * COS1,
                      rotate, 0).to(tl.float32)
        sin = tl.load(SIN + pos[:, None] * SIN0 + d[None, :] * SIN1,
                      rotate, 0).to(tl.float32)
        a, b = raw * cos, rotated * sin
        if not ROPE_FP32:
            a = a.to(CK.dtype.element_ty).to(tl.float32)
            b = b.to(CK.dtype.element_ty).to(tl.float32)
        raw = tl.where(rotate, a + b, raw)
    kval = raw
    vval = tl.load(vp + d[None, :],
                   (in_prefix & valid)[:, None] & (d < DV)[None, :], 0).to(tl.float32)
    if INT8:
        vval *= tl.load(vs + d[None, :] // 32, (in_prefix & valid)[:, None] & (d < DV)[None, :], 0).to(tl.float32)
    if LOG_SCALE == 0.0 or MAX_MASS == 1:
        bias = tl.where(valid, 0.0, -10000.0)
    else:
        if LARGE_LOG_MASS != 0.0:
            mass = tl.where(mass >= 4, LARGE_LOG_MASS, mass)
        bias = tl.where(valid, LOG_SCALE * tl.log(tl.maximum(mass, 1.0)), -10000.0)
    if ACAP > 0 and EXACT_POST_ROPE and COPY_LOGIT_BIAS != 0.0:
        bias = tl.where(in_exact & valid, COPY_LOGIT_BIAS, bias)
    kval = tl.where(in_prefix[:, None] & (d == DK)[None, :], bias[:, None], kval)

    in_recent = live & (s >= P + A) & (s < P + A + R)
    kr = tl.load(RK + (lane * RCAP + (s - P - A)[:, None]) * DK + d[None, :],
                 in_recent[:, None] & (d < DK)[None, :], 0)
    vr = tl.load(RV + (lane * RCAP + (s - P - A)[:, None]) * DV + d[None, :],
                 in_recent[:, None] & (d < DV)[None, :], 0)
    kval = tl.where(in_recent[:, None], kr.to(tl.float32), kval)
    vval = tl.where(in_recent[:, None], vr.to(tl.float32), vval)

    in_current = live & (s >= P + A + R)
    cb, cg = lane // GROUPS, lane % GROUPS
    kc = tl.load(CK + cb * CKB + cg * CKG + (s - P - A - R)[:, None] * CKT + d[None, :] * CKD,
                 in_current[:, None] & (d < DK)[None, :], 0)
    vc = tl.load(CV + cb * CVB + cg * CVG + (s - P - A - R)[:, None] * CVT + d[None, :] * CVD,
                 in_current[:, None] & (d < DV)[None, :], 0)
    kval = tl.where(in_current[:, None], kc.to(tl.float32), kval)
    vval = tl.where(in_current[:, None], vc.to(tl.float32), vval)
    out = (lane * OCAP + s[:, None]) * DA + d[None, :]
    mask = live[:, None] & (d < DA)[None, :]
    tl.store(OK + out, kval, mask)
    tl.store(OV + out, vval, mask)


def pack(cache, plan, k, v, dim, buffers=None, skip_pooled=False, recent_start=0):
    indices, positions, _, valid = plan
    pooled, recent, current = indices.size(-1), cache.recent_count, k.size(2)
    exact = cache.alpha_count
    length = pooled + exact + recent + current
    if buffers is None:
        ka = k.new_empty((*k.shape[:2], length, dim))
        va = v.new_empty((*v.shape[:2], length, dim))
    else:
        ka, va = buffers
    capacity = ka.size(2)
    start = pooled + exact + recent_start if skip_pooled else 0
    work = length - start
    if work:
        _pack[(k.size(0) * k.size(1), triton.cdiv(work, 16))](
            cache.level_k, cache.level_v, cache.level_w, indices, positions, valid,
            cache.cos_cache, cache.sin_cache, cache.recent_k, cache.recent_v, k, v, ka, va,
            getattr(cache, "alpha_k_raw", cache.level_k), getattr(cache, "alpha_v", cache.level_v),
            getattr(cache, "alpha_pos", indices), getattr(cache, "alpha_valid", valid),
            getattr(cache, "level_k_scale", indices), getattr(cache, "level_v_scale", indices),
            getattr(cache, "alpha_k_raw_scale", indices), getattr(cache, "alpha_v_scale", indices),
            getattr(cache, "pool_offsets", indices), INT8=cache.real_int8,
            N=cache.K_max * cache.L_alloc * cache.B_prime, P=pooled, A=exact, ACAP=cache.alpha_k_raw.size(-2) if exact else 0, GROUP_POOL=bool(cache.group_budgets), R=recent, T=current, START=start,
            DK=k.size(-1), DV=v.size(-1), DR=cache.rope_n_elem, DA=dim,
            GROUPS=k.size(1), RCAP=cache.recent_capacity, OCAP=capacity,
            CKB=k.stride(0), CKG=k.stride(1), CKT=k.stride(2), CKD=k.stride(3),
            CVB=v.stride(0), CVG=v.stride(1), CVT=v.stride(2), CVD=v.stride(3),
            COS0=cache.cos_cache.stride(0), COS1=cache.cos_cache.stride(1),
            SIN0=cache.sin_cache.stride(0), SIN1=cache.sin_cache.stride(1),
            ROPE_FP32=cache.cos_cache.dtype == torch.float32 or k.dtype == torch.float32,
            POST_MEAN=cache.semantic_anchor_mode == "post_rope_mean",
            EXACT_POST_ROPE=bool(cache.copy_pool_tokens),
            COPY_LOGIT_BIAS=cache.copy_pool_logit_bias,
            LOG_SCALE=cache.log_scale, MAX_MASS=cache.max_read_mass, LARGE_LOG_MASS=cache.large_log_mass,
            BT=16, BD=triton.next_power_of_2(dim),
            num_warps=4, enable_fp_fusion=False,
        )
    return ka[:, :, :length], va[:, :, :length]
