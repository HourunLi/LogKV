"""R2_ladder: design + interfaces for realized hierarchical-ladder distortion.

STATUS: PROD-assignment audit implemented for the Ulysses smoke run.
S1/S3 ladder experiments remain gated on exact real-model reproduction.
The driver measures SSE from the retained members and actual stored vectors.

------------------------------------------------------------------------------
Why R2_ladder (vs the Stage 2A cluster-SSE R2_cluster)
------------------------------------------------------------------------------
Stage 2A measures E_post at the CLUSTER level: one centroid per cluster. But
post-RoPE routing is chosen to optimize exactly that geometry, so R2_cluster
flatters it. The realized cache keeps MANY summaries per cluster and merges them
hierarchically; the decomposition is

    E_cluster = E_ladder + sum_c sum_s w_s ||mu_s - mu_c||^2 ,

so the decisive question -- does a routing that improves cluster compactness
also improve the *realized* hierarchical compression -- is answered only by
E_ladder on the real merge trajectory. R2_ladder = E_ladder(C_post)/E_ladder(C_pre).

------------------------------------------------------------------------------
The production ladder (what a shadow must preserve), grounded in the code
------------------------------------------------------------------------------
The Ulysses K24 line is: attach routing, ``beta_adaptive_merge`` on,
``shared_tier`` with ``private_cap=64``, ``semantic_anchor_mode="post_rope_mean"``
(ladder stores/merges POST-RoPE keys), direct int8 budget, and a copy pool that
retains exact copies by first-merge distortion. Two merge levels:

  * PRIVATE (Beta) -- within one cluster, arriving tokens fill a bounded
    log-structured ladder (adaptive 4->2 cuts). Entry points:
    ``LogStructuredKVCache._semantic_new_cluster`` (:2637),
    ``_semantic_join`` (:2706), ``_semantic_commit_joins`` (:4744) and the
    adaptive-Beta cut logic around :2149-2299.
  * SHARED TIER -- when the shared top level saturates, the lightest adjacent
    same-owner summaries merge by minimum combined mass. Ward measures the resulting SSE change.
    ``_semantic_ward_merge`` (:3032) / ``_semantic_ward_merge_batch`` (:2954),
    and the batched Lance-Williams reducer ``_UnifiedReduceTorch._merge`` (:588)
    / ``_sweeps`` (:561). Its ``shift = alpha*beta*dab`` is NOT the Ward residual:
    it is the residual divided by the merged mass W (true increment = ``W*shift``;
    see the caveat below).

Width / level count are derived at build time via
``log_kv_int8.shared_tier_levels`` and ``copy_pool_ladder_width`` (:1046-1065);
int8 storage via ``log_kv_int8.encode`` / ``decode`` / ``store_rows`` /
``read_ladder``.

------------------------------------------------------------------------------
Reuse seam: the merge DECISIONS and input tensors, but compute raw Ward SSE
------------------------------------------------------------------------------
The copy pool identifies where merges happen and exposes their input tensors:

  * ``log_kv_copy_pool.collect_beta(...)``      -- fires at PRIVATE (Beta) merges.
  * ``log_kv_copy_pool.collect_tier_pair(...)`` -- fires at SHARED-TIER merges.

so the private-vs-shared split maps onto these two collectors. BUT do NOT sum
``log_kv_copy_pool.tier_distortion(pair)``: it is a *normalized per-child
selection score*, not the Ward SSE increment, and summing it does not recover
realized distortion. Concretely, with masses (2, 3), scaling the two scalar
inputs (0, 1) -> (0, 10) leaves the tier_distortion sum ~0.8667 unchanged while
the true Ward increment grows 1.2 -> 120. Instead, reuse the merge decisions and
input means, and compute the RAW weighted increment explicitly (``ward_increment``
below):

    dE = w_i * w_j / (w_i + w_j) * || x_i - x_j ||^2 ,

keeping K and V separate, including merges between NON-singleton summaries
(w_i, w_j > 1), and tagging each dE as private (Beta) or shared-tier.

Caveat -- the FUSED Triton shared-tier path bypasses the Python
``collect_tier_pair`` collector, and reading the increment off the reducer is
error-prone on two counts:
  (a) ``_UnifiedReduceTorch._merge``'s ``shift = alpha*beta*dab`` (``alpha=w_i/W``,
      ``beta=w_j/W``, ``W=w_i+w_j``, ``dab = ||mu_i - mu_j||^2``) equals
      ``(w_i*w_j / W^2) ||mu_i - mu_j||^2`` -- the raw Ward increment DIVIDED by W.
      Accumulating ``shift`` therefore underweights exactly the large-summary
      (high-mass) merges; the true increment is ``dE = W * shift``.
  (b) the fused shared-tier distortion trace is conditioned on
      ``(wa == 1.0) | (wz == 1.0)``, i.e. it records only merges with a singleton
      operand and SILENTLY DROPS every non-singleton merge -- the same high-mass
      merges (a) mishandles.
So for the INITIAL implementation, drive the Torch REFERENCE (non-fused) ladder
and apply ``ward_increment`` to the ACTUAL merge inputs (``x_i, x_j, w_i, w_j``);
do not sum ``shift`` and do not rely on the fused trace. Optimize to the fused
path later, and only after verifying shared-tier dE agrees -- with ``dE = W*shift``
and non-singleton merges restored -- whether or not fusion is active.

------------------------------------------------------------------------------
Shadow-cache plan (to implement AFTER equivalence passes)
------------------------------------------------------------------------------
Per arm (PROD / S1 / S3), per observed (layer, b, g):
  1. Build a real ``LogStructuredKVCache`` (or reuse its ladder methods) with the
     SAME config via ``ShadowLadderConfig.from_cache`` below -- same K_max,
     shared_tier, private_cap, copy-pool budget/policy, anchor mode, int8 bits,
     adaptive Beta, radius/eta/g0. This preserves width, level count, private
     mass and copy-pool budget.
  2. Drive it with the ARM's assignment, NOT by re-running routing. The seam is
     thin: production's own commit entry ``_semantic_attach_commit(assign, order,
     counts, k_raw, v, positions, positions_host, record, group=None)`` already
     TAKES ``assign`` as an argument, so the shadow is driven by injecting an
     arm's assignment there and letting production build the ladder. Convert the
     arm's per-token assignment (offset order, from ``_decide_assign``) to the
     commit's POSITION-order layout:
         order  = argsort(positions)              # [T]
         counts = [T]
         assign_pos[b, g, rank] = assign_offset[order[rank]]   # int8 [B,G,T]
     The private/shared tiers and all merges are then entirely production code.
     For PROD's actual committed assignment this reproduces production EXACTLY by
     construction (same commit, same ladder) -- which is what validation A below
     confirms, so A tests the injection harness (layout conversion + shadow-cache
     construction), not the ladder. For S1/S3 the injected assignment is the
     kernel's counterfactual, so centroids/storage evolve under that routing.
  3. Accumulate realized distortion as the RAW Ward increment ``ward_increment``
     evaluated on the actual merge inputs, tagged private (at ``collect_beta``)
     vs shared-tier (at ``collect_tier_pair``), K and V separately, INCLUDING
     non-singleton merges; plus the per-summary SSE from the ladder accumulators.
     Use the Torch reference (non-fused) ladder so every merge -- singleton and
     non-singleton -- is visible to the Python collectors; the fused Triton path
     is deferred (its trace drops non-singleton merges and its ``shift`` is dE/W;
     see the caveat above).
  4. Quant decomposition (review pt 6), per summary s with ideal mean mu_s,
     stored mu_hat_s (int8), mass w_s:
        sum_i ||x_i - mu_hat_s||^2 = sum_i ||x_i - mu_s||^2  +  w_s ||mu_s - mu_hat_s||^2
     i.e. merge-induced + storage(quant)-induced. First approximation (review pt
     6, sanctioned): incremental Ward residuals ``ward_increment`` at the actual
     merge inputs, with the INT8 storage limitation documented. (Do NOT sum
     ``tier_distortion`` or raw ``shift``; if ever read from the reducer, use
     ``dE = W*shift`` and restore non-singleton merges.) Exact later: keep
     original-member sufficient statistics (sum/sumsq/cnt) beside a small subset
     of shadow summaries -- no full token history.

Keep K and V separate throughout (V is routed the same but stored/merged in its
own ladder). Report one ``LadderDistortionReport`` per (arm, layer, b, g);
pool matched PROD/S1/S3 triples (as Stage 2A pools matched S1/S3 pairs) and form
R2_ladder from summed E_ladder.

Development order (review pt 8): this lands as step 3, after single-step +
stateful equivalence (step 2) are green on a small smoke test.

Validation sequence for the PROD driver (review pt 5), to separate
ladder-reproduction errors from counterfactual-routing errors:
  A. Drive a PROD shadow ladder with production's ACTUAL committed assignments
     (not the kernel's) and verify it reproduces production: summary counts,
     summary masses, private vs shared occupancy, membership and dequantized
     K/V vectors. Capture both ladders as a ``LadderStateSummary``
     (below) and diff them with ``compare_ladder_states``; a match establishes
     the injection harness. Start on a SMALL subset of layers/KV groups, and
     include the small-capacity synthetic fixture (``synthetic_fixture_spec``)
     that forces repeated private and shared-tier merges -- an 8K smoke test may
     never fill the upper levels, so without it reproduction would be unexercised
     there. Only once the shadow ladder matches production under identical
     routing do we trust its distortion numbers.
  B. Then enable independent S1/S3 routing (the kernel's assignments) through the
     same validated ladder, and compare E_ladder across PROD/S1/S3.
Stage 2B (frequency-wise retention, query-weighted error) and dynamic clustering
stay deferred until A and B hold.

The LadderStateSummary / compare_ladder_states contract and the synthetic
fixture spec are implemented below (pure, tested); the torch driver that
populates a summary from a live cache lands with step A once equivalence passes.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass

# ---------------------------------------------------------------------------
# Typed interfaces (pure Python; the tested core, no torch import)
# ---------------------------------------------------------------------------


@dataclass
class ShadowLadderConfig:
    """Production ladder config a shadow cache must reproduce. ``from_cache``
    reads it off a live ``LogStructuredKVCache`` so a shadow is built identically
    (preserving width / level count / private mass / copy-pool budget)."""

    k_max: int
    shared_tier: bool
    private_cap: int
    anchor_mode: str
    beta_adaptive_merge: bool
    copy_pool_tokens: int
    copy_pool_policy: str
    copy_pool_seed: int
    cluster_lambda_rel: float
    seg_eta: float
    seg_g0: float
    budget_mode: str | None = None
    storage_bits: int | None = None
    real_int8: bool | None = None

    @classmethod
    def from_cache(cls, cache) -> "ShadowLadderConfig":
        g = lambda name, default=None: getattr(cache, name, default)
        return cls(
            k_max=int(cache.K_max),
            shared_tier=bool(g("shared_tier", False)),
            private_cap=int(g("private_cap", 0)),
            anchor_mode=str(g("semantic_anchor_mode", "")),
            beta_adaptive_merge=bool(g("beta_adaptive_merge", False)),
            copy_pool_tokens=int(g("copy_pool_tokens", 0)),
            copy_pool_policy=str(g("copy_pool_policy", "per_token")),
            copy_pool_seed=int(g("copy_pool_seed", 0)),
            cluster_lambda_rel=float(g("cluster_lambda_rel", 1.0)),
            seg_eta=float(g("seg_eta", 0.0)),
            seg_g0=float(g("seg_g0", 1.0)),
            budget_mode=g("budget_mode"),
            storage_bits=g("storage_bits"),
            real_int8=g("real_int8"),
        )


def ward_increment(w_i, w_j, x_i, x_j):
    """Exact Ward SSE increment for merging summaries i and j:

        dE = (w_i * w_j) / (w_i + w_j) * || x_i - x_j ||^2 .

    ``x_i``/``x_j`` are summary means (array-like, reduced over the last axis);
    ``w_i``/``w_j`` their masses. Scalars or a batch (leading dims preserved).
    This is the RAW weighted increment -- NOT copy_pool.tier_distortion, which
    returns a normalized per-child selection score and must not be summed as SSE.
    It also differs from the reducer's ``shift = (w_i*w_j / W^2) ||x_i - x_j||^2``
    (``W = w_i + w_j``) by the merged mass: ``dE = W * shift``, so summing ``shift``
    underweights high-mass merges.
    Works with numpy or torch arrays (only ``- ** .sum(-1)`` are used)."""
    diff2 = ((x_i - x_j) ** 2).sum(-1)
    return (w_i * w_j) / (w_i + w_j) * diff2


@dataclass
class LadderDistortionReport:
    """Realized distortion for one (arm, rank, layer, b, g, seq). All energies
    are sums over the sequence so pooling is additive; K and V are kept
    separate. rank/seq/n_tokens/final_flush carry sample identity so pooling
    matches complete S1/S3/PROD samples (never overwrites across sequences)."""

    arm: str
    layer: int
    b: int
    g: int
    rank: str = "0"
    seq: int = 0
    final_flush: int = 0
    # global cluster-level SSE (the Stage 2A quantity, for the decomposition)
    cluster_sse_k: float = 0.0
    cluster_sse_v: float = 0.0
    # realized ladder-level reconstruction distortion (the decisive quantity)
    ladder_sse_k: float = 0.0
    ladder_sse_v: float = 0.0
    # split by merge level
    private_merge_distortion: float = 0.0     # Beta (collect_beta / tier_distortion)
    shared_merge_distortion: float = 0.0      # shared tier (collect_tier_pair)
    # int8 quant decomposition (review pt 6): ladder_sse = merge_induced + storage_induced
    quant_merge_induced_k: float = 0.0
    quant_storage_induced_k: float = 0.0
    # merge geometry
    merge_pos_gap_mean: float = 0.0
    merge_pos_gap_max: float = 0.0
    summary_span_mean: float = 0.0
    summary_span_max: float = 0.0
    # occupancy / mass
    eff_cluster_count: float = 0.0
    n_summaries: int = 0
    summary_mass_entropy: float = 0.0         # exp(H) over summary masses
    n_tokens: float = 0.0
    active: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def r2_ladder(num: LadderDistortionReport, den: LadderDistortionReport, field_name: str = "ladder_sse_k") -> float:
    """R2_ladder = E_ladder(numerator arm) / E_ladder(denominator arm) for one field.
    Typically num=S3 (post-RoPE), den=S1 (pre-RoPE); field 'ladder_sse_k' is the
    decisive one, 'cluster_sse_k' recovers the Stage 2A R2_cluster for comparison."""
    d = getattr(den, field_name)
    return getattr(num, field_name) / d if d > 0 else float("nan")


def pool_r2_ladder(reports: list[LadderDistortionReport], field_name: str = "ladder_sse_k") -> dict:
    """Pool COMPLETE matched samples and form R2_ladder from summed energies,
    mirroring Stage 2A. A sample is keyed by (rank, layer, b, g, seq); it is
    matched only if S1 and S3 are both present with equal token counts and the
    same final flush, so one sequence never overwrites another. Energies are then
    summed across matched samples per (layer, group). Returns per-(layer,group)
    ratios, the matched/excluded counts, and the per-sample ratio distribution."""
    from collections import defaultdict

    by = defaultdict(dict)   # (rank,layer,b,g,seq) -> arm -> report
    for r in reports:
        by[(r.rank, r.layer, r.b, r.g, r.seq)][r.arm] = r

    def matched(arms):
        if not {"S1", "S3"} <= arms.keys():
            return False
        s1, s3 = arms["S1"], arms["S3"]
        return s1.final_flush == s3.final_flush and abs(s1.n_tokens - s3.n_tokens) < 0.5

    pools = defaultdict(lambda: defaultdict(float))   # (layer,g) -> arm -> summed field
    per_sample = []
    excluded = n_matched = 0
    for (rank, layer, b, g, seq), arms in by.items():
        if matched(arms):
            n_matched += 1
            for arm in ("S1", "S3", "PROD"):
                if arm in arms:
                    pools[(layer, g)][arm] += getattr(arms[arm], field_name)
            den = getattr(arms["S1"], field_name)
            if den > 0:
                per_sample.append(getattr(arms["S3"], field_name) / den)
        else:
            excluded += 1

    out = {"matched": n_matched, "excluded": excluded, "per_sample_ratios": sorted(per_sample),
           "by_layer_group": {}}
    for (layer, g), arm_sum in sorted(pools.items()):
        if arm_sum.get("S1", 0.0) > 0:
            out["by_layer_group"][f"{layer},{g}"] = {
                "R2_ladder": arm_sum.get("S3", 0.0) / arm_sum["S1"],
                "E_S1": arm_sum.get("S1", 0.0), "E_S3": arm_sum.get("S3", 0.0),
                "E_PROD": arm_sum.get("PROD", 0.0),
            }
    return out


# ---------------------------------------------------------------------------
# Step A (ladder-reproduction) contract: pure, tested now; the torch driver that
# populates a LadderStateSummary from a live cache lands once equivalence passes.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SummaryRecord:
    """One stored ladder summary, captured from a live cache. ``members`` is the
    sorted tuple of original token positions folded into this summary (its
    ownership, recovered from the position range and VERIFIED against the stored
    mass and mass-weighted position sum, so a wrong recovery fails loudly rather
    than silently). ``vec_k``/``vec_v`` are the DEQUANTIZED (int8-decoded) summary
    vectors -- the decisive content a mass/Ward-only check cannot distinguish."""

    cluster: int
    level: int
    members: tuple
    w: float
    p_lo: int
    p_hi: int
    sum_wp: int
    vec_k: tuple = ()
    vec_v: tuple = ()


@dataclass
class LadderStateSummary:
    """One ladder's observable state, captured for reproduction checks (step A).

    Populated from a live cache by the torch capture (``capture_ladder_state``);
    the fields and their comparison are pure and tested here. The occupancy is
    split into the THREE physically distinct stores (they are decoupled in the
    cache and must be enumerated separately, see ``capture_ladder_state``):

      * ``private_ladder_occupancy`` -- slots on levels ``0..L-2`` of alive
        clusters, enumerated by ``level_count`` (each owned by its own cluster).
      * ``shared_tier_occupancy`` -- slots on the top level ``L-1``, enumerated
        INDEPENDENTLY through ``tier_cluster`` (physical row/width recovered by
        ``divmod(slot, B)``, logical owner from the tier tag); a single physical
        row can hold summaries owned by DIFFERENT logical clusters.
      * ``copy_pool_occupancy`` -- live exact-token copies (``alpha_valid``).
        These are DUPLICATES of positions already counted in the ladder and are
        excluded from the mass-conservation equation.

    ``masses`` are integer token counts per summary (compared as a permutation
    robust multiset) and span the private ladder + shared tier only (not the copy
    pool). ``merge_ops`` is the sequence of realized merge decisions, each a
    ``(tier, w_i, w_j)`` with ``tier in {"private","shared"}`` and integer masses;
    the comparison canonicalizes orientation (w_i<=w_j) and compares as a multiset
    so batched-merge ordering does not matter. ``ward_k``/``ward_v`` are the summed
    RAW Ward increments. ``summaries`` carries the per-summary dequantized vectors,
    ownership (membership), cluster/level and position metadata: matching occupancy,
    masses, merge-mass pairs and aggregate Ward is NOT sufficient to establish
    identical ladder CONTENTS (e.g. the four corners of a unit square paired
    horizontally vs vertically share all of those yet have different summary
    vectors), so the reproduction check compares these records too."""

    alive_count: int
    private_ladder_occupancy: int
    shared_tier_occupancy: int
    copy_pool_occupancy: int
    masses: tuple = ()
    merge_ops: tuple = ()
    ward_k: float = 0.0
    ward_v: float = 0.0
    summaries: tuple = ()      # tuple[SummaryRecord]

    def to_dict(self) -> dict:
        return asdict(self)


def _canon_merge(op):
    tier, wi, wj = op
    wi, wj = int(round(wi)), int(round(wj))
    return (str(tier), min(wi, wj), max(wi, wj))


def _vecs_close(a, b, rtol, atol):
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= atol + rtol * max(abs(x), abs(y)) for x, y in zip(a, b))


def compare_ladder_states(prod: LadderStateSummary, shadow: LadderStateSummary, *,
                          mass_rtol: float = 1e-4, mass_atol: float = 1e-6,
                          ward_rtol: float = 1e-4, ward_atol: float = 1e-9,
                          vec_rtol: float = 1e-4, vec_atol: float = 1e-4) -> dict:
    """Diff a shadow ladder against production (step A). Occupancy and alive
    counts must match exactly; summary masses as a sorted multiset within
    tolerance; merge decisions as a canonicalized multiset; the raw K/V Ward
    increments within tolerance; AND, when ``summaries`` are present, the per
    summary ownership (membership), position metadata and dequantized K/V vectors
    must agree -- the vector check is what distinguishes two partitions that share
    masses, merge-mass pairs and total Ward but store different content. A shadow
    driven by production's ACTUAL committed assignment should reproduce production
    exactly (same commit code), so this establishes the injection harness before
    any counterfactual-routing numbers are trusted. Returns {"match", "diffs"}."""
    from collections import Counter

    def close(a, b, rtol, atol):
        return abs(a - b) <= atol + rtol * max(abs(a), abs(b))

    diffs: dict = {}
    for fld in ("alive_count", "private_ladder_occupancy", "shared_tier_occupancy",
                "copy_pool_occupancy"):
        pv, sv = getattr(prod, fld), getattr(shadow, fld)
        if pv != sv:
            diffs[fld] = (pv, sv)
    pm, sm = sorted(prod.masses, reverse=True), sorted(shadow.masses, reverse=True)
    if len(pm) != len(sm) or any(not close(a, b, mass_rtol, mass_atol) for a, b in zip(pm, sm)):
        diffs["masses"] = (tuple(pm), tuple(sm))
    pc = Counter(_canon_merge(m) for m in prod.merge_ops)
    sc = Counter(_canon_merge(m) for m in shadow.merge_ops)
    if pc != sc:
        diffs["merge_ops"] = {"only_prod": dict(pc - sc), "only_shadow": dict(sc - pc)}
    for fld in ("ward_k", "ward_v"):
        a, b = getattr(prod, fld), getattr(shadow, fld)
        if not close(a, b, ward_rtol, ward_atol):
            diffs[fld] = (a, b)
    # per-summary ownership + position metadata + dequantized vectors, matched by
    # membership (the strongest ownership key). Different partitions -> different
    # membership sets -> flagged; same partition but different stored content ->
    # the vector/position comparison flags it.
    if prod.summaries or shadow.summaries:
        pa = {s.members: s for s in prod.summaries}
        sa = {s.members: s for s in shadow.summaries}
        only_p = sorted(set(pa) - set(sa))
        only_s = sorted(set(sa) - set(pa))
        if only_p or only_s:
            diffs["summary_membership"] = {"only_prod": only_p[:8], "only_shadow": only_s[:8]}
        vec_bad, pos_bad = [], []
        for key in set(pa) & set(sa):
            a, b = pa[key], sa[key]
            # cluster + level are part of a summary's identity: the same members
            # reassigned to a different owner/level is a real divergence, so they
            # are compared alongside the mass/position metadata (a shadow that
            # moved a summary between clusters or levels would otherwise pass).
            if ((a.cluster, a.level, a.w, a.p_lo, a.p_hi, a.sum_wp)
                    != (b.cluster, b.level, b.w, b.p_lo, b.p_hi, b.sum_wp)):
                pos_bad.append(key)
            elif not (_vecs_close(a.vec_k, b.vec_k, vec_rtol, vec_atol)
                      and _vecs_close(a.vec_v, b.vec_v, vec_rtol, vec_atol)):
                vec_bad.append(key)
        if pos_bad:
            diffs["summary_positions"] = pos_bad[:8]
        if vec_bad:
            diffs["summary_vectors"] = vec_bad[:8]
    return {"match": not diffs, "diffs": diffs}


# --- independent reconstruction-error oracle (review pt / issue 3) -----------
# Pure numpy; used by the synthetic tests to check the Ward accounting against a
# direct SSE and to split merge-induced from int8 storage-induced distortion.

def cluster_inertia(points, weights):
    """Weighted within-cluster SSE to the weighted mean:
    ``sum_i w_i ||x_i - mu||^2`` with ``mu = sum_i w_i x_i / sum_i w_i``. This is
    the exact reconstruction distortion of representing every member by the
    cluster's own (unquantized) mean. points: [n, d]; weights: [n]."""
    import numpy as np
    pts = np.asarray(points, dtype=float)
    w = np.asarray(weights, dtype=float)
    mu = (w[:, None] * pts).sum(0) / w.sum()
    return float((w * ((pts - mu) ** 2).sum(1)).sum())


def reconstruction_sse(points, weights, mu):
    """``sum_i w_i ||x_i - mu||^2`` to a GIVEN representative ``mu`` (e.g. the
    dequantized stored summary). Equals cluster_inertia + ``W ||mu - mu*||^2``
    (W = total mass, mu* the exact mean): the surplus over the inertia is exactly
    the storage(quant)-induced distortion."""
    import numpy as np
    pts = np.asarray(points, dtype=float)
    w = np.asarray(weights, dtype=float)
    mu = np.asarray(mu, dtype=float)
    return float((w * ((pts - mu) ** 2).sum(1)).sum())


def agglomerate_ward(points, weights, pairs):
    """Sum of ``ward_increment`` along a binary agglomeration. Nodes 0..n-1 are
    the singleton members; each ``(a, b)`` in ``pairs`` merges two current node
    ids into their weighted mean and mints the next id (n, n+1, ...). The returned
    total equals ``cluster_inertia`` for ANY ``pairs`` that build the whole cluster
    (Huygens / Lance-Williams: the Ward accounting is order-independent), which is
    the mathematical guarantee the realized ladder accounting must satisfy before
    int8 storage is introduced."""
    import numpy as np
    mus = {i: np.asarray(points[i], dtype=float) for i in range(len(points))}
    ws = {i: float(weights[i]) for i in range(len(points))}
    nxt, total = len(points), 0.0
    for a, b in pairs:
        wa, wb, ma, mb = ws[a], ws[b], mus[a], mus[b]
        total += wa * wb / (wa + wb) * float(((ma - mb) ** 2).sum())
        mus[nxt] = (wa * ma + wb * mb) / (wa + wb)
        ws[nxt] = wa + wb
        del mus[a], mus[b], ws[a], ws[b]
        nxt += 1
    return total


# --- reusable injection harness (torch, lazy imports) ------------------------
# The thin seam that drives an explicitly-supplied assignment through the real
# flush lifecycle, and reads the realized ladder back. Shared by the CPU fixture
# now and the real-model step-A driver later.

def inject_assignment(cache, assign_tok, k_raw, v, positions):
    """Drive ONE flush with an explicitly-supplied assignment, preserving the
    whole flush lifecycle (copy-pool candidate collection AND commit).

    ``assign_tok`` is an int array [G, T] giving each token's cluster id, in the
    same token order as ``k_raw``/``v``/``positions``. ``k_raw``/``v`` are
    [1, G, T, dim] tensors; ``positions`` is a [T] tensor. Routing is bypassed:
    production's own ``_semantic_attach_commit`` builds the private/shared ladder
    from this assignment, wrapped by ``_flush_with_copy_candidates`` so the
    copy-pool collectors fire exactly as in a real flush."""
    import numpy as np
    import torch
    from unittest.mock import patch

    G, T = assign_tok.shape
    pos = positions if torch.is_tensor(positions) else torch.as_tensor(positions)
    positions_2d = pos.reshape(1, T)
    positions_host = [[int(x) for x in pos.tolist()]]
    order = np.argsort(positions_host[0], kind="stable").astype(np.int64)
    counts = np.array([T], dtype=np.int64)
    # commit expects assign in POSITION-rank order: assign[0,g,rank] = cluster of
    # the token at order[rank].
    assign = np.zeros((1, G, T), dtype=np.int8)
    for g in range(G):
        assign[0, g, :] = np.asarray(assign_tok[g], dtype=np.int8)[order]

    def inject(*a, **k):
        cache._semantic_attach_commit(assign, order[None, :], counts, k_raw, v,
                                      positions_2d, positions_host, record=False, group=None)

    with patch.object(cache, "_route_and_flush_batch", inject):
        cache._flush_with_copy_candidates()


def count_merges():
    """Context manager counting realized private (Beta) and shared-tier merges
    fired in the block, by wrapping the copy-pool collectors. Yields a dict:

      * ``private_invocations`` -- number of ``collect_beta`` CALLS. Each call
        processes a whole block of parent groups, so this is NOT the merge count.
      * ``private_parents`` -- realized private parent groups with >=2 positive
        mass children (an actual merge; a parent with one child is a pass-through,
        a parent with none is padding). Recovered from the production parent-row
        layout (``beta_parent_rows``) so it matches what the cache actually built.
      * ``shared`` -- shared-tier merge pairs (one per ``collect_tier_pair`` call).
      * ``shared_nonsingleton`` -- shared merges where BOTH operands are non
        singleton (``(pair[2] > 1).all()``), the upper-level merge the fused
        Triton trace drops; a one-sided ``mass != 1`` test overcounts these.
    """
    import contextlib
    from unittest.mock import patch

    import torch

    import litgpt.log_kv_copy_pool as cp

    @contextlib.contextmanager
    def ctx():
        counts = {"private_invocations": 0, "private_parents": 0,
                  "shared": 0, "shared_nonsingleton": 0}
        ob, ot = cp.collect_beta, cp.collect_tier_pair

        def cb(cache, block, parents, layout, cuts, lanes, lengths):
            counts["private_invocations"] += 1
            # count parents with >=2 positive-mass children from the same parent
            # -row layout the cache uses, so a pass-through (1 child) and padding
            # (0 children) are excluded.
            _, weights, _, parent = cp.beta_parent_rows(block, layout, cuts)
            n_parents = int(parents[2].shape[0])
            child_count = torch.zeros(n_parents).scatter_add_(
                0, parent.reshape(-1).long(), (weights.reshape(-1) > 0).float())
            counts["private_parents"] += int((child_count >= 2).sum())
            return ob(cache, block, parents, layout, cuts, lanes, lengths)

        def ctier(cache, batch, group, pair):
            counts["shared"] += 1
            if bool((pair[2] > 1).all()):
                counts["shared_nonsingleton"] += 1
            return ot(cache, batch, group, pair)

        with patch.object(cp, "collect_beta", cb), patch.object(cp, "collect_tier_pair", ctier):
            yield counts

    return ctx()


def capture_ladder_state(cache, retained, assign=None, b: int = 0, g: int = 0,
                         decode_vectors: bool = True, *, early_owner=None) -> "LadderStateSummary":
    """Read the live ladder of lane (b, g) into a LadderStateSummary.

    The cache stores summaries in two physically DECOUPLED places, so they are
    enumerated separately (reading ``level_count`` alone misses the shared tier):

      * PRIVATE ladder -- levels ``0..L-2`` (``0..L-1`` when ``shared_tier`` is
        off), per ALIVE cluster ``x``, by ``level_count[b,g,x,lev]``; owner = x.
        In J the inactive last bank can also hold the early owner's oldest singletons.
      * SHARED top tier -- level ``L-1``, enumerated through ``tier_cluster``
        (``K_max*B`` slots). A tagged slot's physical coordinate is
        ``divmod(slot, B)`` and its LOGICAL owner is the tag; one physical row
        can hold slots owned by different clusters.

    ``retained`` is every ARCHIVED token position in this lane. ``assign`` (opt.)
    maps a position to its cluster (dict / array / callable); when given, a
    summary's members are the retained positions in ``[p_lo, p_hi]`` WHOSE
    ASSIGNED CLUSTER IS THE SUMMARY'S OWNER -- without this filter a position
    owned by another cluster that happens to fall in the range is wrongly folded
    in (overlapping ranges are normal once clusters interleave). The recovery is
    VERIFIED per summary against the stored mass and mass-weighted position sum,
    and GLOBALLY: across every summary the members must be a disjoint partition
    that COVERS ``retained`` (disjointness alone cannot detect a dropped
    summary), and the per-cluster mass must equal ``n_total`` (so a missing store
    -- e.g. the whole shared tier -- fails loudly). The copy pool holds exact
    DUPLICATES and is counted separately, not in masses or the conservation sum.
    Summary vectors are int8-decoded."""
    import numpy as np
    import torch
    from litgpt.log_kv_int8 import decode

    K_max, L, B = cache.level_w.shape[2], cache.level_w.shape[3], cache.level_w.shape[4]
    inj = np.array(sorted(int(p) for p in retained))
    if assign is None:
        owner_of = None
    elif callable(assign):
        owner_of = {int(p): int(assign(int(p))) for p in inj}
    else:
        owner_of = {int(p): int(assign[int(p)]) for p in inj}

    def read_slot(owner, lev, x, s):
        w = float(cache.level_w[b, g, x, lev, s])
        plo = int(cache.level_p_lo[b, g, x, lev, s])
        phi = int(cache.level_p_hi[b, g, x, lev, s])
        swp = int(cache.level_sum_wp[b, g, x, lev, s])
        inside = inj[inj.searchsorted(plo):inj.searchsorted(phi, side="right")]
        if owner_of is not None:
            inside = inside[[owner_of[int(p)] == owner for p in inside]]
        if len(inside) != int(round(w)) or int(inside.sum()) != swp:
            raise ValueError(
                f"membership recovery failed for cluster {owner} level {lev} slot {s}: "
                f"range[{plo},{phi}] -> {len(inside)} members (w={w:.0f}), "
                f"pos-sum {int(inside.sum())} (sum_wp={swp})")
        vk = vv = ()
        if decode_vectors:
            vk = tuple(float(z) for z in decode(cache.level_k[b, g, x, lev, s],
                       cache.level_k_scale[b, g, x, lev, s], torch.float32).tolist())
            vv = tuple(float(z) for z in decode(cache.level_v[b, g, x, lev, s],
                       cache.level_v_scale[b, g, x, lev, s], torch.float32).tolist())
        return SummaryRecord(owner, lev, tuple(int(p) for p in inside),
                             int(round(w)), plo, phi, swp, vk, vv)

    records, private_occ, shared_occ = [], 0, 0
    top = L - 1 if cache.shared_tier else L          # private levels: 0..top-1
    for x in range(K_max):
        early = x == K_max - 1 and early_owner is not None
        if early and (bool(cache.alive[b, g, x]) or not 0 <= early_owner < x):
            raise ValueError("invalid J private owner")
        if not early and not bool(cache.alive[b, g, x]):
            continue
        for lev in range(top):
            for s in range(int(cache.level_count[b, g, x, lev])):
                records.append(read_slot(early_owner if early else x, lev, x, s))
                private_occ += 1
    if early_owner is not None:
        expected = [p for p in inj if owner_of[int(p)] == early_owner][:B]
        if (not expected or int(cache.level_count[b, g, -1, 0]) != len(expected)
                or int(cache.level_count[b, g, -1, 1])
                or any(r.members != (p,) for r, p in zip(records[-len(expected):], expected))):
            raise ValueError("J private segment does not contain the earliest singletons")
    if cache.shared_tier:
        tier = cache.tier_cluster[b, g]
        for slot in range(K_max * B):
            owner = int(tier[slot])
            if owner < 0:
                continue
            x, wi = divmod(slot, B)
            records.append(read_slot(owner, L - 1, x, wi))
            shared_occ += 1

    # global conservation: disjoint + covering + per-cluster mass == n_total.
    members = [p for r in records for p in r.members]
    if len(members) != len(set(members)):
        raise ValueError("ladder members are not disjoint across summaries")
    if set(members) != set(int(p) for p in inj):
        missing, extra = set(inj.tolist()) - set(members), set(members) - set(inj.tolist())
        raise ValueError(f"ladder members do not cover retained positions "
                         f"(missing {len(missing)}, extra {len(extra)})")
    for c in range(K_max):
        got = sum(r.w for r in records if r.cluster == c)
        want = int(cache.n_total[b, g, c])
        if got != want:
            raise ValueError(f"cluster {c} mass {got} != n_total {want}")

    off = cache.pool_offsets.tolist()
    copy_pool_occ = int(cache.alpha_valid[b, off[g]:off[g + 1]].sum())
    masses = tuple(r.w for r in records)
    return LadderStateSummary(alive_count=int(cache.alive[b, g].sum()),
                              private_ladder_occupancy=private_occ,
                              shared_tier_occupancy=shared_occ,
                              copy_pool_occupancy=copy_pool_occ,
                              masses=masses, summaries=tuple(records))


def synthetic_fixture_spec(seed: int = 0) -> dict:
    """A small-capacity fixture that forces repeated private AND shared-tier
    merges on a REAL ``LogStructuredKVCache``, so reproduction and distortion
    accounting are exercised on the upper levels an 8K smoke test may never reach.

    Returns ``{"model_kwargs", "cache_kwargs", "workload", "forces"}`` -- the
    arguments to build the cache (reusing the production ``make_model`` fixture's
    shared-tier constraints: cluster_k_max=2, private_cap defaulted to 64,
    budget_mode="direct_int8", beta_adaptive_merge, gamma_level0_reinsert,
    gamma_level_slack=0, 128-dim heads, shared_tier) plus a synthetic workload.

    Overflow is forced the way the ladder actually overflows: a NARROW ladder
    (``B_prime=4`` -> width B=3) plus many archive operations (``n_flush``). NOTE
    (corrected): having more latent key patterns than ``cluster_k_max`` does NOT
    open clusters past the active cap -- attach routing cannot -- so it cannot
    force merges; archive VOLUME through a narrow ladder is what overflows the
    private tier (Beta merges) and then the shared tier (non-singleton Ward
    merges). ``block_size`` is enlarged so RoPE anchors cover every position."""
    model_kwargs = dict(block_size=4096, n_layer=1, n_embd=256, n_head=2,
                        n_query_groups=2, padded_vocab_size=32)
    cache_kwargs = dict(
        B=128, B_prime=4,                      # narrow ladder: shared tier saturates sooner
        recent_size=8, prefill_block=8, second_order_scale=0.0,
        semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
        semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
        gamma_level_slack=0, budget_mode="direct_int8", storage_bits=8, shared_tier=True,
        semantic_replay_updates=True, copy_pool_tokens=2, copy_pool_policy="per_token",
    )
    workload = dict(n_flush=120, tokens_per_flush=8, head_dim=128,
                    n_batch=1, n_groups=2, n_clusters=1, seed=seed)
    forces = (
        "A narrow ladder (B_prime=4 -> B=3, several levels) plus ~120 archive "
        "operations of 8 tokens drives >64 private entries per cluster (repeated "
        "Beta merges) and overflows the shared tier (repeated non-singleton Ward "
        "merges up the levels). All tokens route to one cluster so each surviving "
        "summary owns a recoverable contiguous position block (count==w and "
        "sum==sum_wp verify the recovery). post_rope_mean + int8 exercise the S3 "
        "storage / quant path."
    )
    return {"model_kwargs": model_kwargs, "cache_kwargs": cache_kwargs,
            "workload": workload, "forces": forces}


def _cpu_state(cache):
    """Batch the transfers. The membership oracle does no per-slot CUDA reads."""
    from types import SimpleNamespace

    fields = ("level_w level_count level_p_lo level_p_hi level_sum_wp level_k level_v "
              "level_k_scale level_v_scale alive n_total pool_offsets alpha_valid tier_cluster")
    return SimpleNamespace(shared_tier=True, **{n: getattr(cache, n).detach().cpu() for n in fields.split()})


def _distortion(state, positions, blocks, boundary=None, clusters=None):
    """Direct member SSE, including singletons. The copy pool is checked separately."""
    import numpy as np

    members = [i for row in state.summaries for i in row.members]
    idx = np.fromiter((positions[i] for i in members), dtype=np.int64)
    weights = np.asarray(state.masses, dtype=np.int64)
    starts = np.cumsum(weights) - weights
    result = {}
    if boundary is not None:
        # Use recovered members, not the slot range (different owners interleave).
        prefix = np.asarray(members) < boundary
        if clusters is not None:
            owners = np.repeat([row.cluster for row in state.summaries], weights)
        left = np.add.reduceat(prefix.astype(np.int64), starts)
        mixed = np.flatnonzero((left > 0) & (left < weights))
        result.update(prefix_mass=int(prefix.sum()), suffix_mass=int((~prefix).sum()),
                      mixed_summaries=len(mixed), mixed_mass=int(weights[mixed].sum()))
    for key, col in (("k", 0), ("v", 1)):
        x = np.concatenate([pair[col] for pair in blocks])[idx].astype(np.float64)
        mu = np.add.reduceat(x, starts, axis=0) / weights[:, None]
        stored = np.asarray([getattr(row, "vec_" + key) for row in state.summaries], dtype=np.float64)
        ideal = float(np.square(x - np.repeat(mu, weights, axis=0)).sum())
        residual = np.square(x - np.repeat(stored, weights, axis=0))
        realized = float(residual.sum())
        if boundary is not None:
            per_token = residual.sum(axis=1)
            if clusters is not None:
                energy = np.square(x).sum(axis=1)
                for part, mask in (("prefix", prefix), ("suffix", ~prefix)):
                    name = part + "_" + key
                    result[name + "_energy"] = float(energy[mask].sum())
                    result[name + "_by_cluster"] = np.bincount(
                        owners[mask], weights=per_token[mask], minlength=clusters).tolist()
            result["prefix_" + key] = float(per_token[prefix].sum())
            result["suffix_" + key] = float(per_token[~prefix].sum())
            # Sorted members within each summary. Ward uses raw means, not decoded INT8.
            ward = 0.0
            for i in mixed:
                a, n, w = starts[i], left[i], weights[i]
                ward += ward_increment(n, w - n, x[a:a+n].mean(0), x[a+n:a+w].mean(0))
            result["mix_" + key] = float(ward)
        surplus = float((weights[:, None] * np.square(mu - stored)).sum())
        if not np.isclose(ideal + surplus, realized, rtol=1e-9, atol=1e-8):
            raise ValueError("ladder SSE decomposition failed")
        result.update({key + "_ideal": ideal, key + "_realized": realized, key + "_surplus": surplus})
    return result


def _new_replica(prod, cls=None):
    replica = (cls or type(prod))(**prod._p1_shadow_args)
    replica._is_prod_shadow = True
    replica._p1_shadow_args = None
    replica._p1_stats = replica._phase2 = False
    return replica


def _commit_replica(cache, assign, order, counts, k, v, pos, host, cut, *, observer=None):
    import torch
    from litgpt.log_kv_copy_pool import commit_candidates
    from litgpt.log_kv_phase2 import MergeCounts

    if cut is not None:
        cache._phase2_merges = observer if observer is not None else MergeCounts(cache, cut)
    cache._copy_candidates = {}
    try:
        with torch.no_grad(), cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(assign, order, counts, k, v, pos, host, record=False)
        commit_candidates(cache)
        if cut is not None:
            return cache._phase2_merges.finish(cache)
    finally:
        cache._phase2_merges = None
        cache._copy_candidates = None


def _cache_bytes(cache):
    storages = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                for name, x in cache.named_buffers() if name not in ("cos_cache", "sin_cache")}
    return sum(storages.values())


def _check_replica(prod, shadow):
    import torch

    for field in ("alpha_valid", "pool_offsets", "tier_cluster", "level_count", "n_total", "alive"):
        if not torch.equal(getattr(prod, field), getattr(shadow, field)):
            raise ValueError(f"PROD shadow mismatch: {field}")
    valid = prod.alpha_valid
    for field in ("alpha_pos", "copy_pool_scores", "alpha_k_raw", "alpha_v", "alpha_k_raw_scale", "alpha_v_scale"):
        if not torch.equal(getattr(prod, field)[valid], getattr(shadow, field)[valid]):
            raise ValueError(f"PROD copy pool mismatch: {field}")


def _shadow_run(prod, assign, order, counts, k, v, pos, host):
    """Opt-in, B=1 real-model diagnostic. Keep only the current sequence's oracle on CPU."""
    from hashlib import sha256

    import numpy as np
    import torch
    from litgpt.log_kv_p1 import emit

    if (prod.batch_size != 1 or len(counts) != 1 or counts[0] != k.size(2)
            or not prod.real_int8 or not prod.shared_tier or prod.semantic_anchor_mode != "post_rope_mean"
            or prod.copy_pool_policy != "per_token" or prod._copy_recenter is not None):
        raise ValueError("PROD audit requires dense single-sequence post_rope_mean, shared direct INT8 + per_token pool")
    boundary = int(os.getenv("LOGKV_GATE_BOUNDARY", "0")) or None
    held = os.getenv("LOGKV_P1_PHASE33") == "1"
    delayed = os.getenv("LOGKV_P1_PHASE3") == "1"
    split = os.getenv("LOGKV_P1_PHASE34B") == "1"
    direct = os.getenv("LOGKV_P1_PHASE36B") == "1"
    balance = os.getenv("LOGKV_P1_PHASE26") == "1"
    if sum((held, delayed, split, balance, direct)) > 1:
        raise ValueError("select one shadow policy")
    replica_cls = None
    if split:
        from litgpt.log_kv_phase34 import SplitCounts, SplitShadow
        replica_cls = SplitShadow
    if direct:
        from litgpt.log_kv_phase36 import DirectCounts, DirectShadow
        replica_cls = DirectShadow
    reserved = delayed or held or split
    # A new sequence starts at an explicit reset, even if its first position differs.
    if getattr(prod, "_p1_audit", None) is None:
        policy = None
        if balance or reserved or direct:
            if not prod._phase2 or not boundary or prod._historical or prod.semantic_seed_stop:
                raise ValueError("select one shadow policy with B, Phase 2 diagnostics and a boundary")
            policy = _new_replica(prod, replica_cls)
        prod._p1_seq = getattr(prod, "_p1_seq", -1) + 1
        # Keep replicas out of the model's registered modules and byte totals.
        prod._p1_audit = (_new_replica(prod), [{} for _ in range(prod.n_groups)],
                          [[] for _ in range(prod.n_groups)], {}, policy,
                          [{} for _ in range(prod.n_groups)] if policy is not None else None)
    shadow, owners, raw, index, policy, policy_owners = prod._p1_audit
    cut = (boundary if min(host[0]) >= boundary else 0) if prod._phase2 else None
    args = order, counts, k, v, pos, host
    merges = _commit_replica(shadow, assign, *args, cut)
    if prod._phase2:
        cache_bytes = _cache_bytes(prod)
    if policy is not None:
        if min(host[0]) < boundary <= max(host[0]):
            raise ValueError("shadow policy requires an aligned boundary")
        policy_assign = assign
        if reserved:
            before = np.asarray(policy._semantic_alive, dtype=bool)[0].copy()
            # H keeps the real boundary for the SSE and merge audits, but never releases slot 24.
            policy_assign, perm, sizes = policy._semantic_attach_decide(k, pos, host, counts, reserve_last=held or not cut)
            if not np.array_equal(perm, order) or not np.array_equal(sizes, counts):
                raise ValueError("reservation token order mismatch")
        elif balance and cut:
            # Independent decisions on B's raw inputs. Never write the proposal to B.
            plan = {}
            provisional, perm, sizes = policy._semantic_attach_decide(k, pos, host, counts, lb_plan=plan)
            if not np.array_equal(perm, order) or not np.array_equal(sizes, counts):
                raise ValueError("LB token order mismatch")
            if len(index) == boundary and not np.array_equal(provisional, assign):
                raise ValueError("LB initial decisions differ from B")
            policy_assign = plan["assign"]
            hashes = dict(provisional_sha256=sha256(provisional.tobytes()).hexdigest(),
                          assignment_sha256=sha256(policy_assign.tobytes()).hexdigest())
        observer = SplitCounts(policy, cut, policy_assign) if split else None
        if direct:
            observer = DirectCounts(policy, cut, assign)
        policy_merges = _commit_replica(policy, policy_assign, *args, cut, observer=observer)
        policy_bytes = _cache_bytes(policy)
        if policy_bytes != cache_bytes:
            raise ValueError("shadow policy cache budget mismatch")
        if balance and not cut:
            _check_replica(prod, policy)
        if direct or (balance and not cut):
            for field in ("centroid", "n_eff", "p_hi_c", "s_h", "n_total", "alive"):
                if not torch.equal(getattr(prod, field), getattr(policy, field)):
                    raise ValueError(f"shadow routing state mismatch: {field}")
        policy_cpu = _cpu_state(policy)

    _check_replica(prod, shadow)
    for p in host[0]:
        if int(p) in index:
            raise ValueError("duplicate archive position")
        index[int(p)] = len(index)
    cpu, replica = _cpu_state(prod), _cpu_state(shadow)
    for g in range(prod.n_groups):
        for j, offset in enumerate(order[0]):
            p = int(host[0][offset])
            owners[g][p] = int(assign[0, g, j])
            if policy is not None:
                policy_owners[g][p] = int(policy_assign[0, g, j])
        kt = prod._ladder_token_keys(k[0, g].detach().float(), pos[0].long())
        raw[g].append((kt.float().cpu().numpy().copy(), v[0, g].detach().float().cpu().numpy().copy()))
        a, b = [capture_ladder_state(cache, index.keys(), owners[g], g=g) for cache in (cpu, replica)]
        if policy is not None:
            early = policy.early_owner(g) if split and not policy._semantic_alive[0][g][-1] else None
            alt = capture_ladder_state(policy_cpu, index.keys(), policy_owners[g], g=g, early_owner=early)
        for other in ([b, alt] if balance and not cut else [b]):
            check = compare_ladder_states(a, other, vec_atol=0., vec_rtol=0., mass_atol=0., mass_rtol=0.)
            if not check["match"]:
                raise ValueError(f"PROD layer {prod._p1_layer} group {g}: {check['diffs']}")

        def row(state, tensors):
            result = dict(layer=prod._p1_layer, g=g, seq=prod._p1_seq, flush=len(raw[g])-1,
                          mass=sum(state.masses), private=state.private_ladder_occupancy,
                          shared=state.shared_tier_occupancy, copies=state.copy_pool_occupancy,
                          **_distortion(state, index, raw[g], boundary, prod.K_max if prod._phase2 else None))
            if policy is not None:
                result.update(levels=tensors.level_count[0, g, :, :-1].sum(0).tolist(), width=prod.B)
            return result

        emit("shadow", dict(match=True, **row(a, cpu),
                            **(dict(merges=merges[g], cache_bytes=cache_bytes) if prod._phase2 else {})))
        if reserved:
            ids = policy_assign[0, g]
            load = np.bincount(ids, minlength=prod.K_max)
            target, details = ("held" if held else "delayed"), {}
            if split:
                target = "split"
                details = dict(split=observer.info[g], physical=policy_cpu.level_count[0, g, :, :-1].tolist())
            emit(target, dict(
                **row(alt, policy_cpu), merges=policy_merges[g], cache_bytes=policy_bytes, **details,
                counts=load.tolist(), opened=np.flatnonzero(~before[g] & (load > 0)).tolist(),
                active=int(sum(policy._semantic_alive[0][g])), changed=int((ids != assign[0, g]).sum()),
                assignment_sha256=sha256(ids.tobytes()).hexdigest()))
        elif direct:
            cohort = observer.cohort(g, owners[g], index, raw[g], a, alt, prod.B)
            emit("bplus", dict(**row(alt, policy_cpu), merges=policy_merges[g], cache_bytes=policy_bytes,
                               cohort=cohort, physical=policy_cpu.level_count[0, g, :, :-1].tolist(),
                               assignment_sha256=sha256(policy_assign.tobytes()).hexdigest(),
                               counts=np.bincount(policy_assign[0, g], minlength=prod.K_max).tolist(),
                               changed=int((policy_assign[0, g] != assign[0, g]).sum())))
        elif balance and cut:
            emit("lb", dict(**row(alt, policy_cpu), merges=policy_merges[g], cache_bytes=policy_bytes,
                            load=plan["loads"][g], changed=int((policy_assign[0, g] != assign[0, g]).sum()), **hashes))


def to_json(reports: list[LadderDistortionReport], path: str) -> None:
    with open(path, "w") as fh:
        json.dump([r.to_dict() for r in reports], fh, indent=2, sort_keys=True)
