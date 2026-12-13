"""R2_ladder: design + interfaces for realized hierarchical-ladder distortion.

STATUS: design + typed interfaces only. The shadow-ladder *driver* is deferred
until the equivalence probe (``log_kv_route_equiv``) confirms the shared routing
kernel reproduces production; R2_ladder's interpretation depends on that, so we
do not build the decisive measurement on an unverified kernel. The stubs below
raise NotImplementedError and cite the exact production seams to wire.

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
    summaries merge by incremental Ward. Entry points:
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

Validation sequence when the driver is built (review pt 5), to separate
ladder-reproduction errors from counterfactual-routing errors:
  A. Drive a PROD shadow ladder with production's ACTUAL committed assignments
     (not the kernel's) and verify it reproduces production: summary counts,
     summary masses, private vs shared occupancy, the merge decisions, and the
     raw K/V Ward increments. Capture both ladders as a ``LadderStateSummary``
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
from dataclasses import asdict, dataclass, field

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


@dataclass
class LadderStateSummary:
    """One ladder's observable state, captured for reproduction checks (step A).

    Populated from a live cache by the (deferred) torch driver; the fields and
    their comparison are pure and tested here. ``masses`` are integer token
    counts per top-level summary (compared as a permutation-robust multiset).
    ``merge_ops`` is the sequence of realized merge decisions, each a
    ``(tier, w_i, w_j)`` with ``tier in {"private","shared"}`` and integer masses;
    the comparison canonicalizes orientation (w_i<=w_j) and compares as a multiset
    so batched-merge ordering does not matter. ``ward_k``/``ward_v`` are the summed
    RAW Ward increments (``ward_increment``) for K and V."""

    alive_count: int
    private_occupancy: int
    shared_occupancy: int
    masses: tuple = ()
    merge_ops: tuple = ()
    ward_k: float = 0.0
    ward_v: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _canon_merge(op):
    tier, wi, wj = op
    wi, wj = int(round(wi)), int(round(wj))
    return (str(tier), min(wi, wj), max(wi, wj))


def compare_ladder_states(prod: LadderStateSummary, shadow: LadderStateSummary, *,
                          mass_rtol: float = 1e-4, mass_atol: float = 1e-6,
                          ward_rtol: float = 1e-4, ward_atol: float = 1e-9) -> dict:
    """Diff a shadow ladder against production (step A). Occupancy and alive
    counts must match exactly; summary masses must match as a sorted multiset
    within tolerance; merge decisions must match as a canonicalized multiset; the
    raw K/V Ward increments must match within tolerance. A shadow driven by
    production's ACTUAL committed assignment should reproduce production exactly
    (same commit code), so this establishes the injection harness before any
    counterfactual-routing numbers are trusted. Returns {"match", "diffs"}."""
    from collections import Counter

    def close(a, b, rtol, atol):
        return abs(a - b) <= atol + rtol * max(abs(a), abs(b))

    diffs: dict = {}
    for fld in ("alive_count", "private_occupancy", "shared_occupancy"):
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
    return {"match": not diffs, "diffs": diffs}


def synthetic_fixture_spec(seed: int = 0) -> dict:
    """A small-capacity fixture that forces repeated private AND shared-tier
    merges, so step-A reproduction is exercised on the upper levels an 8K smoke
    test may never reach. Returns {"config": ShadowLadderConfig, "workload": dict,
    "forces": str}. The (deferred) torch driver builds a LogStructuredKVCache from
    ``config``, synthesizes ``workload`` keys/positions, drives PROD and a shadow
    through the ``_semantic_attach_commit`` injection seam, captures each as a
    LadderStateSummary, and diffs them with ``compare_ladder_states``. The numbers
    are a starting point: raise ``n_latent`` / ``n_flush`` if the top level still
    does not saturate in the target build."""
    config = ShadowLadderConfig(
        k_max=8, shared_tier=True, private_cap=4, anchor_mode="post_rope_mean",
        beta_adaptive_merge=True, copy_pool_tokens=16, copy_pool_policy="per_token",
        copy_pool_seed=seed, cluster_lambda_rel=1.0, seg_eta=0.0, seg_g0=1.0,
        budget_mode=None, storage_bits=8, real_int8=True,
    )
    workload = {
        "n_flush": 24, "tokens_per_flush": 32, "dim_k": 16, "dim_v": 16,
        "n_latent": 16, "cluster_spread": 0.05, "seed": seed,
        "n_batch": 1, "n_groups": 2,
    }
    forces = (
        "k_max=8 with n_latent=16 well-separated centroids keeps opening clusters "
        "past the alive cap, so the private tier (cap 4) overflows and triggers "
        "repeated Beta merges; across 24 flushes the shared tier saturates and "
        "triggers repeated Ward merges, including non-singleton merges on the upper "
        "levels. post_rope_mean + int8 exercise the S3 storage / quant path."
    )
    return {"config": config, "workload": workload, "forces": forces}


def _shadow_run(*args, **kwargs):
    raise NotImplementedError(
        "R2_ladder shadow-ladder driver is deferred until the equivalence smoke "
        "test passes. Implement the THIN injection seam: convert each arm's "
        "per-token assignment to the commit's position-order layout and call "
        "production's own LogStructuredKVCache._semantic_attach_commit(assign, "
        "order, counts, k_raw, v, positions, positions_host, record, group=None); "
        "the private/shared ladder and all merges are then production code. "
        "Capture PROD and shadow as LadderStateSummary and gate on "
        "compare_ladder_states (step A) before enabling S1/S3; exercise it on "
        "synthetic_fixture_spec(). See this module's docstring for the plan."
    )


def to_json(reports: list[LadderDistortionReport], path: str) -> None:
    with open(path, "w") as fh:
        json.dump([r.to_dict() for r in reports], fh, indent=2, sort_keys=True)
