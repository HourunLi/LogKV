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
    / ``_sweeps`` (:561), whose ``shift = alpha*beta*dab`` is the Ward residual.

Width / level count are derived at build time via
``log_kv_int8.shared_tier_levels`` and ``copy_pool_ladder_width`` (:1046-1065);
int8 storage via ``log_kv_int8.encode`` / ``decode`` / ``store_rows`` /
``read_ladder``.

------------------------------------------------------------------------------
Reuse seam (the key find): merge distortion is ALREADY instrumented
------------------------------------------------------------------------------
The copy pool already measures realized merge distortion -- that is how K24
"retains copies by first-merge distortion". Reuse, do not reimplement:

  * ``log_kv_copy_pool.tier_distortion(pair)``  -- normalized distortion of one
    merge pair (the Ward/quant residual at the merge inputs).
  * ``log_kv_copy_pool.collect_beta(...)``      -- fires at PRIVATE (Beta) merges.
  * ``log_kv_copy_pool.collect_tier_pair(...)`` -- fires at SHARED-TIER merges.

So the private-vs-shared split the review asks for maps directly onto these two
collectors. A shadow run reuses them to accumulate E_ladder per level per arm.

------------------------------------------------------------------------------
Shadow-cache plan (to implement AFTER equivalence passes)
------------------------------------------------------------------------------
Per arm (PROD / S1 / S3), per observed (layer, b, g):
  1. Build a real ``LogStructuredKVCache`` (or reuse its ladder methods) with the
     SAME config via ``ShadowLadderConfig.from_cache`` below -- same K_max,
     shared_tier, private_cap, copy-pool budget/policy, anchor mode, int8 bits,
     adaptive Beta, radius/eta/g0. This preserves width, level count, private
     mass and copy-pool budget.
  2. Drive it with the ARM's assignment (from the shared ``_decide_assign``
     kernel) in position order, via ``_semantic_new_cluster`` / the commit path,
     NOT production's assignment. Centroids/storage evolve under that routing.
  3. Accumulate realized distortion by reusing ``tier_distortion`` at
     ``collect_beta`` (private) and ``collect_tier_pair`` (shared tier), and the
     per-summary SSE from the ladder accumulators.
  4. Quant decomposition (review pt 6), per summary s with ideal mean mu_s,
     stored mu_hat_s (int8), mass w_s:
        sum_i ||x_i - mu_hat_s||^2 = sum_i ||x_i - mu_s||^2  +  w_s ||mu_s - mu_hat_s||^2
     i.e. merge-induced + storage(quant)-induced. First approximation (review pt
     6, sanctioned): incremental Ward residuals at the actual merge inputs via
     ``tier_distortion``/``_merge``'s ``shift``, decomposition documented. Exact
     later: keep original-member sufficient statistics (sum/sumsq/cnt) beside a
     small subset of shadow summaries -- no full token history.

Keep K and V separate throughout (V is routed the same but stored/merged in its
own ladder). Report one ``LadderDistortionReport`` per (arm, layer, b, g);
pool matched PROD/S1/S3 triples (as Stage 2A pools matched S1/S3 pairs) and form
R2_ladder from summed E_ladder.

Development order (review pt 8): this lands as step 3, after single-step +
stateful equivalence (step 2) are green on a small smoke test.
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


@dataclass
class LadderDistortionReport:
    """Realized distortion for one (arm, layer, b, g). All energies are sums
    over the sequence so pooling is additive; K and V are kept separate."""

    arm: str
    layer: int
    b: int
    g: int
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
    """Pool matched (layer,b,g) triples and form R2_ladder from summed energies,
    mirroring Stage 2A's matched-pair pooling. Returns per-(layer,group) ratios."""
    from collections import defaultdict

    by = defaultdict(dict)   # (layer,b,g) -> arm -> report
    for r in reports:
        by[(r.layer, r.b, r.g)][r.arm] = r
    pools = defaultdict(lambda: defaultdict(float))   # (layer,g) -> arm -> summed field
    matched = excluded = 0
    for (layer, b, g), arms in by.items():
        if {"S1", "S3"} <= arms.keys():
            matched += 1
            for arm, rep in arms.items():
                pools[(layer, g)][arm] += getattr(rep, field_name)
        else:
            excluded += 1
    out = {"matched": matched, "excluded": excluded, "by_layer_group": {}}
    for (layer, g), arm_sum in sorted(pools.items()):
        if arm_sum.get("S1", 0.0) > 0:
            out["by_layer_group"][f"{layer},{g}"] = {
                "R2_ladder": arm_sum.get("S3", 0.0) / arm_sum["S1"],
                "E_S1": arm_sum.get("S1", 0.0), "E_S3": arm_sum.get("S3", 0.0),
                "E_PROD": arm_sum.get("PROD", 0.0),
            }
    return out


def _shadow_run(*args, **kwargs):
    raise NotImplementedError(
        "R2_ladder shadow-ladder driver is deferred until equivalence passes. "
        "Implement by reusing LogStructuredKVCache ladder methods per arm and the "
        "log_kv_copy_pool.tier_distortion / collect_beta / collect_tier_pair seams; "
        "see this module's docstring for the plan."
    )


def to_json(reports: list[LadderDistortionReport], path: str) -> None:
    with open(path, "w") as fh:
        json.dump([r.to_dict() for r in reports], fh, indent=2, sort_keys=True)
