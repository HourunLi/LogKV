"""Regression tests for log_kv_r2_ladder (review pts 2-3): the raw Ward SSE
increment (not the normalized copy-pool score), matched-sample pooling that
never overwrites across sequences/ranks, and the step-A ladder-reproduction
contract (LadderStateSummary / compare_ladder_states / synthetic_fixture_spec)."""

import numpy as np
import pytest

pytest.importorskip("torch")

from litgpt.log_kv_r2_ladder import (
    LadderDistortionReport,
    LadderStateSummary,
    compare_ladder_states,
    pool_r2_ladder,
    synthetic_fixture_spec,
    ward_increment,
)


def test_ward_increment_is_raw_sse_not_normalized_score():
    # masses (2,3): scaling inputs (0,1)->(0,10) must scale the raw increment 100x
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([1.0]))) - 1.2) < 1e-9
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([10.0]))) - 120.0) < 1e-9


def test_ward_increment_equals_W_times_reducer_shift():
    # the reducer's shift underweights by the merged mass W: dE = W*shift
    rng = np.random.default_rng(0)
    for _ in range(200):
        wi, wj = rng.uniform(1, 50, size=2)
        xi, xj = rng.normal(size=4), rng.normal(size=4)
        W = wi + wj
        shift = (wi * wj / W**2) * float(((xi - xj) ** 2).sum())
        dE = float(ward_increment(wi, wj, xi, xj))
        assert abs(dE - W * shift) < 1e-9 * max(1.0, abs(dE))


def _rep(arm, seq, e, tok=10, flush=3, rank="0"):
    return LadderDistortionReport(arm=arm, layer=8, b=0, g=0, seq=seq, rank=rank,
                                  n_tokens=tok, final_flush=flush, ladder_sse_k=e)


def test_pool_matches_samples_across_sequences():
    # two samples S1=[100,100], S3=[50,150] -> pooled 200/200 = 1.0 (not 1.5/0.5)
    for order in ([0, 1], [1, 0]):
        s1, s3 = {0: 100.0, 1: 100.0}, {0: 50.0, 1: 150.0}
        reps = []
        for s in order:
            reps += [_rep("S1", s, s1[s]), _rep("S3", s, s3[s])]
        out = pool_r2_ladder(reps)
        assert abs(out["by_layer_group"]["8,0"]["R2_ladder"] - 1.0) < 1e-9
        assert out["matched"] == 2 and out["excluded"] == 0
        assert out["per_sample_ratios"] == [0.5, 1.5]


def test_pool_excludes_incomplete_and_mismatched():
    reps = [_rep("S1", 0, 100.0), _rep("S3", 0, 50.0),           # matched
            _rep("S1", 1, 100.0),                                # S3 missing
            _rep("S1", 2, 100.0), _rep("S3", 2, 50.0, tok=11)]   # token-count mismatch
    out = pool_r2_ladder(reps)
    assert out["matched"] == 1 and out["excluded"] == 2


def test_pool_distinguishes_ranks():
    reps = [_rep(a, 0, 100.0, rank=rk) for rk in ("0", "1") for a in ("S1", "S3")]
    assert pool_r2_ladder(reps)["matched"] == 2


# --- step A: ladder-reproduction contract ----------------------------------

def _state(**kw):
    base = dict(alive_count=5, private_occupancy=3, shared_occupancy=2,
                masses=(10, 7, 4, 2, 1),
                merge_ops=(("private", 1, 1), ("shared", 2, 3)),
                ward_k=12.5, ward_v=8.0)
    base.update(kw)
    return LadderStateSummary(**base)


def test_compare_match_is_permutation_and_orientation_robust():
    # a PROD-driven shadow reproduces production exactly; mass order, merge-op
    # order and merge orientation (w_i<->w_j) must not matter, and ward is within tol
    a = _state()
    b = _state(masses=(1, 2, 4, 7, 10),
               merge_ops=(("shared", 3, 2), ("private", 1, 1)),
               ward_k=12.5 + 1e-9)
    assert compare_ladder_states(a, b)["match"] is True


def test_compare_flags_each_mismatch_kind():
    a = _state()
    assert "alive_count" in compare_ladder_states(a, _state(alive_count=6))["diffs"]
    occ = compare_ladder_states(a, _state(private_occupancy=4, shared_occupancy=1))["diffs"]
    assert "private_occupancy" in occ and "shared_occupancy" in occ
    assert "masses" in compare_ladder_states(a, _state(masses=(10, 7, 4, 2, 99)))["diffs"]
    d = compare_ladder_states(a, _state(
        merge_ops=(("private", 1, 1), ("shared", 2, 3), ("shared", 1, 4))))["diffs"]
    assert "merge_ops" in d and d["merge_ops"]["only_shadow"]
    assert "ward_k" in compare_ladder_states(a, _state(ward_k=99.0))["diffs"]
    assert "ward_v" in compare_ladder_states(a, _state(ward_v=99.0))["diffs"]


def test_synthetic_fixture_forces_merges():
    spec = synthetic_fixture_spec(seed=7)
    cfg, wl = spec["config"], spec["workload"]
    # small caps + more latent clusters than capacity -> private overflow + shared saturation
    assert cfg.shared_tier is True and cfg.private_cap < cfg.k_max
    assert wl["n_latent"] > cfg.k_max and wl["n_flush"] >= 16
    # S3 storage/quant path is exercised
    assert cfg.anchor_mode == "post_rope_mean" and cfg.real_int8 is True
    assert cfg.copy_pool_seed == 7
