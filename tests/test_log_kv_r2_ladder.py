"""Regression tests for log_kv_r2_ladder (review pts 2-3): the raw Ward SSE
increment (not the normalized copy-pool score) and matched-sample pooling that
never overwrites across sequences/ranks."""

import numpy as np
import pytest

pytest.importorskip("torch")

from litgpt.log_kv_r2_ladder import LadderDistortionReport, pool_r2_ladder, ward_increment


def test_ward_increment_is_raw_sse_not_normalized_score():
    # masses (2,3): scaling inputs (0,1)->(0,10) must scale the raw increment 100x
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([1.0]))) - 1.2) < 1e-9
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([10.0]))) - 120.0) < 1e-9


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
