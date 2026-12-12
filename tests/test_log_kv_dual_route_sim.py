"""Regression tests for the Stage 2A dual-route simulator (``litgpt.log_kv_dual_route_sim``).

Focus: the sequence-reset path. The state key is ``(layer, b, g, arm)``; an earlier
reset loop unpacked a 3-tuple and raised ``ValueError`` on the second sequence.
Because the simulator swallows its own exceptions (to never break eval), that bug
was silent -- it only showed up as an ``{"error": ...}`` line and contaminated
results. This test drives two consecutive sequences through ONE simulator
instance and asserts no error line, a fresh sequence id, and that per-arm state
was actually reset (not accumulated across the boundary).
"""

import json

import pytest
import torch

from litgpt import log_kv_dual_route_sim as M


class _FakeCache:
    """Minimal stand-in exposing only what ``_observe`` reads."""

    def __init__(self, K, B, G):
        self.K_max = K
        self.cluster_lambda_rel = 1.0
        self.seg_eta = 1.0
        self.seg_g0 = 1.0
        self.semantic_seed_stop = False
        self.s_h = torch.ones(B, G, dtype=torch.float64)
        self.alive = torch.zeros(B, G, K, dtype=torch.bool)
        self.cos_cache = None
        self.sin_cache = None
        self.rope_n_elem = 0


def _run_two_sequences(tmp_path, monkeypatch, seed_stop=False):
    monkeypatch.setenv("LOGKV_DUAL_ROUTE_DIR", str(tmp_path))
    monkeypatch.setenv("LOGKV_DUAL_ROUTE_LAYERS", "all")
    monkeypatch.delenv("LOGKV_DUAL_ROUTE_GROUPS", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    # Avoid needing valid RoPE caches: post-RoPE keys = pre-RoPE keys for the test.
    monkeypatch.setattr(M, "materialize_anchor_keys", lambda k, anchors, *a, **kw: k.unsqueeze(-2))
    M._sim = None  # reset process singleton so env knobs take effect

    sim = M._dual_route_sim()
    assert sim is not None
    cache = _FakeCache(K=24, B=1, G=2)
    cache.semantic_seed_stop = seed_stop
    B, G, T, dk = 1, 2, 6, 8
    torch.manual_seed(0)

    def flush(start_pos):
        k = torch.randn(B, G, T, dk)
        v = torch.randn(B, G, T, dk)
        pos = (torch.arange(T) + start_pos).unsqueeze(0).expand(B, -1).contiguous()
        sim.observe_flush(cache, k, v, pos, pos.tolist())

    flush(0)        # sequence 0, positions 0..5
    flush(100)      # same sequence (positions keep rising), flush 1
    flush(0)        # positions reset -> NEW sequence -> triggers the reset path

    recs = [json.loads(line) for line in (tmp_path / "dual_route_rank0.jsonl").read_text().splitlines() if line.strip()]
    return recs


def test_two_consecutive_sequences_reset(tmp_path, monkeypatch):
    recs = _run_two_sequences(tmp_path, monkeypatch)

    errors = [r for r in recs if "error" in r]
    assert not errors, f"simulator recorded an error (reset path regressed): {errors}"

    # two sequences observed; the reset starts a fresh sequence id and flush count
    seqs = sorted({r["seq"] for r in recs})
    assert seqs == [0, 1], seqs
    seq0 = {r["flush"] for r in recs if r["seq"] == 0}
    seq1 = {r["flush"] for r in recs if r["seq"] == 1}
    assert seq0 == {0, 1} and seq1 == {0}, (seq0, seq1)

    # all three arms present, for every (b, g) lane
    assert {r["arm"] for r in recs} == {"PROD", "S1", "S3"}
    assert {(r["b"], r["g"]) for r in recs} == {(0, 0), (0, 1)}

    # state was reset, not accumulated: the first flush of seq 1 processed exactly
    # T tokens (same positions as seq 0's first flush), so tokens_total == T there.
    first_of_seq1 = [r for r in recs if r["seq"] == 1 and r["flush"] == 0 and r["arm"] == "S1"]
    assert first_of_seq1 and all(abs(r["tokens_total"] - 6) < 0.5 for r in first_of_seq1), first_of_seq1
    # and occupancy restarted from empty (pre-flush active_before == 0 after reset)
    assert all(r["active_before"] == 0 for r in first_of_seq1), first_of_seq1


def test_two_consecutive_sequences_reset_seed_stop(tmp_path, monkeypatch):
    # The seed-stop branch exercises a different code path in _decide_assign; make
    # sure the reset is clean there too.
    recs = _run_two_sequences(tmp_path, monkeypatch, seed_stop=True)
    assert not [r for r in recs if "error" in r]
    assert sorted({r["seq"] for r in recs}) == [0, 1]
