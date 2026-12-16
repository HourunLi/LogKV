"""Phase 2.7 membership accounting and standard-library CLI on synthetic Phase 2 logs."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import phase27 as audit
from logkv_phase2 import CUT, FLUSH, LENGTH, ORDERS, arm_configs, p1


def batch(counts, opened=(), direct=None):
    return dict(counts=counts, opened=list(opened), direct=direct or [0]*len(counts))


def test_fixed_cohorts_and_delayed_reuse():
    trace = [batch([8, 1, 0, 0], (0, 1))] + [batch([9, 0, 0, 0])]*7
    trace += [batch([8, 0, 1, 0], [2]), batch([2, 0, 5, 2], [3], [1, 0, 3, 0])]
    trace += [batch([1, 0, 0, 8])]*5
    lanes = {(s, 8, 0): trace for s in (4, 5)}
    cold = audit.cold_rows(lanes, 1)
    assert len(cold["all"]) == 2  # identical AA/AB prefix counted once
    assert cold["tiny"] == [audit.Use(1, 0, 0, 0, 0)]
    new, old, wins = audit.switch_rows(lanes, 5)
    assert new == [audit.Use(1, 5, 1, 3, 0)]
    assert len(old) == 2 and old[1].later == 0  # include unfed old, exclude d1 birth
    assert wins == [[False, True, False]]
    assert audit.switch_rows(lanes, 7) == ([], [], [])


def test_same_lane_suffix_sse_and_distinct_energy():
    trace = [batch([8, 0], [0])] + [batch([8, 0])]*7 + [batch([6, 2], [1])]
    lanes = {(5, 8, i): trace if not i else trace[:8]+[batch([8, 0])] for i in range(8)}
    e = dict(suffix_mass=8, suffix_k=16, suffix_k_energy=32, suffix_k_by_cluster=[12, 4],
             suffix_v=12, suffix_v_energy=24, suffix_v_by_cluster=[0, 12])
    b = dict(suffix_mass=8, suffix_k=4, suffix_k_energy=16, suffix_v=8, suffix_v_energy=8)
    rows = {(5, 8, 0, 8): e, (1, 8, 0, 8): b}
    ratios, deltas, assoc = audit.reconstruction(lanes, rows, 5, 8, [8])
    assert assoc == {8: (1, [None, None])}
    assert ratios == [[1.], []]  # no ratio if old error is zero
    assert deltas == [[250000.], [-500000.]]
    e["suffix_k_by_cluster"][0] += 1
    with pytest.raises(ValueError, match="cluster SSE"):
        audit.reconstruction(lanes, rows, 5, 8, [8])


def test_ranks_and_insufficient_support():
    assert audit.rank_corr([1, 2, 2, 3], [4, 3, 2, 1]) == pytest.approx(-0.948683298)
    assert audit.rank_corr([1, 1, 1], [1, 2, 3]) is None
    assert audit.rank_corr([1, 2], [4, 5]) is None


def synthetic_logs(root):
    seqs = [dict(seq=i, pair=1, order=ORDERS[i%4], boundaries=[CUT], sha256=str(i%4),
                 arm="BE"[i//4], documents=[dict(id=c) for c in ORDERS[i%4]], label=str(i))
            for i in range(8)]
    cfg = arm_configs(dict(log_kv_semantic_seed_mode="legacy", log_kv_semantic_seed_stop=False,
                      log_kv_semantic_lambda_attach=1, log_kv_cluster_lambda_rel=1,
                      log_kv_semantic_novelty_dispatch=False, log_kv_budget_mode="direct_int8",
                      log_kv_shared_tier=True, log_kv_copy_pool_tokens=1024,
                      log_kv_copy_pool_policy="per_token", log_kv_cluster_k_max=24), "winner.json")
    p1.write(root / "boundaries.json", dict(phase=2, sequences=seqs, configs=cfg, flush_tokens=FLUSH))
    p1.write(root / "winner.json", dict(s_h=[[1.]*8]*36))
    (root / "stage1").mkdir()
    with (root / "prompts.jsonl").open("w") as prompts, (root / "dispatch.jsonl").open("w") as events, \
         (root / "stage1/routing_diag_rank0.jsonl").open("w") as routing, (root / "shadow.jsonl").open("w") as ladder:
        for s in range(8):
            print(json.dumps(dict(tokens=LENGTH, sha256=str(s%4))), file=prompts)
            for f in range(15):
                n = 24 if s < 4 else 20 + int(s == 5 and f >= 8)
                before = 0 if not f else n-int(f == 8 and s == 5)
                counts = [FLUSH-n+1]+[1]*(n-1)+[0]*(24-n)
                x = batch(counts, range(before, n))
                x.update(orphan=counts, shadow_counts=counts, new_mass=sum(counts[before:n]),
                         movable=FLUSH-(n-before), lower=0, moved=0, extra=0., next_gap=None, lower_gap=None,
                         all_load={}, orphan_load={}, shadow_load={})
                event = dict(start=FLUSH*f, valid=FLUSH*8, assignment_sha256=str(f), opened=8*(n-before),
                             active_after=[[n]*8], loads=[x]*8)
                route = dict(seq=s, flush=f, rank=0, b=0, n_tokens=FLUSH, min_pos=FLUSH*f, max_pos=FLUSH*(f+1)-1,
                             K_max=24, seed_stop=s>=4, historical=s>=4, active_before=before, seed_r2=3., r2=1.,
                             routing_state_sha256="ok", winner_unchanged=1, changed_direct=0, changed_orphan=0,
                             lost_admission=0, threshold_band=0, semantic_admission=0, admission_rate=0,
                             n_orphan=FLUSH, s_winner_p50=1, semantic_min_p50=1, semantic_min_p90=1, semantic_min_p99=1,
                             nn_nonzero_p50=1, novel_frac=0, nn_zero_frac=0, semantic_max_n=1,
                             mean_excess=0, conditional_excess=None)
                mass = (f+1)*FLUSH
                suffix = max(0, mass-CUT)
                row = dict(seq=s, flush=f, mass=mass, match=True, mixed_mass=0, prefix_mass=min(mass, CUT),
                           suffix_mass=suffix, private=1, shared=1, copies=1, cache_bytes=500, merges={})
                for q in "kv":
                    row.update({"prefix_"+q: 1, "suffix_"+q: suffix, "prefix_"+q+"_energy": 10,
                                "suffix_"+q+"_energy": 2*suffix, "suffix_"+q+"_by_cluster":
                                [a*max(0, f-7) for a in counts], "mix_"+q: 0, q+"_ideal": 1+suffix,
                                q+"_realized": 1+suffix})
                for layer in range(36):
                    print(json.dumps(dict(event, layer=layer)), file=events)
                    for g in range(8):
                        print(json.dumps(dict(route, layer=layer, g=g)), file=routing)
                        if layer in p1.LAYERS:
                            print(json.dumps(dict(row, layer=layer, g=g)), file=ladder)


def test_offline_command(tmp_path):
    synthetic_logs(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    run = [sys.executable, "-B", "-S", str(Path(audit.__file__).resolve()), str(tmp_path)]
    out = subprocess.check_output(run, text=True, cwd=tmp_path)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    parsed = [" ".join(line.split()) for line in out.splitlines()]
    assert any(line.startswith("B all 13824 ") for line in parsed)
    assert any(line.startswith("E AB new 288 ") for line in parsed)
    assert "E BA new n=0" in parsed
    assert "AB L8-32 d6 K/V 1(32) 1(32) | +0.0(0/32) +0.0(0/32)" in parsed
    meta = p1.read(tmp_path / "boundaries.json")
    meta["sequences"][5]["sha256"] = "bad"
    p1.write(tmp_path / "boundaries.json", meta)
    with pytest.raises(ValueError, match="unmatched B/E"):
        audit.load(tmp_path)
