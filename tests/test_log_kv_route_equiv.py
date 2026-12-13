"""Regression tests for the routing-equivalence probe (review pt 1).

Covers the disagreement classifier -- it must classify by the margin of the
decision that ACTUALLY diverged (so an A/B near-tie never explains a jump to a
distant cluster C), across all stages, and must retain as unexplained any case
whose production stage cannot be established (``ambiguous``) -- and the strict
PASS/FAIL verdict, which must fail on probe errors, record gaps, unexplained
disagreements, empty records, a post-RoPE mismatch, or coverage that is
unverified / missing lanes / truncated, independently of the raw exact rate.
"""

import json

import pytest

pytest.importorskip("torch")

from litgpt.log_kv_route_equiv import _aggregate, _classify_disagreement

EPS = 0.01


def test_classify_covers_all_stages_and_distant_c():
    # nearest-stage tie between the ACTUAL chosen pair
    assert _classify_disagreement(True, 1.0, 1.0 + 0.5 * EPS, None, None, False, EPS) == (True, "nearest_tie")
    # the distant-C trap: a near-tie must NOT explain a jump to a far cluster
    assert _classify_disagreement(True, 1.0, 50.0, None, None, False, EPS) == (False, "hard")
    # admission boundary (reliably-established direct/orphan status flip)
    assert _classify_disagreement(True, 1.0, 50.0, 0.3 * EPS, None, False, EPS) == (True, "admission")
    assert _classify_disagreement(True, 1.0, 50.0, 5 * EPS, None, False, EPS) == (False, "hard")
    # seed-stop boundary (only passed when seed-stop was actually enabled)
    assert _classify_disagreement(True, 1.0, 50.0, None, 0.4 * EPS, False, EPS) == (True, "seed_stop")
    # production opened a cluster the simulator did not -> seed-selection divergence
    assert _classify_disagreement(False, 1.0, float("inf"), None, None, False, EPS) == (False, "seed_mismatch")
    # stage unknowable, nothing positively explains -> unexplained "ambiguous",
    # NOT silently attributed to admission
    assert _classify_disagreement(True, 1.0, 50.0, None, None, True, EPS) == (False, "ambiguous")


def _ss(total, exact, unexpl=0, reasons=None, fd=None):
    r = {"admission": 0, "nearest_tie": 0, "seed_stop": 0,
         "hard": 0, "seed_mismatch": 0, "ambiguous": 0}
    if reasons:
        r.update(reasons)
    return {"total": total, "exact": exact, "dis": total - exact, "unexplained": unexpl,
            "by_reason": r, "count_l1": 0, "count_max": 0, "maxpos_absdiff": 0.0, "first_div": fd}


def _rec(seq, flush, ss, postrope=0.0, b=0, g=0):
    return {"rank": "0", "layer": 8, "b": b, "g": g, "seq": seq, "flush": flush, "n_tokens": 10,
            "max_pos": 100, "r2": 1.0, "eps": 1e-3, "cache_active": 3, "ss": ss, "ss_details": [],
            "mirror": {"total": 10, "exact": 10, "dis": 0}, "mirror_active": 3,
            "drift": {"cos_min": 0.99, "cos_mean": 0.99, "absmax": 0.1}, "postrope_absmax": postrope}


def _write(tmp_path, recs):
    (tmp_path / "route_equiv_rank0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def _manifest(tmp_path, recs, bump=0):
    """Write a coverage manifest matching recs (bump>0 to force truncation)."""
    cov = {}
    for r in recs:
        k = (str(r["rank"]), int(r["layer"]), int(r["b"]), int(r["g"]), int(r["seq"]))
        cov[k] = max(cov.get(k, 0), int(r["flush"]) + 1)
    p = tmp_path / "cov.json"
    p.write_text(json.dumps({"coverage": [[k[0], k[1], k[2], k[3], k[4], v + bump]
                                          for k, v in cov.items()]}))
    return str(p)


def _lane_flushes(recs):
    return [(str(r["rank"]), int(r["layer"]), int(r["b"]), int(r["g"]),
             int(r["seq"]), int(r["flush"])) for r in recs]


def _stage2a_dir(tmp_path, lane_flushes, arms=("PROD", "S1", "S3"), errors=0, name="stage2a"):
    """Write a Stage 2A reference dir with one record per (lane/flush, arm)."""
    d = tmp_path / name
    d.mkdir()
    lines = [json.dumps({"rank": str(rk), "layer": ly, "b": b, "g": g,
                         "arm": arm, "seq": sq, "flush": fl})
             for (rk, ly, b, g, sq, fl) in lane_flushes for arm in arms]
    lines += [json.dumps({"error": "collector boom"}) for _ in range(errors)]
    (d / "dual_route_rank0.jsonl").write_text("".join(s + "\n" for s in lines))
    return str(d)


def test_verdict_pass_clean(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is True and out["exact"] == 20 and out["unexplained"] == 0
    assert out["coverage_verified"] is True and out["missing"] == 0 and out["truncated"] == 0


def test_verdict_fail_without_coverage_reference(tmp_path):
    # a clean run with no coverage reference cannot be a PASS: missing lanes and
    # truncated sequences would be undetectable
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path))
    assert out["verdict"] is False and out["coverage_verified"] is False


def test_verdict_fail_on_empty_record(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 0, _ss(0, 0), b=0, g=1)]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["empty_records"] == 1


def test_coverage_reference_must_be_nonempty_and_valid(tmp_path):
    # an empty / error-only / malformed coverage reference proves no coverage and
    # must NOT set coverage_verified (else it would pass silently).
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    # empty manifest
    empty_manifest = tmp_path / "empty.json"
    empty_manifest.write_text(json.dumps({"coverage": []}))
    out = _aggregate(str(tmp_path), str(empty_manifest))
    assert out["verdict"] is False and out["coverage_verified"] is False
    # manifest missing the key / malformed rows
    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text(json.dumps({"coverage": [[1, 2, 3]], "note": "malformed"}))
    out = _aggregate(str(tmp_path), str(bad_manifest))
    assert out["coverage_verified"] is False
    # empty Stage 2A directory (no dual_route_rank*.jsonl)
    empty_dir = tmp_path / "stage2a_empty"
    empty_dir.mkdir()
    out = _aggregate(str(tmp_path), str(empty_dir))
    assert out["coverage_verified"] is False
    # error-only Stage 2A directory
    err_dir = tmp_path / "stage2a_err"
    err_dir.mkdir()
    (err_dir / "dual_route_rank0.jsonl").write_text(json.dumps({"error": "boom"}) + "\n")
    out = _aggregate(str(tmp_path), str(err_dir))
    assert out["coverage_verified"] is False


def test_verdict_fail_on_missing_lane(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10))]
    _write(tmp_path, recs)
    # manifest expects an extra (b=0,g=1) lane that was never observed
    cov = {"coverage": [["0", 8, 0, 0, 0, 1], ["0", 8, 0, 1, 0, 1]]}
    p = tmp_path / "cov.json"
    p.write_text(json.dumps(cov))
    out = _aggregate(str(tmp_path), str(p))
    assert out["verdict"] is False and out["missing"] == 1


def test_verdict_fail_on_truncated_sequence(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    # manifest expects one more flush than observed -> truncated
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs, bump=1))
    assert out["verdict"] is False and out["truncated"] == 1


def test_verdict_fail_on_ambiguous(tmp_path):
    recs = [_rec(0, 0, _ss(10, 9, unexpl=1, reasons={"ambiguous": 1},
                           fd={"pos": 5.0, "stage": "nearest", "reason": "ambiguous"}))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["unexplained"] == 1


def test_verdict_fail_on_hard(tmp_path):
    recs = [_rec(0, 0, _ss(10, 9, unexpl=1, reasons={"hard": 1},
                           fd={"pos": 5.0, "stage": "nearest", "reason": "hard"}))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["unexplained"] == 1


def test_verdict_fail_on_flush_gap_even_if_explained(tmp_path):
    # an explained (float-tie) disagreement is fine, but a missing flush is not
    recs = [_rec(0, 0, _ss(10, 10)),
            _rec(0, 2, _ss(10, 9, unexpl=0, reasons={"nearest_tie": 1},
                           fd={"pos": 2.0, "stage": "nearest", "reason": "nearest_tie"}))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["gaps"] == 1 and out["unexplained"] == 0


def test_verdict_fail_on_postrope(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10), postrope=5e-3)]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["postrope_max"] == 5e-3


def test_verdict_fail_on_probe_error(tmp_path):
    recs = [_rec(0, 0, _ss(10, 10))]
    (tmp_path / "route_equiv_rank0.jsonl").write_text(
        json.dumps({"error": "boom"}) + "\n" + json.dumps(recs[0]) + "\n")
    out = _aggregate(str(tmp_path), _manifest(tmp_path, recs))
    assert out["verdict"] is False and out["errors"] == 1


# --- reference-completeness cross-check (arm / error / sequence coverage) -----

def test_verdict_pass_with_complete_stage2a_reference(tmp_path):
    # a Stage 2A dir carrying all three arms per lane/flush verifies coverage and
    # asserts arm completeness (arms_checked True)
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _stage2a_dir(tmp_path, _lane_flushes(recs)))
    assert out["verdict"] is True and out["coverage_verified"] is True
    assert out["arms_checked"] is True and out["arms_incomplete"] == 0 and out["ref_errors"] == 0


def test_verdict_fail_on_prod_only_reference(tmp_path):
    # S1/S3 collectors silently gone: every lane/flush is "present" but arm
    # -incomplete, so a PROD-only reference must not certify coverage
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _stage2a_dir(tmp_path, _lane_flushes(recs), arms=("PROD",)))
    assert out["verdict"] is False and out["coverage_verified"] is False
    assert out["arms_checked"] is True and out["arms_incomplete"] == 2


def test_verdict_fail_on_reference_error_contamination(tmp_path):
    # valid records mixed with a collector error -> the reference is contaminated
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _stage2a_dir(tmp_path, _lane_flushes(recs), errors=1))
    assert out["verdict"] is False and out["coverage_verified"] is False and out["ref_errors"] == 1


def test_verdict_fail_on_omitted_sequence_in_reference(tmp_path):
    # the reference has seqs {0, 2} for the lane (seq 1 omitted) -> non-contiguous
    recs = [_rec(0, 0, _ss(10, 10)), _rec(2, 0, _ss(10, 10))]
    _write(tmp_path, recs)
    out = _aggregate(str(tmp_path), _stage2a_dir(tmp_path, _lane_flushes(recs)))
    assert out["verdict"] is False and out["coverage_verified"] is False and out["seq_gaps"] >= 1


def test_manifest_with_arms_asserts_completeness(tmp_path):
    # a 7-tuple manifest can declare the arms present; declaring all three
    # verifies, declaring only PROD is arm-incomplete and fails
    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"coverage": [["0", 8, 0, 0, 0, 2, ["PROD", "S1", "S3"]]]}))
    assert _aggregate(str(tmp_path), str(good))["verdict"] is True
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"coverage": [["0", 8, 0, 0, 0, 2, ["PROD"]]]}))
    out = _aggregate(str(tmp_path), str(bad))
    assert out["verdict"] is False and out["arms_incomplete"] == 2 and out["arms_checked"] is True


def test_cli_exit_code_reflects_verdict(tmp_path):
    # the process must exit 0 only on PASS and non-zero on FAIL / no records, so a
    # pipeline can gate on the exit status rather than scraping stdout
    import os
    import subprocess
    import sys

    import litgpt
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(litgpt.__file__)))
    env = {**os.environ, "PYTHONPATH": repo_root + os.pathsep + os.environ.get("PYTHONPATH", "")}

    def run(*args):
        return subprocess.run([sys.executable, "-m", "litgpt.log_kv_route_equiv", *args],
                              capture_output=True, text=True, env=env, cwd=str(tmp_path))

    recs = [_rec(0, 0, _ss(10, 10)), _rec(0, 1, _ss(10, 10))]
    _write(tmp_path, recs)
    ref = _stage2a_dir(tmp_path, _lane_flushes(recs))

    ok = run(str(tmp_path), ref)
    assert "VERDICT: PASS" in ok.stdout and ok.returncode == 0, (ok.returncode, ok.stdout)
    # no coverage reference -> FAIL -> exit 1 (even though records are clean)
    bad = run(str(tmp_path))
    assert "VERDICT: FAIL" in bad.stdout and bad.returncode == 1, (bad.returncode, bad.stdout)
    # empty output dir -> no records -> exit 1 (never a silent success)
    empty = tmp_path / "empty_out"
    empty.mkdir()
    none = run(str(empty), ref)
    assert none.returncode == 1, (none.returncode, none.stdout)
