"""Tiny eval.py reports in the two-stage format used by eval.sh."""

import json

import pytest

from unused import diagnose_p3_ablations as diag


def write_report(root, arm, stage="ruler", *, n=4, stamp="20261224_100000", old=False, length="128k"):
    folder = diag.locations([root])[arm][int(old)] / f"long{length}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"eval_results_{stage}_{stamp}.json"
    size = diag.LENGTHS[length]
    tasks = diag.ruler_tasks(size) if stage == "ruler" else [f"niah_turns_{length}", *diag.LB2]
    scores, counts, samples = {}, {}, {}
    for task in tasks:
        metric = str(size) if task in diag.RULER else "acc"
        values = [0.5 if arm == "A5" else 0.25] * n
        if task in diag.LB2 or task == "ruler_qa_hotpot":
            values = [i % 2 for i in range(n)]
        samples[task] = [
            dict(doc_id=i, doc_hash=f"d{i}", prompt_hash=f"p{i}", target_hash=f"t{i}", filter="none",
                 **{metric: v, "32768": -1})
            for i, v in enumerate(values)
        ]
        if arm == "A5":
            samples[task].reverse()
        counts[task] = {"effective": n}
        scores[task] = {f"{metric},none": sum(values)/n}
    cache = dict(dense_reference_window_tokens=size + diag.MARGIN, effective_B=356, levels=5,
                 persistent_cache_bytes=5000, ladder_and_pool_bytes_per_layer=[900, 900])
    tier = dict(requests=1, clusters=24, over_quota=0, over_quota_ratio=0, insertions=8600, merges=56)
    report = dict(timestamp=stamp, checkpoint_dir="Qwen3-8B-Base" if arm == "A6" else "cpt", swa_window_size=None,
                  cache_budget=cache, log_kv_ablation=diag.MODES[arm], log_kv_cluster_k_max=24,
                  log_kv_alpha_swap_policy="full" if arm == "A1" else "p3",
                  inference_metrics={"top_tier": tier} if arm in ("A4", "A5") else {},
                  results={"results": scores, "n-samples": counts, "samples": samples})
    path.write_text(json.dumps(report, indent=2))
    return path


def test_read_and_pair_full_run(tmp_path, capsys):
    for arm in diag.MODES:
        for stage in ("ruler", "long"):
            write_report(tmp_path, arm, stage, old=arm == "Full")
    assert diag.main(["--root", str(tmp_path), "--lengths", "128k", "--draws", "100", "--verbose"]) == 0
    out = capsys.readouterr().out
    assert "INCOMPLETE" not in out and "SKIP" not in out
    assert "top_tier unavailable (not zero)" in out and '"end_fill": 1.0' in out
    assert "R13" in out and "R12" in out and "niah_single_1" in out
    assert "n=32 up=32 down=0" in out and "+25.00 [+25.00,+25.00] n=4" in out
    assert "LB2 n=80/503" in out and "WARN LB2 counts" in out
    assert "Full L1 merge forced above 25632; A5 top merge forced above 76896" in out
    assert "exact_McNemar_p=1" in out


def test_historical_p3_paths_and_sink_mismatch(tmp_path):
    p3 = "ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3"
    paths = diag.locations([tmp_path])
    assert paths["Full"] == [tmp_path / f"{p3}_full", tmp_path / p3]
    for arm in ("Full", "A3"):
        old = write_report(tmp_path, arm)
        newer = write_report(tmp_path, arm, n=8, stamp="20261231_100000")
        newer.write_text(json.dumps({"log_kv_sink_tokens": 16, **json.loads(newer.read_text())}, indent=2))
        with pytest.raises(ValueError, match="log_kv_sink_tokens=0"):
            diag.inspect_report(newer, arm, "128k")
        assert diag.choose(paths[arm], arm, "128k")["ruler"].path == old


def test_selection_prefers_coverage_and_skips_incomplete(tmp_path):
    old = write_report(tmp_path, "Full", old=True)
    write_report(tmp_path, "Full", n=1, stamp="20261225_100000")
    old.with_name("incomplete.json").write_text('{"results": {')
    selected = diag.choose(diag.locations([tmp_path])["Full"], "Full", "128k")
    assert selected["ruler"].path == old
    assert "samples" not in selected["ruler"].header
    with pytest.raises(ValueError, match="window"):
        diag.inspect_report(old, "Full", "256k")


def test_pressure_is_an_end_snapshot_not_a_saturation_rate():
    counts = dict(requests=2, clusters=48, over_quota=1, insertions=9000, merges=1000)
    top = diag.pressure(counts, 356, 24, "A5")
    assert top["over_quota_ratio"] == 1/48
    assert top["end_fill"] == 8000 / (48*356)
    assert top["merge_fraction"] == 1/9
    assert top["merges_per_layer_group_request"] == 500
    with pytest.raises(ValueError, match="quota"):
        diag.pressure(counts, 356, 24, "A4")
    with pytest.raises(ValueError, match="inconsistent"):
        diag.pressure(dict(counts, merges=9999), 356, 24, "A5")
    empty = dict(counts, insertions=0, merges=0, over_quota=0)
    assert diag.pressure(empty, 356, 24, "A4")["merge_fraction"] is None


@pytest.mark.parametrize("key", ["persistent_cache_bytes", "ladder_and_pool_bytes_per_layer", "levels"])
def test_mismatched_cache_prevents_pairing(tmp_path, key):
    full, other = [diag.inspect_report(write_report(tmp_path, a), a, "128k") for a in ("Full", "A5")]
    other.header["cache_budget"][key] = 123
    with pytest.raises(ValueError, match=key):
        diag.check_pair(full, other, "A5")


def test_differences_fail_closed_on_wrong_samples(tmp_path):
    report = diag.inspect_report(write_report(tmp_path, "A4"), "A4", "128k")
    rows = diag.scores_by_doc(report, "128k")["ruler_vt"]
    with pytest.raises(ValueError, match="hashes"):
        diag.differences(rows, {**rows, 0: (("different", "p0", "t0"), 1)}, "ruler_vt")
    with pytest.raises(ValueError, match="document sets"):
        diag.differences(rows, {0: rows[0]}, "ruler_vt")
    report.scores["ruler_vt"] = 1
    with pytest.raises(ValueError, match="sample mean"):
        diag.scores_by_doc(report, "128k")


def test_bootstrap_keeps_task_weights_and_turns_documents():
    rows = {"ruler_cwe": [0], "ruler_fwe": [1, 1, 1], "niah_turns_128k": [0.5, 0.25]}
    left = {t: {i: (i, 0.5) for i, _ in enumerate(v)} for t, v in rows.items()}
    right = {t: {i: (i, s) for i, s in enumerate(v)} for t, v in rows.items()}
    stats = diag.paired_stats(left, right, "128k", 100)
    assert stats["Agg"] == (0, 0, 0, 4, 3, 1)
    assert stats["Turns"] == (-12.5, -25, 0, 2, 0, 1)
    assert "R12" not in stats


def test_no_reports_fails(tmp_path):
    assert diag.main(["--root", str(tmp_path)]) == 1


def test_swa_zero_and_missing_budget_cannot_be_p3(tmp_path):
    path = write_report(tmp_path, "Full")
    source = json.loads(path.read_text())
    path.write_text(json.dumps(dict(source, swa_window_size=0), indent=2))
    with pytest.raises(ValueError, match="attention mode"):
        diag.inspect_report(path, "Full", "128k")
    del source["cache_budget"]["effective_B"]
    path.write_text(json.dumps(source, indent=2))
    with pytest.raises(ValueError, match="cache metadata"):
        diag.inspect_report(path, "Full", "128k")


def test_small_binary_differences():
    assert diag.exact_mcnemar(4, 0) == diag.exact_mcnemar(0, 4) == 0.125
    assert diag.exact_mcnemar(0, 0) == 1
    assert diag.exact_mcnemar(24, 20) > 0.6


def test_longer_lengths_header_only(tmp_path, capsys):
    for arm in ("Full", "A4", "A5"):
        for stage in ("ruler", "long"):
            write_report(tmp_path, arm, stage, length="512k")
    assert diag.main(["--root", str(tmp_path), "--lengths", "512k", "--pairs", "--verbose"]) == 0
    out = capsys.readouterr().out
    assert "R12=" in out and "R13=" not in out
    assert "up=" not in out and "budget OK" in out


def test_default_summary_is_short_and_has_no_paths(tmp_path, capsys):
    for length in ("128k", "256k", "512k", "1m"):
        for arm in (diag.MODES if length == "128k" else ("Full", "A4", "A5")):
            for stage in ("ruler", "long"):
                write_report(tmp_path, arm, stage, length=length)
    assert diag.main(["--root", str(tmp_path), "--draws", "100"]) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) <= 15 and str(tmp_path) not in out
    assert "A5 有 4/5 项得分更高" in out and "QA McNemar p=1" in out
    assert "128K 配对" in out and "Ret +25.00" in out and "Turns 4篇 ↑4 ↓0" in out
    assert "A2/VT" in out and "Full NA" in out and "A5 0.65%/100.0%/0.0%" in out
    assert "512K 仅汇总" in out and "LB2 80/503" in out and "非100题" in out
    assert "niah_single_1" not in out


def test_summary_does_not_display_rejected_comparison(tmp_path, capsys):
    for arm in ("Full", "A4", "A5"):
        path = write_report(tmp_path, arm, length="256k")
        write_report(tmp_path, arm, "long", length="256k")
    data = json.loads(path.read_text())
    data["cache_budget"]["persistent_cache_bytes"] += 1
    path.write_text(json.dumps(data, indent=2))
    assert diag.main(["--root", str(tmp_path), "--lengths", "256k"]) == 1
    out = capsys.readouterr().out
    assert "配置或预算不符" in out and "Ret +" not in out and "Turns +25.00" in out
    assert "INCOMPLETE" in out


def test_summary_does_not_infer_wins_when_pairing_fails(tmp_path, capsys):
    for arm in diag.MODES:
        for stage in ("ruler", "long"):
            path = write_report(tmp_path, arm, stage)
            if arm == "A5" and stage == "ruler":
                report = json.loads(path.read_text())
                report["results"]["samples"]["niah_single_1"][0]["prompt_hash"] = "wrong"
                path.write_text(json.dumps(report, indent=2))
    assert diag.main(["--root", str(tmp_path), "--lengths", "128k", "--draws", "100"]) == 1
    out = capsys.readouterr().out
    assert "A5/ruler配对不全" in out and "项得分更高" not in out
    assert "Ret[" not in out and "Turns[" in out
