import csv
import json
from argparse import Namespace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

import analyze_logkv_figure5 as fig5
from test_analyze_logkv_figure4 import _tiny_inputs


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    source, configs, books = _tiny_inputs(tmp_path, 3)
    configs["LogKV"]["config_overrides"]["block_size"] = 200
    monkeypatch.setitem(fig5.LENGTHS, "128k", 128)
    monkeypatch.setitem(fig5.LENGTHS, "512k", 192)
    monkeypatch.setattr(fig5.fig4, "settings", lambda _: (source, configs))
    # An earlier book is long enough for the probe but not for Figure 4.
    books.write_text(json.dumps({"text": "x0 " * 160}) + "\n" + books.read_text())
    return Namespace(checkpoint=str(tmp_path), tokenizer=str(tmp_path), books=str(books), device="cpu",
                     panel="b", layers="0,2", length="128k", documents=2, queries=8, seed=51429, identity=False)


def test_plan(capsys, monkeypatch):
    pytest.importorskip("lm_eval")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    fig5.main(["--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert (plan["length"], plan["queries"], plan["select_at"]) == (131072, 32, 524288)
    assert plan["layers"] == [0, 17, 35] and plan["config"]["log_kv_B_prime"] == 356
    assert plan["config"]["log_kv_sink_tokens"] == 16
    assert plan["config"]["config_overrides"]["rope_adjustments"]["factor"] == 4
    monkeypatch.setenv("WORLD_SIZE", "8")
    fig5.main(["--plan", "--length", "512k"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["layers"] == list(range(36)) and plan["config"]["log_kv_B_prime"] == 358
    assert len(plan["pipeline"]) == 8 and {p["series"] for p in plan["pipeline"]} == {"LogKV"}
    for flags in (["--queries", "0"], ["--queries", "1025"], ["--seed", "-1"], ["--documents", "0"]):
        with pytest.raises(SystemExit):
            fig5.main(["--plan", *flags])


def test_paired_prefill_and_identity(tmp_path, tiny):
    flags = ["--checkpoint", tiny.checkpoint, "--books", tiny.books, "--device", "cpu", "--queries", "8",
             "--layers", "all", "--documents", "2"]
    directory = tmp_path / "output"
    for control in (True, False):
        command = [*flags, "--output", str(directory)] + (["--identity"] if control else [])
        fig5.main(command)
        report = json.loads((directory / "run.json").read_text())
        assert report["length"] == 128 and len(set(report["document_sha256"])) == 2
        assert report["layers"] == [0, 1, 2] and report["identity"] is control and report["smoke"]
        for row in report["measurements"]:
            assert len(row["layers"]) == 3
            assert all((layer["changed"] == 0) == control for layer in row["layers"])
            assert all(layer["batches"] > 0 and layer["total"] > 0 for layer in row["layers"])
        with (directory / "fig5a.csv").open() as f:
            a = [r for r in csv.DictReader(f) if r["delta"]]
        with (directory / "fig5b.csv").open() as f:
            b = list(csv.DictReader(f))
        assert a and len(b) == 3 and all(row["n"] == "2" for row in b)
        assert all(float(row["delta"]) == 0 for row in a + b) == control
        if control:
            (directory / "keep.txt").write_text("keep")
            for path in directory.glob("fig5*.csv"):
                path.write_text("stale")
    assert (directory / "keep.txt").read_text() == "keep"
    for panel in "ab":
        assert (directory / f"fig5{panel}_documents.csv").read_text().startswith("document,")
    with pytest.raises(SystemExit):
        fig5.main(["--output", tiny.books])
    source, configs = fig5.fig4.settings("512k")
    tiny.length = "512k"
    longer, docs = fig5.inputs(tiny, source, {"LogKV": configs["LogKV"]}, 1)
    assert longer["document_sha256"] == report["figure4_prefix_sha256"]
    assert [fig5.token_hash(ids[:128]) for ids in docs] == report["document_sha256"]
    assert [fig5.token_hash(ids[128:136]) for ids in docs] == report["query_sha256"]
    # A different book must not replace an eligible prefix with a short continuation.
    books = tmp_path / "books.jsonl"
    books.write_text(json.dumps({"text": "x1 " * 193}) + "\n" + books.read_text())
    with pytest.raises(ValueError, match="continuation"):
        fig5.inputs(tiny, source, {"LogKV": configs["LogKV"]}, 1)


def _parallel(rank, store, report, docs, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2, timeout=timedelta(minutes=2))
    try:
        fig5.collect(report, docs, output, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_pipeline_matches_serial(tmp_path, tiny):
    source, configs = fig5.fig4.settings("128k")
    config = {"LogKV": configs["LogKV"]}
    report, docs = fig5.inputs(tiny, source, config, 1)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    fig5.collect(report, docs, serial)
    report, docs = fig5.inputs(tiny, source, config, 2)
    torch.multiprocessing.spawn(_parallel, args=(tmp_path / "store", report, docs, parallel), nprocs=2)
    for name in ("fig5a.csv", "fig5b.csv", "fig5a_documents.csv", "fig5b_documents.csv"):
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()
