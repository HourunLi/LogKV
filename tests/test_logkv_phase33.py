"""Pair 1 held-slot audit, including a four-worker log replay and CPU-only report."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import logkv_phase33 as phase
from logkv_phase2 import CUT, LENGTH, ORDERS, bg, p1
from logkv_phase26 import occupancy
from test_logkv_phase26 import make_logs


def phase3_reference(ref):
    ref.mkdir()
    _, _, meta = make_logs(ref, "delayed")
    config = dict(log_kv_semantic_seed_mode="legacy", log_kv_semantic_seed_stop=False,
                  log_kv_semantic_lambda_attach=1, log_kv_cluster_lambda_rel=1,
                  log_kv_semantic_novelty_dispatch=False, log_kv_budget_mode="direct_int8",
                  log_kv_shared_tier=True, log_kv_copy_pool_tokens=1024, log_kv_B_prime=370,
                  log_kv_copy_pool_policy="per_token", log_kv_cluster_k_max=24)
    (ref / "lit_model.pth").touch()
    p1.write(ref / "boundaries.json", dict(meta, phase=3, config=config, checkpoint_dir=str(ref),
             tokenizer_dir=str(ref), arch_name="fixture", eval_prefill_chunk=LENGTH,
             config_overrides={"block_size": 33792}))
    p1.write(ref / "reference.json", [[str(i % 15) for i in range(120)] for _ in range(36)])
    # Pair 2 is not needed for tokenization.
    return SimpleNamespace(encode=lambda text, **kw: np.repeat([2*int(text), 2*int(text)+1], CUT))


def held_worker(ref, root, s):
    src, dst = ref / f"gpu{s}", root / f"gpu{s}"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("delayed.jsonl"))
    rows = p1.records(src, "delayed")
    hist = [0]*24
    for r in rows:
        counts = r["counts"]
        counts[0] += counts[23]
        counts[23] = 0
        if r["layer"] == 0 and r["g"] == 0:
            hist = [a+b for a, b in zip(hist, counts)]
            l0, l1, spill = map(sum, zip(*map(occupancy, hist)))
        r.update(levels=[l0, l1], private=l0+l1, shared=spill, active=23)
        if r["flush"] < 8:
            continue
        r.update(opened=[], assignment_sha256="held")
        if r["layer"] == 8:
            for q, err in (("k", [2, 4, 2, 4][s]), ("v", [3, 5, 3, 4][s])):
                r["suffix_"+q] = r["suffix_"+q+"_by_cluster"][0] = err
                r[q+"_ideal"] = r[q+"_realized"] = 1+err
    (dst / "held.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


def test_four_worker_run_and_offline_report(tmp_path, monkeypatch, capsys):
    ref, root = tmp_path / "phase3", tmp_path / "h"
    tokenizer = phase3_reference(ref)

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in ref.rglob("*") if p.is_file()}

    before = snapshot()
    monkeypatch.setitem(sys.modules, "eval", SimpleNamespace(Tokenizer=lambda path: tokenizer))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOGKV_P1_PHASE3", "1")
    monkeypatch.setenv("LOGKV_P1_PHASE26", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")

    def spawn(fn, args, nprocs):
        import os

        assert "LOGKV_P1_PHASE3" not in os.environ and "LOGKV_P1_PHASE26" not in os.environ
        folder, prompts, model = args
        assert folder == root and len(prompts) == nprocs == 4
        assert model["checkpoint_dir"] == str(ref) and model["log_kv_cluster_k_max"] == 24
        assert model["log_kv_semantic_s_h_path"] == str(root / "winner.json")
        assert model["eval_prefill_chunk"] == LENGTH

        def simulate(s, path, inputs, cfg):
            assert os.environ["LOGKV_P1_PHASE33"] == os.environ["LOGKV_P1_PHASE2"] == "1"
            assert bg.digest(inputs[s]) == p1.read(ref / "boundaries.json")["sequences"][s]["sha256"]
            held_worker(ref, path, s)

        with monkeypatch.context() as m:
            m.setenv("LOGKV_P1_PHASE33", "0")
            m.setenv("LOGKV_P1_PHASE2", "0")
            m.setattr(bg, "worker", simulate)
            for s in range(nprocs):
                fn(s, *args)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr(sys, "argv", [phase.__file__, "run", "--gpus", "4", "--reference", str(ref), "--out", str(root)])
    phase.main()
    report = (root / "phase33_report.txt").read_text()
    assert capsys.readouterr().out.endswith(report)
    assert snapshot() == before and "H/G prefix matched" in report
    with pytest.raises(ValueError, match="new directory"):
        phase.prepare(ref, root, tokenizer)
    with pytest.raises(ValueError, match="outside"):
        phase.prepare(ref, ref / "new", tokenizer)
    ref.rename(tmp_path / "offline")
    run = subprocess.run([sys.executable, "-S", phase.__file__, "report", str(root)],
                         text=True, capture_output=True, check=True)
    assert run.stdout == report

    def read(name):
        with (root / f"phase33_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    rows = read("paired")
    assert len(rows) == 4*15*6
    assert all(r["B_cache_bytes"] == r["G_cache_bytes"] == r["H_cache_bytes"] for r in rows)
    assert all(r["H_load24"] == r["H_active24"] == "0" for r in rows)
    assert all(float(r["G-H_total_v"]) == 0 and not r["G-H_suffix_v"] for r in rows if int(r["d"]) < 0)
    last = {r["order"]: r for r in rows if r["layer"] == "ALL5" and r["d"] == "6"}
    assert tuple(last) == ORDERS and all(r["G_active24"] == "40" for r in last.values())
    assert float(last["AB"]["H-B_total_k"]) == pytest.approx(2/75)
    assert float(last["AB"]["G-H_total_k"]) == pytest.approx(-1/75)
    assert float(last["AB"]["G-B_total_k"]) == pytest.approx(1/75)
    assert float(last["AB"]["G-H_suffix_k"]) == pytest.approx(-1/25)
    contrasts = read("contrasts")
    assert len(contrasts) == 7*6*3
    end = {r["order"]: r for r in contrasts if r["d"] == "6" and r["layer"] == "ALL5"}
    assert float(end["mean"]["switch_gain_total_k"]) == pytest.approx(1/75)
    assert float(end["mean"]["W_G-H_total_v"]) == pytest.approx(-1.5/75)
    assert float(end["mean"]["C_G-H_total_v"]) == pytest.approx(-1/75)
    assert float(end["mean"]["M_G-H_total_v"]) == pytest.approx(-1.25/75)
    assert float(end["mean"]["switch_gain_total_v"]) == pytest.approx(.5/75)
    assert float(end["AB"]["switch_gain_total_v"]) == pytest.approx(1/75)
    assert float(end["BA"]["switch_gain_total_v"]) == 0

    # Reject divergent production, altered stored G, mismatched pre-release H, or leaked slot 24.
    data = phase.validate(root)
    _, prod, delayed, held = data
    monkeypatch.setattr(phase.phase3, "validate", lambda *a, **kw: data[:3])
    monkeypatch.setattr(phase.phase3, "policy_rows", lambda *a: held)
    for table, f, field, value, error in (
        (prod, 14, "copies", 0, "B ladder differs"),
        (delayed, 9, "changed", 0, "saved G differs"),
        (held, 7, "assignment_sha256", "different", "H/G prefix mismatch"),
        (held, 8, "active", 24, "H used slot 24"),
    ):
        with monkeypatch.context() as m:
            m.setitem(table[0, 8, 0, f], field, value)
            with pytest.raises(ValueError, match=error):
                phase.validate(root)
    held[1, 8, 0, 13]["levels"][0] += 1
    with pytest.raises(ValueError, match="tier replay mismatch H"):
        list(phase.paired(*data, 1, 8))
