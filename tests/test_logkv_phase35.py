"""Phase 3 -> Pair 2 J, using distinct Pair 2 prompts and routing fingerprints."""
import csv
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

import logkv_phase35 as phase
from logkv_phase2 import ORDERS, bg, p1
from test_logkv_phase33 import phase3_reference
from test_logkv_phase34a import trace
from test_logkv_phase34b import split_worker


def write_rows(folder, name, rows):
    (folder / (name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))


def pair2_reference(ref):
    tokenizer = phase3_reference(ref)
    # Pair 1 text must never be needed to recover Pair 2.
    for i in (0, 1):
        (ref / f"{i}.txt").unlink()
    events = p1.records(ref, "dispatch")
    for s in range(4, 8):
        block = events[s*540:(s+1)*540]
        for row in block:
            row["assignment_sha256"] = "pair2-" + row["assignment_sha256"]
        write_rows(ref / f"gpu{s}", "dispatch", block)
    write_rows(ref, "dispatch", events)
    hashes = p1.read(ref / "reference.json")
    for layer in hashes:
        layer[60:] = ["pair2-"+h for h in layer[60:]]
    p1.write(ref / "reference.json", hashes)
    rows = p1.records(ref, "delayed")
    for r in rows:
        if r["seq"] >= 4:
            # The generic fixture uses dummy counters. Its G tier never fills.
            r["merges"]["tier"] = r["merges"]["tier_prefix"] = [0]*24
            r["assignment_sha256"] = "pair2-g-" + str(r["flush"])
    write_rows(ref, "delayed", rows)
    return tokenizer


def test_pair2_from_phase3_and_offline_report(tmp_path, monkeypatch, capsys):
    ref, out = tmp_path / "phase3", tmp_path / "j"
    tokenizer = pair2_reference(ref)
    old = p1.read(ref / "boundaries.json")
    before = {p: p.stat().st_mtime_ns for p in ref.rglob("*")}
    monkeypatch.setitem(sys.modules, "eval", SimpleNamespace(Tokenizer=lambda path: tokenizer))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOGKV_P1_PHASE33", "1")

    def spawn(fn, args, nprocs):
        root, prompts, cfg = args
        assert len(prompts) == nprocs == 4 and "LOGKV_P1_PHASE33" not in os.environ
        assert cfg["checkpoint_dir"] == str(ref) and cfg["log_kv_semantic_s_h_path"] == str(out / "winner.json")
        assert (root / "phase35_replay_lanes.csv").is_file()
        assert (root / "phase35_replay_paired.csv").is_file()
        assert not (root / "held.jsonl").exists()

        def simulate(s, path, inputs, model):
            assert os.environ["LOGKV_P1_J_PAIR"] == "2"
            assert os.environ["LOGKV_P1_PHASE34B"] == os.environ["LOGKV_P1_PHASE2"] == "1"
            assert bg.digest(inputs[s]) == old["sequences"][4+s]["sha256"]
            split_worker(ref, path, s, offset=4)

        with monkeypatch.context() as m:
            for flag in ("PHASE2", "PHASE34B", "J_PAIR"):
                m.setenv("LOGKV_P1_"+flag, "0")
            m.setattr(bg, "worker", simulate)
            for seq in range(4):
                fn(seq, *args)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr(sys, "argv", [phase.__file__, "run", "--gpus", "4", "--reference", str(ref), "--out", str(out)])
    phase.main()
    report = (out / "phase35_report.txt").read_text()
    assert "Phase 3.5 | Pair 2" in report and "Pair 1" not in report and report.endswith("PASS\n")
    assert capsys.readouterr().out.endswith(report)
    assert before == {p: p.stat().st_mtime_ns for p in ref.rglob("*")}
    meta = p1.read(out / "boundaries.json")
    assert meta["phase"] == 3.5 and set(meta["sources"]) == {"2A", "2B"}
    assert meta["sequences"] == [dict(old["sequences"][4+s], seq=s) for s in range(4)]
    assert all(h == ["pair2-"+str(i % 15) for i in range(60)] for h in p1.read(out / "reference.json"))
    assert all(r["assignment_sha256"].startswith("pair2-g-") for r in p1.records(out, "delayed"))
    for target in (out, ref / "inside"):
        with pytest.raises(ValueError, match="outside"):
            phase.prepare(ref, target, tokenizer)
    ref.rename(tmp_path / "offline")
    assert subprocess.check_output([sys.executable, "-S", phase.__file__, "report", str(out)], text=True) == report

    def read(name):
        with (out / f"phase35_{name}.csv").open(encoding="utf-8-sig") as fp:
            return list(csv.DictReader(fp))

    rows, contrasts = read("paired"), read("contrasts")
    assert len(read("replay_lanes")) == 2400 and len(read("replay_paired")) == 360
    assert len(rows) == 360 and len(contrasts) == 126
    assert {r["pair"] for r in rows} == {"2"} and "H_changed" not in rows[0]
    end = {r["order"]: r for r in rows if r["layer"] == "ALL5" and r["d"] == "6"}
    assert tuple(end) == ORDERS and all(row["gain"] == "7120" for row in end.values())
    mean = contrasts[-1]
    assert mean["order"] == "mean" and "W_G-H_total_v" not in mean
    assert float(mean["W_G-B_total_v"]) == pytest.approx(1/75)
    assert float(mean["W_J-G_total_v"]) == pytest.approx(-2/75)
    assert float(mean["M_J-B_total_k"]) == pytest.approx(-1/75)

    # Improving V vs G alone must not pass if the switch error still exceeds B.
    rows = p1.records(out, "split")
    for r in rows:
        if r["seq"] % 2 and r["layer"] == 8 and r["flush"] == 14:
            r["suffix_v"] = r["suffix_v_by_cluster"][0] = 2.5
            r["v_ideal"] = r["v_realized"] = 3.5
    write_rows(out, "split", rows)
    phase.report(out)
    assert (out / "phase35_report.txt").read_text().endswith("FAIL\n")
    assert float(read("contrasts")[-1]["W_J-G_total_v"]) < 0

    # The local AA log cannot be relabelled Pair 1, even with valid token hashes.
    meta["sequences"][0]["pair"] = 1
    p1.write(out / "boundaries.json", meta)
    with pytest.raises(ValueError, match="invalid boundary/order"):
        phase.report(out)


def test_no_room_stops_before_creating_output(tmp_path):
    ref, out = tmp_path / "g", tmp_path / "j"
    tokenizer = pair2_reference(ref)
    (ref / "2.txt").write_text("3")
    with pytest.raises(ValueError, match="span hash mismatch 2A"):
        phase.prepare(ref, out, tokenizer)
    (ref / "2.txt").write_text("2")
    # This owner fills the shared tier just before a delayed release at f9.
    prefix = [[1, 2026]+[1]*21+[0]]+[[0, 2048]+[0]*22]*8
    pressure = trace(prefix+[[0, 2047]+[0]*21+[1]]*6)
    rows = p1.records(ref, "delayed")
    for r in rows:
        if r["seq"] in (4, 5) and r["layer"] == r["g"] == 0:
            f = r["flush"]
            item = pressure[f]
            r.update(counts=item["counts"], levels=item["levels"], shared=item["shared"],
                     private=sum(item["levels"]), active=23+int(f >= 9))
            if f:
                r["opened"] = item["opened"]
            r["merges"]["tier"][0] = item["merges"]["tier"][0]
    write_rows(ref, "delayed", rows)
    with pytest.raises(ValueError, match="transfer cannot fit.*f=9"):
        phase.prepare(ref, out, tokenizer)
    assert not out.exists()
