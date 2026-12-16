"""Cold-only selection, paired constraints and out-of-pair evaluation."""
import csv
import hashlib
import json
import subprocess
import sys

import pytest

import phase32 as audit
from logkv_phase2 import p1


def effect(k, v, ck=0, cv=0):
    return dict(W_k=k, W_v=v, C_k=ck, C_v=cv, P_k=5, P_v=10)


def test_joint_gate_and_lexicographic_training():
    keys = [("AB", 8, i) for i in range(6)]
    cold = {key: {"cost": i} for i, key in enumerate(keys)}
    # Every successive cutoff adds one group. The last gives the best W but fails mixed V.
    outcomes = [effect(-4, 1), effect(1, -4, 3, 3), effect(-1, -2, 1, 2),
                effect(0, 0, -1, -1), effect(0, 0), effect(-10, -10, 0, 12)]
    labels = dict(zip(keys, outcomes))
    fit = audit.fit("cost", cold, labels)
    assert fit["cutoff"] == 3
    assert (fit["candidates"], fit["joint_count"], fit["eligible"]) == (6, 5, 4)
    assert audit.evaluate(audit.choose("cost", 2, cold), labels)["status"] == "PASS"
    rejected = audit.evaluate(audit.choose("cost", 5, cold), labels)
    assert rejected["W_k"] < 0 and rejected["W_v"] < 0 and rejected["M_v"] > 0
    assert rejected["status"] == "FAIL"
    for bad in (effect(-1, 0), effect(0, -1), effect(-2, -3, 3, 0), effect(-2, -3, 0, 4)):
        cutoff = audit.fit("cost", cold, dict.fromkeys(keys, bad))["cutoff"]
        assert cutoff is None
        assert audit.choose("cost", cutoff, cold) == {}
        assert audit.evaluate({}, labels)["status"] == "OFF"


def test_ties_do_not_split_and_holdout_does_not_refit():
    a, b = ("AB", 0, 0), ("BA", 0, 0)
    labels = {a: effect(-2, -2), b: effect(3, 3)}
    assert audit.fit("cost", {a: {"cost": 1}, b: {"cost": 1}}, labels)["cutoff"] is None
    t = audit.fit("cost", {a: {"cost": 1}, b: {"cost": 2}}, labels)["cutoff"]
    assert t == 1
    mask = audit.choose("cost", t, {a: {"cost": 4}, b: {"cost": 1}})
    assert mask == {b: 1}
    assert audit.evaluate(mask, labels)["status"] == "FAIL"
    assert audit.choose("cost", t, {a: {"cost": 4}, b: {"cost": 3}}) == {}


def test_same_mask_and_random_expectation():
    labels = {(o, l, i): effect(-i, -2*i, 1+i, i) for o in audit.DIRECTIONS
              for l in p1.LAYERS for i in audit.GROUPS}
    mask = {("AB", 0, 3): 1, ("BA", 8, 1): 1, ("BA", 8, 4): 1}
    row = audit.evaluate(mask, labels)
    assert row["count"] == 3 and row["P_k"] == 15/10
    assert row["W_v"] == -16/10 and row["C_v"] == 8/10
    assert row["A_k"] == pytest.approx(1.9) and row["M_k"] == pytest.approx(.15)
    assert audit.evaluate(mask, labels, audit.SCOPES["EXCL0"], ("AB",))["status"] == "OFF"
    matched = audit.random_matched(labels, mask)
    assert matched["AB", 0, 5] == 1/8 and matched["BA", 8, 3] == 2/8
    assert ("BA", 0, 5) not in matched
    expected = audit.evaluate(matched, labels)
    assert expected["count"] == 3 and expected["W_k"] == -3*3.5/10
    assert expected["C_v"] == 3*3.5/10


def test_layer_only_baseline():
    cold = {(o, l, i): {} for o in audit.DIRECTIONS for l in p1.LAYERS for i in audit.GROUPS}
    labels = {key: effect(-1, -1) if key[1] in (8, 24) else effect(2, 3) for key in cold}
    subset = audit.fit("layers", cold, labels)["cutoff"]
    assert subset == (8, 24)
    assert audit.choose("layers", subset, cold) == audit.static_groups(labels)
    assert len(audit.static_groups(labels)) == 32


def test_cold_features():
    b = dict(prefix_k=10, prefix_v=10, suffix_k=0, suffix_v=0, prefix_k_energy=10, prefix_v_energy=20,
             suffix_k_energy=0, suffix_v_energy=0, merges={"beta": [2, 0]}, private=107)
    counts = [86]*8 + [85]*16
    g = dict(b, prefix_k=9, prefix_v=13, merges={"beta": [1, 3]}, private=100,
             counts=[171]+counts[1:23]+[0])
    x = audit.first_flush(b, g, counts)
    assert x == dict(dk=-.1, dv=.15, cost=.15, beta=2, private_loss=7, top1=85/2048, cold24=85)
    assert set(x) == set(audit.SIGNALS)


def test_cli_crossed_transfer(tmp_path):
    from test_logkv_phase26 import make_logs

    root, out = tmp_path / "phase3", tmp_path / "phase32"
    root.mkdir()
    _, _, meta = make_logs(root, "delayed")
    p1.write(root / "boundaries.json", dict(meta, phase=3))
    p1.write(root / "reference.json", [[str(i % 15) for i in range(120)] for _ in range(36)])
    # A cheap-at-f0 group changes identity between pairs. Pair 1 would pass with M=0.
    # Pair 2 has a tempting AB win and a larger BA loss. Never filter out that loss.
    delayed = p1.records(root, "delayed")
    for row in delayed:
        s, f = row["seq"], row["flush"]
        if (row["layer"], row["g"]) != ((8, 0) if s < 4 else (32, 7)):
            continue
        if f not in (0, 7, 14):
            continue
        scale = 1 if s < 4 else 10000
        value = {0: .5, 7: 1.5, 14: [3, 1, 3, 1, 2, 1, 2, 4][s]}[f] * scale
        for q in "kv":
            name = ("prefix_" if f < 8 else "suffix_") + q
            for metric in ("ideal", "realized"):
                row[q+"_"+metric] += value - row[name]
            row[name] = row[name+"_by_cluster"][0] = value
    (root / "delayed.jsonl").write_text("".join(json.dumps(r)+"\n" for r in delayed))

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    cmd = [sys.executable, "-S", audit.__file__, str(root), "--out", str(out)]
    run = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert run.stdout == (out / "phase32_report.txt").read_text()
    assert "passed 0/2" in run.stdout and "train=OFF" in run.stdout
    assert snapshot() == before

    def rows(name):
        with (out / f"phase32_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    train = {r["train"]: r for r in rows("train") if r["rule"] == "cost"}
    assert train["1"]["status"] == "PASS" and float(train["1"]["cutoff"]) == -.05
    assert float(train["1"]["W_v"]) == pytest.approx(-1/600)
    assert float(train["1"]["M_v"]) == 0 and train["2"]["status"] == "OFF"
    data = {(r["test"], r["rule"], r["scope"], r["order"], r["d"]): r for r in rows("test")}
    assert data["1", "cost", "ALL5", "mean", "6"]["status"] == "OFF"
    assert data["2", "cost", "ALL5", "AB", "6"]["status"] == "PASS"
    assert data["2", "cost", "ALL5", "BA", "6"]["status"] == "FAIL"
    for d in range(7):
        assert data["2", "cost", "ALL5", "mean", str(d)]["count"] == "2"
    assert data["2", "cost", "EXCL32", "mean", "6"]["status"] == "OFF"
    result = data["2", "cost", "ALL5", "mean", "6"]
    assert result["status"] == "FAIL" and float(result["P_k"]) == pytest.approx(.5/400)
    for rule, units in [("cost", .5), ("matched", .5/8), ("cost2", 2.5), ("G", 8.5), ("S", 2), ("R2", 8.5/4), ("static", 1)]:
        assert float(data["2", rule, "ALL5", "mean", "6"]["W_k"]) == pytest.approx(units/600)
    lanes = rows("lanes")
    assert len(lanes) == 160
    assert [(r["test"], r["order"], r["layer"], r["g"]) for r in lanes if r["use_cost"] == "1"] == [
        ("2", "AB", "32", "7"), ("2", "BA", "32", "7")]
    ranks = rows("ranks")
    assert len(ranks) == 20*len(audit.SIGNALS)
    assert all(not r["W_v"] for r in ranks if r["signal"] == "cold24")
    for forbidden in (out, root / "new"):
        fail = subprocess.run(cmd[:-1] + [str(forbidden)], text=True, capture_output=True)
        assert fail.returncode and "outside the Phase 3 input" in fail.stderr
    assert snapshot() == before and not (root / "new").exists()
    meta["sources"]["2B"]["hashes"][1] = meta["sources"]["1A"]["hashes"][0]
    with pytest.raises(ValueError, match="distinct spans"):
        audit.check_sources(meta)
