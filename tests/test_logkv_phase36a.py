"""Check B+ against an incremental ladder and a Phase 3 directory without G or model inputs."""
import csv
import hashlib
import json
import subprocess
import sys

import pytest

import phase36a as audit
from logkv_phase2 import ORDERS, p1
from test_logkv_phase33 import phase3_reference


BALANCED = [86]*8+[85]*16
HOT_LAST = [[1]*23+[2025]]+[[0]*23+[2048]]*7+[[609]+[0]*22+[1439]]+[[0]*23+[2048]]*6
IDLE_LEADER = [BALANCED]+[[0, 2048]+[0]*22]*14


def incremental(batches, owner):
    """Independent one-token updates. Direct writes and ordinary overflow compete for the same tier."""
    l0, l1 = [0]*24, [0]*24
    sent = beta = shared = merges = 0
    for batch in batches:
        for c, n in enumerate(batch):
            for _ in range(n):
                if c == owner and sent < 356:
                    sent += 1
                else:
                    l0[c] += 1
                    if l0[c] <= 356:
                        continue
                    l0[c] -= 2
                    beta += 1
                    if l1[c] < 356:
                        l1[c] += 1
                        continue
                if shared < 8544:
                    shared += 1
                else:
                    merges += 1
        yield sum(l0), sum(l1), shared, beta, merges


@pytest.mark.parametrize("batches, owner", [([BALANCED]*15, 0), (HOT_LAST, 23), (IDLE_LEADER, 0)])
def test_both_arms_against_incremental_counts(batches, owner):
    rows = list(audit.replay(batches, "fixture"))
    for arm, target in (("B", None), ("BP", owner)):
        for r, expected in zip(rows, incremental(batches, target), strict=True):
            assert r["owner"] == owner
            assert tuple(r[arm+"_"+k] for k in ("l0", "l1", "shared", "beta_rows", "tier_merges")) == expected
            assert r["gain"] == r["BP_rows"] - r["B_rows"] == r["saved_beta_rows"] - r["extra_tier_merges"]


def test_fixed_leader_and_partial_last_batch():
    rows = list(audit.replay([BALANCED]*6, "tie"))
    assert [r["direct"] for r in rows] == [86, 86, 86, 86, 12, 0]
    assert rows[0]["BP_shared"] == 86 and rows[0]["B_shared"] == 0
    assert rows[4]["sent"] == 356 and rows[4]["gain"] == 37
    # Cross the analysis boundary without changing leaders, even with a long idle period.
    rows = list(audit.replay(IDLE_LEADER[:8]+[[400, 1648]+[0]*22], "late"))
    assert rows[7]["sent"] == 86 and rows[8]["direct"] == 270 and rows[8]["owner"] == 0


def test_exact_fill_earlier_fill_and_negative_gain():
    rows = list(audit.replay(HOT_LAST, "last"))
    assert rows[8]["BP_full_f"] == 8 and rows[8]["B_full_f"] is None
    assert rows[8]["BP_shared"] == 8544 and rows[8]["extra_tier_merges"] == 0
    assert rows[8]["gain"] == 178 and rows[9]["gain"] == 0
    assert rows[9]["B_full_f"] == 9 and rows[9]["extra_tier_merges"] == 178
    idle = list(audit.replay(IDLE_LEADER, "idle"))
    assert idle[-1]["sent"] == 86 and idle[-1]["gain"] == -86
    for r in rows+idle:
        r.update(pair=2, order="AA")
    early = audit.aggregate([rows[8], idle[8]], 8)
    assert early["BP_only"] == 1 and early["earlier"] == 0
    end = audit.aggregate([rows[-1], idle[-1]], 8)
    assert end["BP_only"] == 0 and end["earlier"] == end["max_lead"] == 1
    assert end["gain"] == -86 and end["fewer"] == 1
    with pytest.raises(ValueError, match="open all 24"):
        list(audit.replay([[0, 2048]+[0]*22], "partial"))


def test_phase3_b_only_cli(tmp_path, monkeypatch):
    root, out = tmp_path / "phase3", tmp_path / "bplus"
    phase3_reference(root)
    for name in ("delayed.jsonl", "lit_model.pth", "0.txt", "1.txt", "2.txt", "3.txt"):
        (root / name).unlink()
    # The generic fixture has placeholder tier counters. B never fills in this fixture.
    rows = p1.records(root, "shadow")
    for r in rows:
        assert r["shared"] < 8544
        r["merges"]["tier"] = r["merges"]["tier_prefix"] = [0]*24
    (root / "shadow.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    cmd = [sys.executable, "-S", audit.__file__, str(root)]
    text = subprocess.check_output(cmd+["--out", str(out)], text=True)
    assert text == (out / "phase36a_report.txt").read_text() == subprocess.check_output(cmd, text=True)
    assert "K/V reconstruction errors are unknown" in text

    def read(name):
        with (out / f"phase36a_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    lanes, totals = read("lanes"), read("paired")
    assert len(lanes) == 4800 and len(totals) == 720
    assert all(r["owner"] == "0" for r in lanes)
    end = [r for r in totals if r["layer"] == "ALL5" and r["flush"] == "14"]
    assert [(r["pair"], r["order"]) for r in end] == [(p, doc) for p in ("1", "2") for doc in ORDERS]
    assert all(r["sent"] == "14240" and r["gain"] == "7120" and r["complete"] == "40" for r in end)
    for forbidden in (out, root / "inside"):
        bad = subprocess.run(cmd+["--out", str(forbidden)], capture_output=True, text=True)
        assert bad.returncode and "outside the Phase 3 input" in bad.stderr
    assert before == snapshot()

    events, prod = audit.validate_b(root)
    monkeypatch.setattr(audit, "validate_b", lambda path: (events, prod))
    target = prod[0, 0, 0, 0]
    for record, key, value, msg in (
        (target, "private", 0, "B ladder mismatch"),
        (target["merges"], "tier", [1]*24, "B ladder mismatch"),
        (events[0][15]["loads"][0], "counts", BALANCED[::-1], "prefix load mismatch"),
        (events[0][0]["loads"][0], "orphan", [0]*24, "admission counts mismatch"),
    ):
        with monkeypatch.context() as m:
            m.setitem(record, key, value)
            with pytest.raises(ValueError, match=msg):
                audit.analyze(root)
