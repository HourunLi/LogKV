"""Count-only checks against an incremental two-level ladder and merged Phase 3.3 logs."""
import csv
import hashlib
import json
import subprocess
import sys

import pytest

import phase34a as audit
from logkv_phase2 import bg, p1
from test_logkv_phase33 import held_worker, phase3_reference


def trace(batches):
    # Incremental G reference, independent of the cumulative occupancy formula.
    l0, l1, shared, opened = [0]*24, [0]*24, 0, False
    rows = []
    for batch in batches:
        assert len(batch) == 24 and sum(batch) == 2048
        overflow = 0
        for c, count in enumerate(batch):
            l0[c] += count
            while l0[c] > 356:
                l0[c] -= 2
                if l1[c] == 356:
                    overflow += 1
                else:
                    l1[c] += 1
        merges = max(0, shared+overflow-8544)
        shared += overflow-merges
        rows.append(dict(counts=batch, opened=[23] if batch[23] and not opened else [],
                         levels=[sum(l0), sum(l1)], shared=shared, merges={"tier": [merges]}))
        opened |= batch[23] > 0
    return rows


def test_singletons_bypass_beta_at_transfer():
    g = audit.snapshot([1600]+[0]*23)
    before = audit.snapshot([1244]+[0]*22+[356])
    after = audit.snapshot([1244]+[0]*23, 356)
    assert (g["rows"], before["rows"], after["rows"]) == (978, 1156, 1156)
    assert (g["shared"], before["shared"], after["shared"]) == (266, 88, 444)
    assert g["beta_rows"]-178 == before["beta_rows"] == after["beta_rows"]


def test_freeze_at_actual_release_and_count_short_segments():
    # The leader ties at f0 and receives no traffic until after the boundary.
    cold, hot = [100, 100]+[88]*21+[0], [0, 2048]+[0]*22
    opened = [300]+[0]*22+[1748]
    rows = list(audit.replay(trace([cold]+[hot]*7+[opened]*2), "partial"))
    assert all(r["owner"] == 0 and r["sealed"] == 100 for r in rows)
    assert rows[7]["moved"] == 0 and rows[7]["release_f"] is None
    assert rows[8]["saved_beta_rows"] == rows[8]["gain"] == 22
    assert rows[8]["moved"] == rows[9]["moved"] == 100
    assert rows[8]["move_margin"] == 8544-rows[7]["J_shared"]-100
    # Unlocking at f8 need not open the slot. Moving a short segment later can lose rows.
    later = list(audit.replay(trace([cold]+[hot]*8+[[0, 2047]+[0]*21+[1]]), "late"))
    assert later[8]["moved"] == 0 and later[9]["release_f"] == 9
    assert later[9]["gain"] == -100
    never = list(audit.replay(trace([cold]+[hot]*14), "held"))
    assert all(r["moved"] == 0 and r["move_margin"] is None for r in never)


def test_overflow_offsets_saved_rows_and_no_forced_migration():
    hot = [0, 2048]+[0]*22
    prefix = [[1, 2026]+[1]*21+[0]]+[hot]*7
    data = trace(prefix+[[0, 1636]+[0]*21+[412], hot])
    rows = list(audit.replay(data, "hot"))
    pre, at, end = rows[-3:]
    assert pre["owner"] == 1 and pre["gain"] == 178 and pre["J_shared"] == 7469
    assert at["move_margin"] == 719 and at["moved"] == 356
    assert (at["saved_beta_rows"], at["extra_tier_merges"], at["gain"]) == (178, 99, 79)
    assert at["J_full_f"] == 8 and at["G_full_f"] is None
    assert end["G_full_f"] == 9 and end["gain"] == 0
    for row in rows:
        row.update(order="BA", B_rows=0)
    assert audit.aggregate([at], 8)["J_only"] == 1
    assert audit.aggregate([end], 8)["max_lead"] == 1
    with pytest.raises(ValueError, match="cannot fit.*f=9"):
        list(audit.replay(trace(prefix+[hot, [0, 2047]+[0]*21+[1]]), "no room"))
    data[9]["merges"]["tier"][0] += 1
    with pytest.raises(ValueError, match="tier merge mismatch"):
        list(audit.replay(data, "bad"))


def make_reference(ref, root):
    tokenizer = phase3_reference(ref)
    # The generic fixture uses dummy merge counters. Its G tier never fills.
    rows = p1.records(ref, "delayed")
    for r in rows:
        assert r["shared"] < 8544
        for key in ("tier", "tier_prefix"):
            r["merges"][key] = [0]*24
    (ref / "delayed.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    audit.phase33.prepare(ref, root, tokenizer)
    for s in range(4):
        held_worker(ref, root, s)
    bg.merge_workers(root, phase33=True)
    return tokenizer


def test_merged_cli_read_only(tmp_path):
    ref, root, out = tmp_path / "g", tmp_path / "h", tmp_path / "j"
    make_reference(ref, root)
    ref.rename(tmp_path / "offline")

    def snapshot():
        return {p: hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    cmd = [sys.executable, "-S", audit.__file__, str(root)]
    run = subprocess.run(cmd+["--out", str(out)], check=True, capture_output=True, text=True)
    assert run.stdout == (out / "phase34a_report.txt").read_text()
    assert subprocess.check_output(cmd, text=True) == run.stdout
    assert "J non-singleton Beta merges and K/V NMSE unknown" in run.stdout

    def read(name):
        with (out / f"phase34a_{name}.csv").open(encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    lanes, totals = read("lanes"), read("paired")
    assert len(lanes) == 2400 and len(totals) == 360
    assert all(r["owner"] == "0" for r in lanes)
    assert [int(r["sealed"]) for r in lanes if r["order"] == "AA" and r["layer"] == r["g"] == "0"][:3] == [
        171, 342, 356]
    assert all(int(r["moved"]) == (356 if int(r["flush"]) >= 8 else 0) for r in lanes)
    for r in totals:
        assert int(r["gain"]) == int(r["J_rows"]) - int(r["G_rows"])
        if r["layer"] == "ALL5" and r["flush"] == "14":
            assert int(r["gain"]) == 178*40 and int(r["moved"]) == 356*40
            assert r["released"] == r["more"] == "40"
    for forbidden in (out, root / "new"):
        result = subprocess.run(cmd+["--out", str(forbidden)], text=True, capture_output=True)
        assert result.returncode and "outside the Phase 3.3 input" in result.stderr
    assert snapshot() == before
    checks = p1.read(root / "phase3_checks.json")
    checks[0][1] = "changed"
    p1.write(root / "phase3_checks.json", checks)
    with pytest.raises(ValueError, match="saved G differs"):
        audit.analyze(root)
