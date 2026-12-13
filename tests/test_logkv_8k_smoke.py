"""Exercise the 8K wrapper and its independent checks on real CPU probe output."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import logkv_8k_smoke as smoke


@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path_factory.mktemp("routing_smoke")
    subprocess.run(
        [sys.executable, "logkv_8k_smoke.py", "--cpu", "--out", str(out)],
        cwd=root, check=True,
    )
    folder, = out.iterdir()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["status"] == "PASS"
    assert summary["control_logits_match"]
    assert summary["probe"]["exact"] == summary["probe"]["total"] == 24576
    assert summary["flushes"] == [3, 3]
    return folder


@pytest.mark.parametrize("fault", ["last_sequence", "last_flush", "duplicate", "no_arm"])
def test_reject_damaged_stage2a(cpu_run, tmp_path, fault):
    folder = shutil.copytree(cpu_run, tmp_path / "run")
    path = folder / "stage2a" / "dual_route_rank0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    error = "missing or extra Stage 2A arms"
    if fault == "last_sequence":
        rows = [row for row in rows if row["seq"] != 1]
    elif fault == "last_flush":
        rows = [row for row in rows if (row["seq"], row["flush"]) != (1, 2)]
    elif fault == "duplicate":
        rows.append(rows[0])
        error = "duplicate dual_route"
    else:
        for row in rows:
            del row["arm"]
        error = "missing arm"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=error):
        smoke.check(folder, [0], 2, False, True)
