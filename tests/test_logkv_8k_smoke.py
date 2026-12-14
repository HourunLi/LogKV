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


@pytest.mark.parametrize("case", ["confirmed", "fallback", "empty", "cpu", "wrong_kernel"])
def test_gpu_verdict_requires_cuda_write(tmp_path, monkeypatch, case):
    def fake_gpu(folder, stop, layers, plan):
        if case == "fallback":
            return
        proof = dict(kernel="_attach_assign", device="cuda:0", k=24, valid_assignments=4)
        if case == "empty":
            proof["valid_assignments"] = 0
        elif case == "cpu":
            proof["device"] = "cpu"
        elif case == "wrong_kernel":
            proof["kernel"] = "_minimum"
        (folder / "triton_attach.json").write_text(json.dumps(proof))

    monkeypatch.setattr(smoke, "gpu", fake_gpu)
    monkeypatch.setattr(smoke, "check", lambda *args: dict(status="PASS", probe={"verdict": True}))
    monkeypatch.setattr(sys, "argv", ["logkv_8k_smoke.py", "--gpu", "--out", str(tmp_path)])
    confirmed = case == "confirmed"
    assert smoke.main() == (0 if confirmed else 1)
    summary = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert summary["probe"]["verdict"]
    assert summary["triton_attach"]["confirmed"] is confirmed
    assert summary["status"] == ("PASS" if confirmed else "FAIL")


def test_real_attach_output_once(tmp_path, monkeypatch):
    """Run on CUDA, or verify that the CPU interpreter cannot certify CUDA."""
    import os
    import torch

    interpreter = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    pytest.importorskip("triton")
    from litgpt import log_kv_route_triton as route

    path = tmp_path / "triton_attach.json"
    monkeypatch.setattr(route, "_ATTACH_PROOF", str(path))
    device = "cpu" if interpreter else "cuda"
    x = torch.zeros(1, 1, 4, 32, device=device)
    pos = torch.arange(4, device=device)[None]
    mu = torch.zeros(1, 1, 24, 32, device=device)
    alive = torch.zeros(1, 1, 24, dtype=torch.bool, device=device)
    alive[..., 3] = True
    hi = torch.zeros_like(alive, dtype=torch.long)
    scale = torch.ones(1, 1, device=device)
    for n in (0, 3, 4):
        out = route.attach_assign(x, pos, pos, torch.tensor([n], device=device),
                                  mu, alive, hi, scale, 1., 1., 1.)
        assert out.flatten().tolist() == [3] * n + [-1] * (4 - n)
        if interpreter or not n:
            assert not path.exists()
        else:
            assert json.loads(path.read_text())["valid_assignments"] == 3
