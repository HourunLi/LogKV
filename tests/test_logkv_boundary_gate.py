"""CPU checks for crossed inputs, admission, source accounting and aggregation."""

import csv
from types import SimpleNamespace

import pytest

import logkv_boundary_gate as bg


def test_crossed_inputs_and_selection():
    docs = [(str(i), [2 * i] * bg.CUT + [2 * i + 1] * bg.CUT) for i in range(4)]
    prompts, meta = bg.crossed_inputs(docs)
    assert len(prompts) == 8
    assert prompts[1] == prompts[0][: bg.CUT] + prompts[2][bg.CUT :]
    assert prompts[3] == prompts[2][: bg.CUT] + prompts[0][bg.CUT :]
    assert meta["sequences"][5]["documents"] == [{"id": "2A", "start": 0}, {"id": "2B", "start": bg.CUT}]
    assert meta["sequences"][7]["sha256"] == bg.digest(prompts[7])
    with pytest.raises(ValueError, match="duplicate"):
        bg.crossed_inputs(docs[:3] + docs[:1])
    with pytest.raises(ValueError, match="only"):
        bg.crossed_inputs(docs[:3] + [("short", [1])])
    books = bg.select_books(list(enumerate([[1, 2], [3, 4], [1, 3], [1, 3, 3]])))
    assert [b[0] for b in books] == [0, 1, 2, 3]


def test_gate_buckets_and_excess():
    torch = pytest.importorskip("torch")
    from litgpt.log_kv_routing_diag import _gate_metrics

    # Inactive center is always closest before masking.
    semantic = torch.tensor([[[0.1, 0.4, 0], [0.5, 0.8, 0], [0.9, 1.1, 0], [2.0, 2.1, 0]]])
    (row,) = _gate_metrics(
        semantic,
        torch.tensor([[True, True, False]]),
        torch.tensor([[0, 1, 1, 1]]),
        torch.tensor([[True, True, False, False]]),
        torch.ones(1),
        0.5,
    )
    assert [row[b] for b in bg.BUCKETS] == [0.25] * 4
    assert row["threshold_band"] == row["lost_admission"] == 0.25
    assert row["semantic_admission"] == 0.75
    assert row["novel_frac"] == 0.25 and row["conditional_excess"] == 0.25 and row["mean_excess"] == 0.0625


def test_member_sse_and_ward():
    import numpy as np

    from litgpt.log_kv_r2_ladder import _distortion

    # First summary straddles the split. Member 1 belongs to a different slot.
    state = SimpleNamespace(
        masses=[3, 1],
        summaries=[
            SimpleNamespace(members=(0, 2, 3), vec_k=(3,), vec_v=(6,)),
            SimpleNamespace(members=(1,), vec_k=(5,), vec_v=(10,)),
        ],
    )
    x = np.array([[0.0], [5.0], [3.0], [6.0]])
    r = _distortion(state, dict(enumerate(range(4))), [(x, 2 * x)], boundary=2)
    assert (r["prefix_mass"], r["suffix_mass"], r["mixed_summaries"], r["mixed_mass"]) == (2, 2, 1, 3)
    assert r["prefix_k"] == r["suffix_k"] == 9
    assert r["mix_k"] == 13.5 and r["mix_v"] == 54
    assert bg.storage(dict(r, mass=4))["mix_v_share"] == 0.75


def test_crossed_report(monkeypatch, tmp_path):
    # An identical suffix costs twice as much after a switch, despite unequal baselines.
    unit, *effects = bg.contrast("suffix_k_per_token", 2.0, 12.0, 6.0, 4.0)
    assert unit == "%" and effects == pytest.approx([100.0, 100.0, 100.0])
    assert bg.contrast("conditional_excess", None, None, 0.0, 1.0) == ("delta", None, 1.0, None)
    table = {}
    for seq in range(8):
        for f in range(1, 15):
            switch = seq % 2 and f >= 8
            table[0, 0, seq, f] = {"orphan_frac": 0.5 if switch else 0.25, "sw_p50_n": 2 if switch else 1}
    monkeypatch.setattr(bg, "load", lambda root: table)
    bg.report(tmp_path)
    with (tmp_path / "crossed.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 2 * 7 * 2
    assert all(float(r["crossed"]) == (25 if r["unit"] == "pp" else 100) for r in rows)
    assert rows[0]["AA_vs_pre"] == "0.0"


def test_gate_cache_reset_and_shadow(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from test_log_kv_copy_pool import make_model

    import litgpt.log_kv_routing_diag as diag

    monkeypatch.setattr(diag, "_diag", None)
    tokens = torch.arange(64)[None] % 32
    model = make_model("cpu", 2)
    with torch.inference_mode():
        baseline = model(tokens, input_pos=torch.arange(64), input_pos_maxp1=64, lm_head_start=63)
    for name, value in {
        "LOGKV_GATE_BOUNDARY": "32",
        "LOGKV_P1_DIR": str(tmp_path),
        "LOGKV_P1_SHADOW_LAYERS": "0",
        "LOGKV_ROUTING_DIAG_DIR": str(tmp_path),
        "LOGKV_ROUTING_DIAG_NN_STRIDE": "1",
    }.items():
        monkeypatch.setenv(name, value)
    observed = make_model("cpu", 2)
    observed.load_state_dict(model.state_dict())
    with torch.inference_mode():
        for i in range(2):
            observed.reset_log_kv_cache()
            tokens[:, 32:] += i
            tokens.remainder_(32)
            logits = observed(tokens, input_pos=torch.arange(64), input_pos_maxp1=64, lm_head_start=63)
            if i == 0:
                assert torch.equal(logits, baseline)
    logs = bg.p1.smoke.table(tmp_path, "routing_diag")
    assert logs[0, 0, 0, 4]["routing_state_sha256"] == logs[0, 0, 1, 4]["routing_state_sha256"]
    shadow = bg.p1.records(tmp_path, "shadow")
    assert len(shadow) == 2 * 7 * 2 and shadow[-1]["suffix_mass"] == 24
    for row in shadow:
        bg.storage(row)


def test_parallel_collection_reorders_private_logs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)

    def fake_prefill(folder, jobs, model_args):
        ((seq, ids),) = jobs
        assert folder.name == f"gpu{seq}" and ids == [seq]
        (folder / "stage1").mkdir()
        for name, n in (("prompts", 1), ("dispatch", 540), ("shadow", 600), ("stage1/routing_diag_rank0", 4320)):
            local = ', "seq": 0' if name in ("shadow", "stage1/routing_diag_rank0") else ""
            (folder / f"{name}.jsonl").write_text(f'{{"source": {seq}{local}}}\n' * n)

    monkeypatch.setattr(bg, "prefill", fake_prefill)
    prompts = [[i] for i in range(8)]
    for i in reversed(range(8)):
        bg.worker(i, tmp_path, prompts, {})
    assert devices == list(reversed(range(8)))
    bg.merge_workers(tmp_path)
    for name in ("prompts", "dispatch", "shadow", "stage1/routing_diag_rank0"):
        rows = bg.p1.records(tmp_path, name)
        assert [r["source"] for r in rows[:: len(rows) // 8]] == list(range(8))
        if "seq" in rows[0]:
            assert all(r["source"] == r["seq"] for r in rows)


def test_failed_worker_cannot_produce_report(tmp_path):
    (tmp_path / "gpu0").mkdir()
    (tmp_path / "gpu0/prompts.jsonl").write_text("")
    with pytest.raises(ValueError, match="incomplete prompts"):
        bg.merge_workers(tmp_path)
    assert not (tmp_path / "gate_report.txt").exists()
