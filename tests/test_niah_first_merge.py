import json
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from litgpt.beta_log_kv import make_layout, merge_blocks
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_shared import _tier
from test_beta_log_kv import entry_block
from unused import niah_surprisal as diag


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_beta_diagnostic_accepts_fused_call_and_scores_all_candidates(device):
    values = [1., 3., 7., 9., 2., 6.]
    block = list(entry_block(values, [1.] * len(values), device=device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    lengths = [4, 2]
    layout = make_layout(lengths, device)
    expected_cuts = torch.tensor([2, 1], dtype=torch.uint8, device=device)
    cache = type("Cache", (), {"token_count": 6})()
    trace = diag.FirstMergeTrace({0, 1, 4}, len(values))
    trace.layers = {cache: 0}
    trace.append = cache, {4: (0, [(0, 0, 0), (0, 0, 1)], lengths)}

    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_beta
    else:
        def shared_beta(block, cuts, mass_limit, stats, *, layout):
            return merge_blocks(block, lengths, cuts, mass_limit, stats, layout=layout)

    parent, cuts = trace.wrap_beta(shared_beta, fused=True)(block, expected_cuts, 4, None, layout=layout)
    ref_parent, ref_cuts = merge_blocks(block, lengths, expected_cuts, mass_limit=4, layout=layout)
    torch.testing.assert_close(cuts, ref_cuts)
    torch.testing.assert_close(parent[1], ref_parent[1])
    sites, scores, partners = trace.candidates[0, 0]
    assert sites.tolist() == [1] * 6
    assert partners.tolist() == [1, 0, 3, 2, 5, 4]
    assert scores[0] == scores[1] == pytest.approx(4 / (1 + 9 + 49 + 81))
    assert scores[4] == scores[5] == pytest.approx(4 / 20)
    assert trace.events[0, 0, 0]["legal_beta_cuts"] == [1]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_forced_tier_overflow_observes_live_inputs_and_preserves_cache(device):
    def cache():
        shape = (1, 1, 32, 128)
        return LogStructuredKVCache(
            shape, shape, B=128, B_prime=2, recent_size=16, semantic_flush_granularity=16,
            semantic_clusters=True, cluster_k_max=1, semantic_anchor_mode="post_rope_mean",
            device=device, dtype=torch.float32, cos_cache=torch.ones(32, 128, device=device),
            sin_cache=torch.zeros(32, 128, device=device), rope_n_elem=128, allocate_second_order=False,
            beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
            storage_bits=8, budget_mode="direct_int8", shared_tier=True)

    ref, observed = cache(), cache()
    block = list(entry_block([1., 3., 7., 11.], [1.] * 4, device=device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    lane = (0, 0, 0)
    trace = diag.FirstMergeTrace(range(4), 4)
    trace.layers = {observed: 0}
    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_tier_batch

        jobs = []
        for start in (0, 2):
            rows = tuple(x[start:start + 2] if x is not None else None for x in block)
            steps = torch.empty((2, 2), dtype=torch.int32, device=device)
            jobs.append(([lane], [2], rows, steps, False))
        shared_tier_batch(ref, jobs)
        trace.wrap_gpu_tier(shared_tier_batch)(observed, jobs)
        assert [job[3].tolist() for job in jobs] == [[[-1, 0], [-1, 1]], [[0, 1], [0, 1]]]
    else:
        _tier(ref, lane, block, [], None)
        trace.wrap_cpu_tier(_tier)(observed, lane, block, [], None)

    for name, expected in ref.named_buffers():
        torch.testing.assert_close(observed.get_buffer(name), expected, rtol=0, atol=0)
    model = SimpleNamespace(transformer=SimpleNamespace(h=[
        SimpleNamespace(attn=SimpleNamespace(kv_cache=observed, _log_kv_pending=None))
    ]))
    snapshot = trace.snapshot(model)
    assert [row["location"] for row in snapshot] == ["merged", "merged", "merged", "ladder"]
    first, second, third, last = [row["first_merge"] for row in snapshot]
    assert trace.tier_merges == {(0, 0): 2}
    assert first["site"] == second["site"] == third["site"] == "shared_tier"
    assert first["score"] == second["score"] == pytest.approx(0.2, abs=0.004)
    assert third["score"] == pytest.approx((7. - (2 * 2. + 7.) / 3) ** 2 / 19., abs=0.007)
    assert first["pair_partner"] == 1 and third["pair_partner"] is None and last is None


def test_pool_policies_report_cutoff_whole_value_and_uniform_expectation(monkeypatch):
    monkeypatch.setattr(diag, "COPY_BUDGETS", (2, 4))
    trace = diag.FirstMergeTrace({0, 1, 2, 3, 4, 5}, 6)
    cache = type("Cache", (), {"token_count": 6, "L_alloc": 3})()
    trace.layers = {cache: 0}
    trace.record(cache, 0, 0, 0, [(1, 0, 0), (1, 1, 1)], [(0, 2), (0, 2)], (2, {0: [], 1: []}))
    trace.record_tier(cache, 0, 0, [(1, 2, 2), (1, 3, 3)], [(0, 2), (0, 2)])
    snapshot = [dict(layer=0, group=0, position=i, first_merge=trace.events.get((0, 0, i))) for i in range(6)]
    needles = [dict(key=[4], value=[0, 1]), dict(key=[5], value=[2, 3])]
    report, = diag.simulate_copy_pools(trace, snapshot, needles)
    assert report["candidates_by_site"] == {"beta": 2, "shared_tier": 2}
    results = {(r["budget"], r["policy"]): r for r in report["pools"]}
    per_token = results[2, "per_token"]
    assert per_token["tied_value_tokens"] == 4
    assert per_token["kept_tied_value_tokens"] == 2
    assert per_token["expected_random_coverage"] == per_token["merged_value_coverage"] == 0.5
    assert results[4, "per_token"]["whole_values"] == [True, True]
    assert results[4, "one_per_pair"]["whole_values"] == [False, False]
    assert all(r["first_merge"]["pair_same_value"] for r in snapshot if r["first_merge"])


def fake_trace_worker(device, args, cfg, hf_dir, samples, conn):
    with conn:
        stats = diag.trace_stats(samples)
        fingerprints = {}
        for task, rows in samples.items():
            assert [ordinal for ordinal, _ in rows] == list(range(device, 4, 2))
            stats[task].update(screened=len(rows), dense_correct=len(rows), logkv_tested=len(rows))
            for ordinal, _ in rows:
                if ordinal != 2:
                    fingerprints[task, ordinal] = f"{task}-{0 if ordinal == 1 else ordinal}"
        conn.send((dict(kind="budget", checkpoint=args.checkpoint), stats, fingerprints))
        selected = conn.recv()
        conn.send([
            (key, dict(kind="failure", task=key[0], index=key[1], device=device, copy_pools=[
                dict(layer=0, group=0, merged_value_positions=[1, 2, 3], pools=[
                    dict(policy="per_token", budget=256, merged_value_coverage=1 / 3,
                         lift_over_random=4., kept_value_positions=[1])
                ])
            ])) for key in selected
        ])


def test_parallel_trace_shards_samples_and_caps_distinct_misses_globally(tmp_path, monkeypatch):
    monkeypatch.setattr(diag, "first_merge_worker", fake_trace_worker)
    monkeypatch.setattr(diag, "niah_samples", lambda *args: list(range(4)))
    args = SimpleNamespace(tasks="niah_single_2,niah_single_3", length=32768, samples=4, failures=2,
                           out=tmp_path / "trace.jsonl", checkpoint="fixed")
    diag.trace_first_merges_parallel(args, {}, "", None, [0, 1])
    budget, *failures, summary = [json.loads(line) for line in args.out.read_text().splitlines()]
    assert budget["devices"] == [0, 1]
    assert [(row["task"], row["index"], row["device"]) for row in failures] == [
        ("niah_single_2", 0, 0), ("niah_single_2", 3, 1), ("niah_single_3", 0, 0), ("niah_single_3", 3, 1)
    ]
    assert summary["tasks"]["niah_single_2"] == dict(screened=4, dense_correct=4, logkv_tested=4, traced_failures=2)
    assert summary["independent_misses"] == 4
    assert summary["coverage_bar"] == "met"


def fake_multi_node_trace_worker(device, args, node, hf_dir, samples, conn):
    with conn:
        assert not dist.is_initialized()
        task, = samples
        rows = samples[task]
        assert [ordinal for ordinal, _ in rows] == list(range(node + device, 8, 3))
        counts = dict(screened=len(rows), dense_correct=len(rows), logkv_tested=len(rows), traced_failures=0)
        conn.send((dict(kind="budget"), {task: counts}, {(task, ordinal): str(sample) for ordinal, sample in rows}))
        conn.send([(key, dict(kind="failure", task=task, index=key[1], node=node, device=device, copy_pools=[]))
                   for key in conn.recv()])


def run_trace_on_two_nodes(rank, root):
    def make_samples(task, tokenizer, length, count):
        assert rank == 0 and count == 8
        return list(range(count))

    diag.first_merge_worker = fake_multi_node_trace_worker
    diag.niah_samples = make_samples
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        devices = [0] if rank == 0 else [0, 1]
        args = SimpleNamespace(tasks="niah_single_2", length=32768, samples=None, failures=2,
                               out=root / "trace.jsonl", devices="auto", device="cuda")
        def check_devices():
            if rank == 1:
                raise ValueError("no CUDA GPUs are visible")
            return devices

        diag.visible_trace_devices = check_devices
        torch.cuda.is_available = lambda: True
        with pytest.raises(SystemExit, match="node rank 1: no CUDA GPUs are visible"):
            diag.check_trace_startup(args, None)
        diag.visible_trace_devices = lambda: devices
        devices = diag.check_trace_startup(args, None)
        diag.trace_first_merges_parallel(args, rank, "", None, devices)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_trace_uses_all_nodes_with_overlapping_local_device_ids(tmp_path):
    torch.multiprocessing.spawn(run_trace_on_two_nodes, args=(tmp_path,), nprocs=2, join=True)
    budget, *failures, summary = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert budget["devices_by_node"] == [[0], [0, 1]]
    assert [(row["index"], row["node"], row["device"]) for row in failures] == [(0, 0, 0), (1, 1, 0)]
    assert summary["tasks"]["niah_single_2"] == dict(screened=8, dense_correct=8, logkv_tested=8, traced_failures=2)


def test_trace_detects_visible_allocated_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("MA_NUM_GPUS", "8")
    monkeypatch.delenv("GPUS_PER_NODE", raising=False)
    assert diag.visible_trace_devices() == [0, 1, 2, 3]
    monkeypatch.setenv("MA_NUM_GPUS", "3")
    assert diag.visible_trace_devices() == [0, 1, 2]
    monkeypatch.setenv("GPUS_PER_NODE", "2")
    assert diag.visible_trace_devices() == [0, 1]
    monkeypatch.setenv("GPUS_PER_NODE", "4")
    with pytest.raises(ValueError, match="must be within 1..3"):
        diag.visible_trace_devices()


def test_serial_screen_only_replays_dense_correct_misses(tmp_path, monkeypatch):
    task = "niah_single_2"
    samples = [dict(index=i, outputs=["needle"]) for i in range(4)]
    monkeypatch.setattr(diag, "niah_samples", lambda *args: samples)
    monkeypatch.setattr(diag, "first_merge_budget", lambda lm, args: dict(kind="budget"))
    monkeypatch.setattr(diag, "prompt_ids", lambda sample, *args: (str(sample["index"]), [1], [(0, 1)]))
    monkeypatch.setattr(diag, "locate", lambda *args, **kwargs: ([], 0))
    monkeypatch.setattr(diag, "trace_failure", lambda lm, args, case: dict(kind="failure", task=task,
                        index=case[0].doc_id, copy_pools=[]))
    calls = []

    class LM:
        log_kv_dense_mode = True
        model = SimpleNamespace(clear_kv_cache=lambda: None, max_seq_length=10)
        tokenizer = None
        cache_budget = {}

        def _set_eval_cache(self):
            pass

        def generate_until(self, requests):
            index = requests[0].doc_id
            calls.append((self.log_kv_dense_mode, index))
            correct = (index != 0) if self.log_kv_dense_mode else (index == 1)
            return ["needle" if correct else "miss"]

    args = SimpleNamespace(tasks=task, length=8, max_new=2, samples=4, failures=1, out=tmp_path / "trace.jsonl")
    diag.trace_first_merges(LM(), None, args)
    _, failure, summary = [json.loads(line) for line in args.out.read_text().splitlines()]
    assert failure["index"] == 2
    assert calls == [(True, 0), (True, 1), (True, 2), (True, 3), (False, 1), (False, 2)]
    assert summary["coverage_bar"] == "inconclusive"
