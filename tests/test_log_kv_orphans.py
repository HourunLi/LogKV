"""Orphan planning batches lanes without changing token ownership or replay."""

from copy import deepcopy
import os
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from litgpt.log_kv_cache import LogStructuredKVCache


def _case(groups, device="cpu", dtype=torch.float32, capped=False, mixed=True, seed_stop=False):
    torch.manual_seed(71)
    shape = (2, groups, 64, 8)
    cache = LogStructuredKVCache(
        shape, shape, B=3, recent_size=4, device=device, dtype=dtype,
        semantic_clusters=True, cluster_k_max=8, allocate_second_order=False,
        semantic_seed_stop=seed_stop,
        semantic_capacity_hard_cap_mult=0.5 if capped else 0.,
        seg_gap_max=2, seg_block_level=1, semantic_flush_granularity=4,
        cos_cache=torch.ones(128, 8, device=device), sin_cache=torch.zeros(128, 8, device=device),
        rope_n_elem=8,
    )
    # Strided inputs, different live/free slots, orphan counts and seed counts.
    keys = torch.randn(2, groups, 128, 8, device=device, dtype=dtype)[:, :, ::2]
    values = torch.randn_like(keys)
    positions = torch.arange(4, 132, 2, device=device).expand(2, -1)
    host = positions.cpu().tolist()
    orphans = [[[] for _ in range(groups)] for _ in range(2)]
    direct = []
    for b in range(2):
        for g in range(groups):
            variant = (b * groups + g) % 5 if mixed else 2
            live = ([], [1, 3, 5], list(range(8)), [0], [2, 6])[variant]
            count = (3, 1, 47, 0, 31)[variant]
            if variant == 0:
                keys[b, g].zero_()  # identical keys still need distinct seeds
            for c in live:
                key = keys[b, g, c]
                cache._semantic_new_cluster(b, g, c, c % 2, key, key, positions.new_tensor(c % 2), record=False)
            orphans[b][g] = list(range(1, count + 1))
            if live:
                direct.append((b, g, live[0], (0,)))
    novelty = keys.float().square().sum(-1)
    return cache, keys, values, positions, host, orphans, novelty, direct


def _plan(case, orphans=None, jobs=None):
    cache, keys, values, positions, host, original_orphans, novelty, direct = case
    with patch.object(cache, "_semantic_new_clusters") as new, patch.object(cache, "_semantic_commit_joins") as commit:
        cache._semantic_route_orphans_fast(
            original_orphans if orphans is None else orphans, keys, values, positions, host,
            novelty, direct if jobs is None else jobs, record=True,
        )
    # New clusters open in one batched call of (b, g, cluster, first offset).
    created = [(b, g, c, host[b][i]) for call in new.call_args_list for b, g, c, i in call.args[0]]
    return created, commit.call_args.args[0]


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("seed_stop", [False, True])
def test_batched_orphans_match_independent_lanes_and_replay(device, dtype, capped, seed_stop):
    if (device == "cpu" and dtype == torch.bfloat16 and os.environ.get("TRITON_INTERPRET") == "1"
            and os.environ.get("LOGKV_TRITON_CPU") == "1"):
        # Recording and op-log replay split ladder writes differently, so some
        # carries round in Triton and some in Torch.
        pytest.xfail("the Triton interpreter truncates fp32->bf16; CUDA Triton and Torch round to nearest")
    case = _case(4, device, dtype, capped, seed_stop=seed_stop)
    cache, keys, values, positions, host, orphans, novelty, direct = case
    centroid = cache.centroid.clone()
    created, jobs = _plan(case)
    single_created, single_jobs = [], []
    for b in range(2):
        for g in range(4):
            selected = [[[] for _ in range(4)] for _ in range(2)]
            selected[b][g] = orphans[b][g]
            new, joined = _plan(case, selected, [j for j in direct if j[:2] == (b, g)])
            single_created.extend(new)
            single_jobs.extend(joined)
    assert created == single_created
    assert jobs == single_jobs
    torch.testing.assert_close(cache.centroid, centroid, atol=0, rtol=0)

    # Full routing covers every token; both replay entry points reproduce all
    # writes, including the new clusters and segment padding, on mixed lanes.
    for host_log in (False, True):
        source, replay = deepcopy(cache), deepcopy(cache)
        source.begin_op_log()
        source.route_and_flush_batch(keys, values, positions, positions_host=host, record_op_log=True)
        log, lengths = source.take_op_log()
        replay.route_and_flush_batch(
            keys, values, positions, positions_host=host, replay_op_log=log, replay_op_log_len=lengths,
            replay_op_log_host=source._last_op_log_host if host_log else None,
        )
        for name, tensor in source.named_buffers():
            torch.testing.assert_close(tensor, dict(replay.named_buffers())[name], atol=0, rtol=0)
        assert source._semantic_n_total == replay._semantic_n_total
        assert all(sum(source._semantic_n_total[b][g]) == sum(cache._semantic_n_total[b][g]) + 64
                   for b in range(2) for g in range(4))


@pytest.mark.parametrize("mixed", [False, True])
def test_orphan_planning_ops_and_host_transfers_do_not_scale_with_lanes(mixed):
    class Counter(TorchDispatchMode):
        def __init__(self):
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            return func(*args, **(kwargs or {}))

    counts = []
    for groups in (4, 16):
        case = _case(groups, mixed=mixed)
        counter = Counter()
        original_cpu = torch.Tensor.cpu
        transfers = []

        def cpu(tensor, *args, **kwargs):
            # Stop at the decision transfer: actual cluster creation below
            # still indexes each new seed's K/V before committing it.
            transfers.append(counter.n)
            return original_cpu(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "cpu", cpu), counter:
            _plan(case)
        assert len(transfers) == 1
        counts.append(transfers[0])
    assert counts[1] <= counts[0] * 1.1, counts


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("seed_stop", [False, True])
def test_one_transfer_attach_matches_two_phase_planner(device, dtype, ragged, seed_stop):
    case = _case(4, device, dtype, seed_stop=seed_stop)
    cache, keys, values, positions, host = case[:5]
    # Shuffle positions inside each row: planning must follow positions, not offsets.
    generator = torch.Generator().manual_seed(5)
    perm = torch.stack([torch.randperm(keys.size(2), generator=generator) for _ in range(2)])
    host = [[host[b][i] for i in perm[b].tolist()] for b in range(2)]
    positions = torch.tensor(host, device=device)
    counts = [37, 0] if ragged else None
    caches = []
    for one_transfer in (True, False):
        c = deepcopy(cache)
        c.begin_op_log()
        transfers = []
        original_cpu = torch.Tensor.cpu

        def cpu(tensor, *args, **kwargs):
            transfers.append(tuple(tensor.shape))
            return original_cpu(tensor, *args, **kwargs)

        with patch.object(LogStructuredKVCache, "_semantic_attach_one_transfer", one_transfer), \
             patch.object(torch.Tensor, "cpu", cpu):
            c._semantic_route_three_phase(keys, values, positions, host, record=True, token_counts=counts)
        if one_transfer:
            assert len(transfers) == 1
        caches.append((c, c.take_op_log()))
    (fast, (log, lengths)), (reference, (ref_log, ref_lengths)) = caches
    for name, tensor in fast.named_buffers():
        torch.testing.assert_close(tensor, reference.get_buffer(name), atol=0, rtol=0, msg=name)
    for name in ("_semantic_n_total", "_semantic_alive", "_semantic_p_hi_c", "_semantic_counts", "_semantic_level0_phase"):
        assert getattr(fast, name) == getattr(reference, name), name
    assert torch.equal(lengths, ref_lengths) and torch.equal(log, ref_log)


def _empty_cache(device, seed_stop, k_max=24):
    return LogStructuredKVCache(
        (1, 1, 128, 8), (1, 1, 128, 8), B=3, recent_size=4, device=device, dtype=torch.float32,
        semantic_clusters=True, cluster_k_max=k_max, allocate_second_order=False,
        semantic_seed_stop=seed_stop, seg_gap_max=2, seg_block_level=1, semantic_flush_granularity=4,
        cos_cache=torch.ones(256, 8, device=device), sin_cache=torch.zeros(256, 8, device=device),
        rope_n_elem=8,
    )


def _flush(cache, one_transfer, keys, start):
    values = torch.zeros_like(keys)
    positions = torch.arange(start, start + keys.size(2), device=keys.device).view(1, -1)
    host = positions.cpu().tolist()
    with patch.object(LogStructuredKVCache, "_semantic_attach_one_transfer", one_transfer):
        cache._semantic_route_three_phase(keys, values, positions, host, record=False)


def _live(cache):
    alive = cache._semantic_alive[0][0]
    return sorted(cache._semantic_n_total[0][0][c] for c in range(len(alive)) if alive[c])


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@pytest.mark.parametrize("one_transfer", [True, False])
def test_seed_stop_collapses_identical_cold_start(device, one_transfer):
    # 32 identical keys into an empty cache. The baseline fills every free slot
    # (24 clusters; the first holds its seed plus the 32-24 leftovers = 9), while
    # seed-stop opens exactly one cluster for all 32.
    keys = torch.ones(1, 1, 32, 8, device=device)

    baseline = _empty_cache(device, seed_stop=False)
    _flush(baseline, one_transfer, keys, 0)
    totals = _live(baseline)
    assert len(totals) == 24 and sum(totals) == 32 and max(totals) == 9

    stopped = _empty_cache(device, seed_stop=True)
    _flush(stopped, one_transfer, keys, 0)
    assert _live(stopped) == [32]


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@pytest.mark.parametrize("one_transfer", [True, False])
def test_seed_stop_second_flush_opens_one_cluster(device, one_transfer):
    # A distinct pattern arriving in a later flush opens exactly one more
    # cluster: R^2 = cluster_lambda_rel * s_h = 1, and ||B - A||^2 = 100 > 1.
    cache = _empty_cache(device, seed_stop=True)
    a = torch.zeros(1, 1, 16, 8, device=device)
    b = torch.zeros(1, 1, 16, 8, device=device)
    b[..., 0] = 10.0
    _flush(cache, one_transfer, a, 0)
    assert _live(cache) == [16]
    _flush(cache, one_transfer, b, 16)
    assert _live(cache) == [16, 16]
