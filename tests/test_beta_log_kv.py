"""Beta selection, mass-weighted compaction, lane boundaries and replay."""
from unittest.mock import patch

import pytest
import torch

from litgpt.alpha_log_kv import select_spans
from litgpt.beta_log_kv import make_layout, merge_blocks
from litgpt.log_kv_cache import _SemanticReplayUpdates
from test_alpha_log_kv import cache_for


def entry_block(values, weights, device="cpu", dtype=torch.float32):
    v = torch.tensor(values, device=device, dtype=dtype)[:, None].repeat(1, 8)
    w = torch.tensor(weights, device=device, dtype=torch.float32)
    pos = torch.arange(len(values), device=device, dtype=torch.int64)
    return (torch.ones_like(v), v, w, None, None, None, None, None,
            pos, pos.clone(), pos * w.long(), pos.clone(), torch.zeros_like(pos, dtype=torch.bool))


def test_novelty_rescues_singleton_and_handles_empty_history():
    k = torch.tensor([1., 3.]).view(1, 1, 2, 1).expand(1, 4, 2, 2)
    centers = torch.ones(1, 4, 2, 2)
    valid = torch.tensor([[[True, False]] * 4])
    args = (k, k, [[]], [[]], [[0, 1]], [[True, True]], 0, 1, 1)
    assert select_spans(*args).keep == [[0]]
    result = select_spans(*args, beta_novelty=True, centroids=centers, centroid_valid=valid)
    assert result.keep == [[1]] and result.archive == [[0]]
    result = select_spans(*args, beta_novelty=True, centroids=centers, centroid_valid=valid & False)
    assert result.keep == [[0]]


def test_top_groups_preserve_sparse_signal():
    # Span 0 is unusual in two groups; span 1 is moderately unusual in all four.
    # Top-2 should favor span 0, whereas averaging all groups would favor span 1.
    k = torch.ones(1, 4, 2, 1)
    k[:, :2, 0] = 3.
    k[:, :, 1] = 2.
    result = select_spans(k, k, [[]], [[]], [[0, 1]], [[True, True]], 0, 1, 1,
                          beta_novelty=True, centroids=torch.ones(1, 4, 1, 1),
                          centroid_valid=torch.ones(1, 4, 1, dtype=torch.bool))
    assert result.keep == [[0]]


def test_adaptive_compaction_conserves_mass_and_never_crosses_lanes():
    # Two lanes with two-entry tails; concatenating then grouping by four would
    # merge entries 4..7 across lanes and lose their independent order.
    assert make_layout([0, 6, 0, 2], "cpu").tolist() == [[0, 4, 0], [4, 2, 2], [6, 2, 3]]
    assert make_layout([], "cpu").shape == (0, 3)
    block = entry_block([10, 0, 0, 0, 7, 9, 20, 30], [1, 2, 3, 4, 1, 1, 2, 3])
    result, cuts = merge_blocks(block, [6, 2])
    assert cuts.tolist() == [1, 1, 1]
    torch.testing.assert_close(result[2], torch.tensor([1., 9., 2., 5.]))
    torch.testing.assert_close(result[1][:, 0], torch.tensor([10., 0., 8., 26.]))
    assert result[10].sum() == block[10].sum()
    for f in (0, 1):
        torch.testing.assert_close((result[f] * result[2][:, None]).sum(0),
                                   (block[f] * block[2][:, None]).sum(0))
    with patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected")):
        replay, _ = merge_blocks(block, [6, 2], cuts=cuts)
    for first, second in zip(result, replay):
        if first is not None:
            torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_beta_layout_copy_does_not_use_a_blocking_transfer():
    lengths = [0, 6, 0, 2]
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        layout = make_layout(lengths, "cuda")
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    torch.testing.assert_close(layout.cpu(), make_layout(lengths, "cpu"), rtol=0, atol=0)


def test_compaction_loss_never_exceeds_fixed_pairs():
    torch.manual_seed(83)
    block = list(entry_block([0] * 40, torch.randint(1, 10, (40,)).tolist()))
    block[0], block[1] = torch.randn(40, 7), torch.randn(40, 11)
    layout = make_layout([40], "cpu")
    _, cuts = merge_blocks(block, [40])
    for start, cut in zip(layout[:, 0].tolist(), cuts.tolist()):
        w = block[2][start:start + 4]

        def loss(split):
            result = 0.
            for x in block[:2]:
                x = x[start:start + 4]
                energy = (x.square().sum(-1) * w).sum() / w.sum()
                for part in (slice(0, split), slice(split, 4)):
                    mean = (x[part] * w[part, None]).sum(0) / w[part].sum()
                    result += ((x[part] - mean).square().sum(-1) * w[part]).sum() / energy
            return result

        assert loss(cut) <= loss(2) + 1e-5


def test_update_replay_uses_recorded_cuts_and_exact_selection():
    torch.manual_seed(29)
    cache = cache_for(beta_novelty=True, beta_adaptive_merge=True)
    updates = _SemanticReplayUpdates()
    k, v = torch.randn(2, 2, 64, 8), torch.randn(2, 2, 64, 8)
    positions = torch.arange(64).expand(2, -1)
    kwargs = dict(positions_host=positions.tolist(), span_ends=[[i % 4 == 3 for i in range(64)]] * 2)
    cache.begin_op_log()
    with cache._semantic_update_context(updates):
        cache.route_and_flush_batch(k, v, positions, record_op_log=True, **kwargs)
    actions = next(iter(updates.flushes.values()))[1]
    assert any(kind == "append_beta" and metadata[2] for kind, metadata, _ in actions)
    fields = ("level_k", "level_v", "level_w", "level_sum_wp", "level_order",
              "alpha_k_raw", "alpha_v", "alpha_pos", "alpha_valid", "centroid", "n_total")
    expected = {name: getattr(cache, name).clone() for name in fields}
    cache.reset_parameters()
    with cache._semantic_update_context(updates, replay=True), \
         patch("litgpt.alpha_log_kv.select_spans", side_effect=AssertionError("reselected span")), \
         patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected cut")):
        cache.route_and_flush_batch(k, v, positions, replay_op_log_host=(), **kwargs)
    for name, value in expected.items():
        torch.testing.assert_close(getattr(cache, name), value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_compaction_matches_reference_and_replays(dtype):
    from litgpt.log_kv_updates_triton import merge_scatter

    storage = list(entry_block([10, 0, 0, 0, 7, 9, 11, 13, 0, 0], [1, 2, 3, 4, 1, 1, 2, 3, 0, 0], "cuda", dtype))
    stage = list(entry_block([20, 30, 30, 30, 17.13], [1, 2, 3, 4, 1], "cuda"))
    # Different, non-power-of-two feature sizes; FP32 staging into BF16 storage.
    for block in (storage, stage):
        block[0] = block[0][:, :7].contiguous()
        block[1] = block[1].repeat(1, 2)[:, :11].contiguous()
    si, gi = torch.arange(8, device="cuda"), torch.arange(5, device="cuda")
    pi = torch.tensor([0, 1, 2, 3, 4, 5, 8, 9, 10, 11], device="cuda")
    vi = torch.tensor([6, 7, 12], device="cuda")
    dst, clear = torch.tensor([1, 4, 8], device="cuda"), torch.tensor([6, 7], device="cuda")
    pool = tuple(torch.cat((f[si], s[gi].to(f.dtype))) if f is not None else None for f, s in zip(storage, stage))
    expected, expected_cuts = merge_blocks(tuple(x[pi] if x is not None else None for x in pool), [6, 4])

    def run(cuts=None, prepacked=False):
        fields = tuple(x.clone() if x is not None else None for x in storage)
        kwargs = dict(beta_lengths=[6, 4], beta_cuts=cuts)
        if prepacked:
            kwargs["beta_layout"] = make_layout([6, 4], "cuda")
            with patch("litgpt.beta_log_kv.make_layout", side_effect=AssertionError("redundant layout upload")):
                result = merge_scatter(fields, stage, si, gi, pi, vi, dst, clear, **kwargs)
        else:
            result = merge_scatter(fields, stage, si, gi, pi, vi, dst, clear, **kwargs)
        for f, original, p in zip(fields, storage, pool):
            if f is not None:
                updated = original.clone()
                updated[dst] = p[vi]
                updated[clear] = 0
                torch.testing.assert_close(f, updated, rtol=0, atol=0)
        return result

    actual, cuts = run(prepacked=True)
    torch.testing.assert_close(cuts, expected_cuts)
    replay, _ = run(cuts)
    for a, b, c in zip(expected, actual, replay):
        if a is not None:
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(b, c, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_shared_beta_mass_constraint_variance_and_replay(device):
    # Force a fallback at 64, allow both uneven splits at exactly 64, then merge a two-row tail.
    values = [10, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 10, 2, 3]
    weights = [32] * 4 + [32, 16, 16, 32] + [32, 16, 16, 32] + [32, 32]
    block = list(entry_block(values, weights, device))
    block[0] = torch.ones(len(values), 128, device=device)
    block[0][:4] = torch.arange(4, device=device)[:, None]
    block.append(torch.ones((len(values), 8), device=device))
    stats = torch.zeros(2, device=device, dtype=torch.int64)
    ref, cuts = merge_blocks(block, [len(values)], mass_limit=64, cut_stats=stats)
    assert cuts.tolist() == [2, 1, 3, 1]
    assert stats.tolist() == [3, 1]
    assert ref[2].tolist() == [64, 64, 32, 64, 64, 32, 64]
    torch.testing.assert_close(ref[13][:2], torch.full_like(ref[13][:2], 258))
    with patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected cut")):
        replay, _ = merge_blocks(block, [len(values)], cuts=cuts, mass_limit=64, cut_stats=stats)
    for first, second in zip(ref, replay):
        if first is not None:
            torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert stats.tolist() == [3, 1]
    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_beta
        stats.zero_()
        # The first-order kernel takes the 13 ladder fields, without the Torch-only variance.
        out, chosen = shared_beta(block[:13], None, 64, stats)
        replay, _ = shared_beta(block[:13], chosen, 64, stats)
        assert chosen.tolist() == cuts.tolist()
        assert stats.tolist() == [3, 1]
        for first, second, third in zip(ref[:13], out, replay, strict=True):
            if first is not None:
                torch.testing.assert_close(first, second)
                torch.testing.assert_close(second, third, atol=0, rtol=0)


@pytest.mark.parametrize("index_dtype,base", [(torch.int32, 2**30), (torch.int64, 2**33)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_shared_beta_masked_metadata(device, index_dtype, base):
    # An empty half, a live half, and a two-row tail with one masked position.
    block = list(entry_block([0] * 6, [0, 0, 1, 1, 0, 2], device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    pos = torch.arange(6, dtype=index_dtype, device=device) + base
    block[8], block[9], block[10], block[11] = pos, pos, pos.long() * block[2].long(), pos
    block[12] = block[2] == 0
    layout = make_layout([6], device)
    ref, cuts = merge_blocks(block, [6], mass_limit=4, layout=layout)
    assert ref[8].tolist() == [0, base + 2, base + 5]
    assert ref[9].tolist() == [0, base + 3, base + 5]
    assert ref[10].tolist() == [0, 2 * base + 5, 2 * base + 10]
    assert ref[11].tolist() == [base, base + 2, base + 4]
    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_beta

        out, chosen = shared_beta(block, None, 4, layout=layout)
        torch.testing.assert_close(chosen, cuts)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_batched_tier_matches_ordered_reference_and_replay(monkeypatch):
    from litgpt.log_kv_cache import LogStructuredKVCache
    from litgpt.log_kv_shared import _tier
    from litgpt.log_kv_updates_triton import shared_tier_batch

    def cache():
        shape = (1, 2, 32, 32)
        return LogStructuredKVCache(shape, shape, B=128, B_prime=2, recent_size=16, semantic_flush_granularity=16,
                                    semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
                                    device="cuda", dtype=torch.float32, cos_cache=torch.ones(32, 32, device="cuda"),
                                    sin_cache=torch.zeros(32, 32, device="cuda"), rope_n_elem=32,
                                    allocate_second_order=False, alpha_exact_tokens=8, alpha_span_max_tokens=2,
                                    beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
                                    storage_bits=8, budget_mode="direct", shared_tier=True)

    monkeypatch.setenv("LOGKV_SKIP_EMPTY_SHARED_TIER", "1")
    ref, batched, replay = cache(), cache(), cache()
    assert batched._semantic_attention_plan()[0].size(-1) == 0
    jobs = []
    # Fill both groups, then force mass/age ties and insert out of age order.
    for clusters, sizes, ages in [
        ([(0, 0, 1), (0, 1, 0), (0, 0, 0)], [3, 4, 2], [8, 6, 4, 3, 1, 7, 5, 9, 2]),
        ([(0, 1, 1), (0, 0, 1)], [4, 4], [2, 6, 4, 8, 3, 7, 5, 1]),
    ]:
        block = list(entry_block(ages, [1.] * len(ages), "cuda"))
        block[0], block[1] = (x.repeat(1, 4) for x in block[:2])
        block[8] = block[9] = block[10] = torch.tensor(ages, device="cuda")
        decisions = []
        offset = 0
        for lane, n in zip(clusters, sizes):
            _tier(ref, lane, tuple(x[offset:offset+n] if x is not None else None for x in block), decisions, None)
            offset += n
        expected = torch.tensor([step for part in decisions for step in part], device="cuda", dtype=torch.int32)
        steps = torch.empty_like(expected)
        jobs.append((clusters, sizes, block, steps, expected))
    shared_tier_batch(batched, [(*job[:4], False) for job in jobs])
    for _, _, _, steps, expected in jobs:
        torch.testing.assert_close(steps, expected)
    shared_tier_batch(replay, [(*job[:4], True) for job in jobs])
    for candidate in (batched, replay):
        assert candidate._semantic_attention_plan()[0].size(-1) == candidate.K_max * candidate.B
        torch.testing.assert_close(candidate.tier_cluster, ref.tier_cluster)
        for x, y in zip(candidate._semantic_flat_level_fields(), ref._semantic_flat_level_fields()):
            if x is not None:
                torch.testing.assert_close(x, y)
