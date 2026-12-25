"""Inference-only P3 ablations, including the real group-32 INT8 storage path."""
import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_shared import _tier_plan, tier_stats
from litgpt.model import GPT
from test_alpha_bplus import F, cache_for
from test_beta_log_kv import entry_block


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
P3 = dict(alpha_swap_policy="p3")


def block128(values, device):
    block = list(entry_block(values, [1] * len(values), device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    return tuple(block)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_single_cluster_orders_ragged_delayed_archives_and_updates_one_center(device):
    cache = cache_for(device, **P3, ablation="single_cluster", cluster_k_max=1, B_prime=16)
    for positions, counts in [([[9, 7, 8], [99, 99, 99]], [3, 0]), ([[2, 1, 99], [6, 4, 5]], [2, 3])]:
        pos = torch.tensor(positions, device=device)
        k = pos[:, None, :, None].float().expand(2, 2, 3, 128).contiguous()
        cache._semantic_route_three_phase(k, k, pos, positions, record=False, token_counts=counts)
    for b, expected in enumerate(([1, 2, 7, 8, 9], [4, 5, 6])):
        for g in range(2):
            assert cache._semantic_n_total[b][g] == [len(expected)]
            assert cache.level_p_lo[b, g, 0, 0, :len(expected)].tolist() == expected
            assert cache.p_hi_c[b, g, 0] == max(expected)
            assert cache.centroid[b, g, 0].tolist() == pytest.approx([sum(expected) / len(expected)] * 128)


def test_single_cluster_million_token_arrival_order_bound():
    shape = (1, 1, 1048576 + 1024, 128)
    opts = dict(F, **P3, ablation="single_cluster", cluster_k_max=1, B_prime=8592, recent_size=2048,
                alpha_exact_tokens=2048, alpha_span_max_tokens=32, semantic_flush_granularity=2048,
                dtype=torch.bfloat16, allocate_second_order=False, rope_n_elem=128,
                cos_cache=torch.ones(1, 128).expand(shape[2:]), sin_cache=torch.zeros(1, 128).expand(shape[2:]))
    cache = LogStructuredKVCache(shape, shape, **opts)
    assert cache.level_order.dtype == torch.int32 and cache.B == 8592
    with pytest.raises(ValueError, match="int32 arrival order"):
        LogStructuredKVCache(shape, shape, **(opts | {"semantic_flush_granularity": 1}))

    # One delayed token would reinsert the resident row and advance the phase twice.
    k = torch.ones(1, 1, 1, 128, dtype=torch.bfloat16)

    def archive(position):
        pos = torch.tensor([[position]])
        cache._semantic_route_three_phase(k, k, pos, pos.tolist(), record=False, token_counts=[1])

    archive(1048575)
    cache._set_semantic_level0_phase(0, 0, 0, 2**31 - 2)
    with pytest.raises(OverflowError, match="arrival order"):
        archive(1048574)
    assert cache._semantic_level0_phase[0][0][0] == 2**31 - 2
    assert cache.level_count.sum() == 1 and cache.level_p_lo[0, 0, 0, 0, 0] == 1048575


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_fixed_pairs_isolate_split_choice_and_keep_two_row_tail(device):
    # Six entries overflow level 0. The first entry is an outlier in the four-entry block.
    block = block128([10, 0, 0, 0, 7, 9, 1, 1, 1, 1], device)
    for mode, weights, sums in [("none", [1, 3, 2], [0, 6, 9]), ("fixed_pairs", [2, 2, 2], [1, 5, 9])]:
        cache = cache_for(device, **P3, ablation=mode)
        cache._semantic_append_entries_batched([(0, 0, 0)], [10], block)
        assert cache.level_w[0, 0, 0, 1, :3].tolist() == weights
        assert cache.level_sum_wp[0, 0, 0, 1, :3].tolist() == sums


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_fixed_top_merges_only_within_the_full_owner_even_with_free_space(device):
    # Three private levels of width four send 9 and 1 rows to the 16-slot shared tier.
    block = block128([0] * 96, device)
    for mode, rows, merges in [("none", [9, 1, 0, 0], 0), ("fixed_top", [4, 1, 0, 0], 5)]:
        cache = cache_for(device, **P3, ablation=mode)
        cache.tier_insertions = 0
        cache._semantic_append_entries_batched([(0, 0, 0), (0, 0, 1)], [64, 32], block)
        assert cache.semantic_cluster_stats()["tier_rows_per_cluster"][0][0] == rows
        assert tier_stats([cache]) == dict(requests=1, clusters=16, over_quota=int(not merges),
                                           insertions=10, merges=merges)
        assert cache.level_w.sum() == 96
        assert cache.level_sum_wp.sum() == sum(range(96))
        cache.reset_parameters()
        assert cache.tier_insertions == 0 and (cache.tier_cluster == -1).all()


def test_fixed_top_preserves_the_lightest_age_adjacent_rule():
    # Owner 0 has a cheaper pair. Owner 1's lightest two rows (slots 2 and 3)
    # are not adjacent by age. Its lightest adjacent pair is slots 4 and 3.
    tags = [0, 0, 1, 1, 1, 1, -1, -1]
    weights = [1, 1, 3, 2, 4, 9, 0, 0]
    ages = [0, 1, 2, 5, 4, 3, 0, 0]
    assert _tier_plan(tags, weights, ages, 1, [3], [6], quota=4) == [(4, 3)]


@pytest.mark.parametrize("length_k,width", [(32, 350), (64, 354), (128, 356), (256, 357), (512, 358), (1024, 358)])
def test_single_stage_matches_full_int8_buffers(length_k, width):
    shape = (1, 8, length_k * 1024 + 1024, 128)
    opts = dict(F, **P3, cluster_k_max=24, B_prime=width, recent_size=2048, semantic_flush_granularity=2048,
                alpha_exact_tokens=2048, alpha_span_max_tokens=32, dtype=torch.bfloat16, allocate_second_order=False,
                rope_n_elem=128, cos_cache=torch.ones(1, 128).expand(shape[2:]),
                sin_cache=torch.zeros(1, 128).expand(shape[2:]))

    def layout(mode):
        cache = LogStructuredKVCache(shape, shape, ablation=mode, **opts)
        return {name: (x.shape, x.dtype, x.untyped_storage().nbytes()) for name, x in cache.named_buffers()
                if name not in ("cos_cache", "sin_cache")}

    assert layout("single_stage") == layout("none")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_single_stage_keeps_first_split_and_forwards_oldest_summaries(device):
    cache = cache_for(device, **P3, ablation="single_stage")
    cache.tier_insertions = 0
    block = block128([10] + [0] * 61, device)

    def append(start, stop):
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)

    # Five summaries spill exactly one row. The first block splits 1|3, the trailing pair merges.
    append(0, 14)
    assert cache.level_count[0, 0, 0].tolist() == [4, 4, 1, 0]
    assert cache.level_w[0, 0, 0, 2, 0] == 1
    assert cache.level_w[0, 0, 0, 1].tolist() == [3, 2, 2, 2]
    append(14, 26)
    assert cache.level_p_lo[0, 0, 0, 1:3].tolist() == [[14, 16, 18, 20], [6, 8, 10, 12]]
    assert cache.level_p_lo[0, 0, 0, -1, :3].tolist() == [0, 1, 4]
    assert cache.level_w[0, 0, 0, -1, :3].tolist() == [1, 3, 2]

    # 29 first-stage summaries, eight private slots, 16 shared slots.
    append(26, 62)
    assert tier_stats([cache]) == dict(requests=1, clusters=16, over_quota=1, insertions=21, merges=5)
    assert cache.level_w.sum() == 62
    assert cache.level_sum_wp.sum() == sum(range(62))


@torch.inference_mode()
def test_private_recursion_precedes_shared_tier_pressure():
    # One active cluster, three private pages of four rows, 16 shared slots.
    full, single = (cache_for(**P3, ablation=mode) for mode in ("none", "single_stage"))
    full.tier_insertions = single.tier_insertions = 0
    block = block128([0] * 100, "cpu")
    start = 0
    for stop, full_counts, single_counts in [
        (20, (0, 0), (0, 0)),
        (36, (2, 0), (8, 0)),
        (60, (8, 0), (20, 4)),
        (100, (18, 2), (40, 24)),
    ]:
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        for cache, expected in ((full, full_counts), (single, single_counts)):
            cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
            stats = tier_stats([cache])
            assert (stats["insertions"], stats["merges"]) == expected
            assert cache.level_w.sum() == stop
            assert cache.level_sum_wp.sum() == sum(range(stop))
        if stop == 20:
            # Same empty top tier, but two recursively merged rows vs four first-stage rows.
            assert full.level_w[0, 0, 0, 2].tolist() == [4, 4, 0, 0]
            assert single.level_w[0, 0, 0, 2].tolist() == [2, 2, 2, 2]
        start = stop


@torch.inference_mode()
def test_ablation_prefill_decode_conservation_and_default_parity():
    torch.manual_seed(53)
    model = GPT(Config(block_size=128, n_layer=2, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                       vocab_size=41, padding_multiple=1, rotary_percentage=1.)).eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    ids = torch.randint(41, (1, 112))

    def run(**options):
        model.set_log_kv_cache(batch_size=1, prefill_block=8, second_order_scale=0., **(F | P3 | options))
        prefill = model(ids[:, :110], input_pos=torch.arange(110))
        first = model(ids[:, 110:111], input_pos=torch.tensor([110]))
        # The decoder commits two tokens at a time, holding the first outside the cache.
        for layer in model.transformer.h:
            assert layer.attn._log_kv_pending[3].item() == 110
        second = model(ids[:, 111:], input_pos=torch.tensor([111]))
        decode = torch.cat((first, second), dim=1)
        for layer in model.transformer.h:
            assert layer.attn._log_kv_pending is None
            c = layer.attn.kv_cache
            assert c.real_int8 and c.ablation == options.get("ablation", "none")
            mass = c.level_w.flatten(2).sum(-1) + c.recent_count
            positions = c.level_sum_wp.flatten(2).sum(-1) + sum(c._recent_pos_host[0][:c.recent_count])
            if c.ablation == "no_pool":
                assert not hasattr(c, "alpha_k_raw") and not c.copy_pool_tokens
            else:
                assert c.alpha_count > 0 and c.alpha_swap_policy == "p3"
                mass += c.alpha_valid.sum(-1, keepdim=True)
                positions += (c.alpha_pos * c.alpha_valid).sum(-1, keepdim=True)
            assert (mass == ids.size(1)).all()
            assert (positions == sum(range(ids.size(1)))).all()
        assert torch.isfinite(prefill).all() and torch.isfinite(decode).all()
        return prefill, decode

    baseline = run()
    run(ablation="no_pool", alpha_exact_tokens=0, alpha_score="cache", alpha_swap_policy="full", beta_novelty=False)
    run(ablation="single_cluster", cluster_k_max=1, B_prime=16)
    run(ablation="fixed_pairs")
    run(ablation="fixed_top")
    run(ablation="single_stage")
    for before, after in zip(baseline, run(ablation="none")):
        assert torch.equal(before, after)
    # As at 32K, two private levels leave no recursive compaction to disable.
    for full, single in zip(run(B_prime=6), run(B_prime=6, ablation="single_stage"), strict=True):
        assert torch.equal(full, single)


def test_ablations_require_explicit_compatible_eval_modes():
    with pytest.raises(ValueError, match="K > 1"):
        cache_for(**P3, cluster_k_max=1)
    with pytest.raises(ValueError, match="K=1"):
        cache_for(**P3, ablation="single_cluster")
    with pytest.raises(ValueError, match="no_pool"):
        cache_for(**P3, ablation="no_pool")
    with pytest.raises(ValueError, match="unknown LogKV ablation"):
        cache_for(**P3, ablation="typo")
    with pytest.raises(RuntimeError, match="evaluation-only"):
        cache_for(**P3, ablation="fixed_pairs").route_and_flush_batch(record_op_log=True)
    with pytest.raises(ValueError, match="requires the P3"):
        cache_for(ablation="single_stage")
