"""Inference-only P3 ablations, including the real group-32 INT8 storage path."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_int8 import encode, ladder_rows
from litgpt.log_kv_phase2 import MergeCounts
from litgpt.log_kv_shared import _tier_plan, tier_stats
from litgpt.model import GPT
from test_alpha_bplus import F, cache_for
from test_beta_log_kv import entry_block


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
P3 = dict(alpha_swap_policy="p3")
DEFERRED = ("deferred_flat", "deferred_hierarchical")
SHARED_FIRST = "dh_shared_first_capped_log"
EXACT_FIRST = "dh_exact_first_capped_log"
CAPPED = (SHARED_FIRST, EXACT_FIRST)
EXACT_SOFT = "dh_exact_first_soft_log"
EXACT_STANDARD = "dh_exact_first"
EXACT_DEMAND = "dh_exact_first_on_demand"
EXACT_ALL = "dh_exact_first_all_on_demand"
EXACT_ALL_READS = (EXACT_ALL + "_soft_log", EXACT_ALL + "_capped_log")
BORROWED_READS = (*CAPPED, EXACT_SOFT, EXACT_STANDARD, *EXACT_ALL_READS)
FLAT = ("deferred_flat", "single_stage", "on_demand_flat")
MASS_READS = ("large_no_log", "large_mask", "soft_log")
LADDER_FIELDS = ("tier_cluster", "level_count", "level_w", "level_p_lo", "level_p_hi", "level_sum_wp",
                 "level_order", "pad_mask", "level_k", "level_v", "level_k_scale", "level_v_scale")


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
def test_single_stage_matches_full_int8_buffers(length_k, width, monkeypatch):
    monkeypatch.delenv("LOGKV_COMPACT_RECENT", raising=False)
    shape = (1, 8, length_k * 1024 + 1024, 128)
    opts = dict(F, **P3, cluster_k_max=24, B_prime=width, recent_size=2048, semantic_flush_granularity=2048,
                alpha_exact_tokens=2048, alpha_span_max_tokens=32, dtype=torch.bfloat16, allocate_second_order=False,
                rope_n_elem=128, cos_cache=torch.ones(1, 128).expand(shape[2:]),
                sin_cache=torch.zeros(1, 128).expand(shape[2:]))

    def layout(mode):
        cache = LogStructuredKVCache(shape, shape, ablation=mode, **opts)
        return {name: (x.shape, x.dtype, x.untyped_storage().nbytes()) for name, x in cache.named_buffers()
                if name not in ("cos_cache", "sin_cache")}

    full = layout("none")
    assert layout("single_stage") == full
    if length_k == 128:
        page_shape = full["level_count"][0]
        for mode in (*DEFERRED, SHARED_FIRST, EXACT_FIRST, EXACT_DEMAND, EXACT_ALL):
            assert layout(mode) == full | {"level_page_offsets": (page_shape, torch.int32, page_shape.numel() * 4)}
    if length_k in (64, 128, 256):
        baseline = layout(EXACT_ALL)
        monkeypatch.setattr(LogStructuredKVCache, "_route_overlap", False)
        monkeypatch.setenv("LOGKV_COMPACT_RECENT", "1")
        compact = layout(EXACT_ALL)
        for name in ("recent_k", "recent_k_raw", "recent_v", "recent_pos"):
            _, dtype, size = baseline[name]
            expected = (1, 2048) if name == "recent_pos" else (1, 8, 2048, 128)
            baseline[name] = (torch.Size(expected), dtype, size // 2)
        assert compact == baseline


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


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_on_demand_flat_128k_surplus_late_reinsert_and_first_spill(device):
    shape = (1, 1, 131072 + 1024, 128)
    opts = dict(F, **P3, ablation="on_demand_flat", cluster_k_max=24, B_prime=356, recent_size=2048,
                semantic_flush_granularity=2048, alpha_exact_tokens=2048, alpha_span_max_tokens=32,
                allocate_second_order=False, dtype=torch.bfloat16, rope_n_elem=128,
                cos_cache=torch.ones(1, 128, device=device).expand(shape[2:]),
                sin_cache=torch.zeros(1, 128, device=device).expand(shape[2:]))
    cache = LogStructuredKVCache(shape, shape, device=device, **opts)
    assert cache.L_alloc == 5
    cache.tier_insertions = 0

    def archive(positions, summaries, exact, spilled=0):
        # Equal K/V forces symmetric splits. Exercise the normal seed and Gamma reinsert paths.
        n = len(positions)
        pos = torch.tensor([positions], device=device)
        kv = torch.full((1, 1, n, 128), 127, device=device, dtype=torch.bfloat16)
        with cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(np.zeros((1, 1, n), dtype=np.int8), np.arange(n)[None], np.array([n]),
                                          kv, kv, pos, [positions], record=False)
        idx, _, _, valid = cache._semantic_mid_attention_plan()
        weights = cache.level_w.flatten(2).gather(2, idx)[valid]
        assert weights.tolist() == [2] * summaries + [1] * exact
        assert cache.tier_insertions == spilled
        assert cache.level_w.sum() == summaries * 2 + exact

    archive(range(1424), 0, 1424)
    archive(range(1424, 2136), 712, 712)
    # Exactly 96 oldest unmerged entries become 48 summaries, leaving 664 unmerged.
    archive([*range(2136, 2150), *range(2151, 2185)], 760, 664)
    archive([2150], 761, 663)
    idx, _, _, valid = cache._semantic_mid_attention_plan()
    pos = cache.level_p_lo.flatten(2).gather(2, idx)[valid]
    assert pos.tolist() == [*range(0, 1522, 2), *range(1522, 2185)]
    archive(range(2185, 2492), 1068, 356)
    archive([2492], 1069, 355, spilled=1)
    assert cache.level_p_lo[0, 0, 0, -1, 0] == 0
    assert cache.level_sum_wp.sum() == sum(range(2493))


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_on_demand_flat_preserves_asymmetric_summaries_and_resets(device):
    cache = cache_for(device, **P3, ablation="on_demand_flat", cluster_k_max=2)
    cache.tier_insertions = 0
    block = block128([10] + [0] * 63, device)
    for start, stop in [(0, 18), (18, 19), (19, 28), (28, 29), (29, 64)]:
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
        assert cache.level_w.sum() == stop
        assert cache.level_sum_wp.sum() == sum(range(stop))
        if stop <= 29:
            # A 1|3 split still counts as two immutable summaries, even on the next odd overflow.
            idx, _, _, valid = cache._semantic_mid_attention_plan()
            weights = cache.level_w.flatten(2).gather(2, idx)[valid]
            assert weights[:3].tolist() == [1, 3, 1 if stop == 18 else 2]
            assert cache.tier_insertions == int(stop == 29)
    assert tier_stats([cache])["merges"] == 10
    cache.reset_parameters()
    cache._semantic_append_entries_batched([(0, 0, 0)], [16], tuple(x[:16] if x is not None else None for x in block))
    assert (cache.level_w[0, 0, 0, :-1] == 1).all() and cache.tier_insertions == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [4, 12, 28])
@torch.inference_mode()
def test_on_demand_full_fifo_matches_single_stage(device, width):
    fast, ref = (cache_for(device, **P3, ablation=mode, cluster_k_max=2, B_prime=width)
                 for mode in ("on_demand_flat", "single_stage"))
    for cache in (fast, ref):
        cache.tier_insertions = 0
        cache._phase2_merges = MergeCounts(cache, boundary=16)
    # One burst fills both ladders identically. At B=4 the next carries are 1, B, B+1,
    # then 2 into a full tier. Larger widths exercise one or zero upper pages.
    sizes = [(2 * fast.L_alloc - 3) * width, 2, 8, 10, 4]
    block = block128(range(sum(sizes)), device)
    block[0].normal_(generator=torch.Generator(device=device).manual_seed(53))
    start = 0
    for n in sizes:
        rows = tuple(x[start:start + n] if x is not None else None for x in block)
        with patch("litgpt.log_kv_shared.ladder_rows", wraps=ladder_rows) as read:
            fast._semantic_append_entries_batched([(0, 0, 0)], [n], rows)
        if n == 2 and fast.L_alloc > 2:
            # Decode L0 and a single outgoing summary, never the surviving FIFO rows.
            assert sum(call.args[2].numel() for call in read.call_args_list) == width + 1
        ref._semantic_append_entries_batched([(0, 0, 0)], [n], rows)
        for name in LADDER_FIELDS:
            assert torch.equal(getattr(fast, name), getattr(ref, name)), name
        assert fast.tier_insertions == ref.tier_insertions
        start += n
    assert fast._phase2_merges.finish(fast) == ref._phase2_merges.finish(ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", DEFERRED)
@torch.inference_mode()
def test_deferred_compacts_oldest_full_pages_only_under_pressure(device, mode):
    cache = cache_for(device, **P3, ablation=mode, cluster_k_max=2)
    assert cache.real_int8 and (cache.L_alloc - 1, cache.B) == (4, 4)
    cache.tier_insertions = 0
    block = block128([10] + [0] * 63, device)
    start = 0

    def check_offsets():
        offsets = cache._semantic_page_offsets()
        assert offsets.dtype == torch.int32 and offsets.device == cache.level_w.device
        starts = np.arange(cache.L_alloc) * cache.B + offsets.cpu().numpy()
        assert np.array_equal(starts, cache._deferred_pages * cache.B)

    def append(stop):
        nonlocal start
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
        assert cache.level_w.sum() == stop
        assert cache.level_sum_wp.sum() == sum(range(stop))
        check_offsets()
        start = stop

    # Page mass in units of B, oldest first. A Beta 1|3 cut is still a depth-1 summary.
    pages = [(1, 1, 1, 1), (2, 1, 1, 1), (2, 2, 1, 1), (2, 2, 2, 1)]
    if mode == "deferred_hierarchical":
        pages += [(4, 2, 1, 1), (4, 2, 2, 1), (4, 4, 1, 1), (4, 4, 2, 1),
                  (8, 2, 1, 1), (8, 2, 2, 1), (8, 4, 1, 1), (8, 4, 2, 1)]
    private = cache.level_w[0, 0, 0, :-1]
    for n, expected in enumerate(pages, 4):
        append(n * 4)
        assert not cache._shared_tier_started and cache.tier_insertions == 0
        order = cache._deferred_pages[0, 0, 0, :-1].tolist()
        assert private.sum(-1)[order].tolist()[::-1] == [4 * x for x in expected]
        assert cache.level_p_lo[0, 0, 0, order[0]].tolist() == list(range(start - 4, start))
        if n == 4:
            assert (private == 1).all()
            # A stays in its original slot. Merging A+B frees B and leaves C,D in place.
            d, c, b, a = order
            assert a == 0
            append(17)
            assert cache._deferred_pages[0, 0, 0].tolist() == [b, d, c, a, 4]
            assert private[a].tolist() == [1, 3, 2, 2]
            assert cache.level_p_lo[0, 0, 0, [c, d]].flatten().tolist() == list(range(8, 16))
            idx, _, _, valid = cache._semantic_mid_attention_plan()
            positions = cache.level_p_lo.flatten(2).gather(2, idx)
            assert positions[valid].tolist() == [0, 1, 4, 6, *range(8, 17)]
            entries = cache._semantic_collect_entries(0, 0, 0)
            assert sum(row[2] for row in entries) == 17
            assert torch.stack([row[8] for row in entries]).tolist() == positions[valid].tolist()
    append(start + 4)
    if mode == "deferred_flat":
        assert cache.tier_insertions == 2
        assert cache.level_w[0, 0, 0, -1, :2].tolist() == [1, 3]
        order = cache._deferred_pages[0, 0, 0, :-1].tolist()
        assert private.sum(-1)[order].tolist() == [4, 8, 8, 8]
    else:
        assert cache._deferred_pages[0, 0, 0, :-1].tolist() == [order[-1], *order[:-1]]
        assert cache.tier_insertions == 4
        assert cache.level_w[0, 0, 0, -1].sum() == 32
    cache.reset_parameters()
    assert (cache._deferred_pages == np.arange(cache.L_alloc)).all()
    check_offsets()
    start = 0
    append(16)
    assert (private == 1).all() and not cache._shared_tier_started


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_deferred_hierarchical_partial_page_and_first_spill(device):
    shape = (1, 1, 16384, 128)
    opts = dict(F, **P3, ablation="deferred_hierarchical", cluster_k_max=2, B_prime=500,
                recent_size=2048, semantic_flush_granularity=2048, allocate_second_order=False)
    cache = LogStructuredKVCache(shape, shape, device=device, dtype=torch.float32, **opts, rope_n_elem=128,
                                 cos_cache=torch.ones(1, 128, device=device).expand(shape[2:]),
                                 sin_cache=torch.zeros(1, 128, device=device).expand(shape[2:]))
    cache.tier_insertions = 0

    def archive(positions):
        pos = torch.tensor([positions], device=device)
        kv = torch.ones(1, 1, len(positions), 128, device=device)
        # Force this entire flush into one cluster, including its first seed.
        n = len(positions)
        with cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(np.zeros((1, 1, n), dtype=np.int8), np.arange(n)[None], np.array([n]),
                                          kv, kv, pos, [positions], record=False)

    pages = cache.level_w[0, 0, 0]
    archive(range(2000))
    assert (pages[:-1] == 1).all()
    # Gamma returns token 4000 late, after a 2048-row burst has opened a 48-row page.
    archive([*range(2000, 4000), *range(4001, 4049)])
    order = cache._deferred_pages[0, 0, 0].tolist()
    assert pages.sum(-1)[order].tolist() == [48, 1000, 1000, 2000, 0]
    assert cache.level_count[0, 0, 0].tolist() == [48, 500, 500, 500, 0]
    assert order[0] != 0
    assert cache.level_p_lo[0, 0, 0, order[0], :48].tolist() == list(range(4001, 4049))
    archive([4000, *range(4049, 4500)])
    assert cache.level_p_lo[0, 0, 0, order[0]].tolist() == list(range(4000, 4500))
    archive(range(4500, 6500))
    archive(range(6500, 7500))
    order = cache._deferred_pages[0, 0, 0].tolist()
    assert pages.sum(-1)[order].tolist() == [500, 1000, 2000, 4000, 0]
    assert not cache._shared_tier_started and cache.tier_insertions == 0
    archive([7500])
    assert cache.tier_insertions == 500 and pages[-1].sum() == 4000
    assert cache.level_sum_wp[0, 0, 0, -1].sum() == sum(range(4000))
    assert cache.level_w.sum() == 7501 and cache.level_sum_wp.sum() == sum(range(7501))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,no_log", [
    *((mode, True) for mode in (*FLAT, EXACT_STANDARD, EXACT_DEMAND, EXACT_ALL)),
    *((mode, False) for mode in (*MASS_READS, *BORROWED_READS)),
])
@torch.inference_mode()
def test_read_ablations_preserve_writes(device, mode, no_log):
    if no_log:
        reference = mode
    elif mode in CAPPED:
        reference = mode + "_tau3"
    elif mode in (EXACT_SOFT, EXACT_STANDARD):
        reference = EXACT_FIRST
    elif mode in EXACT_ALL_READS:
        reference = EXACT_ALL
    else:
        reference = "none"
    ref = cache_for(device, **P3, ablation=reference, cluster_k_max=2)
    combo = cache_for(device, **P3, ablation=mode, no_log=no_log, cluster_k_max=2)
    assert not ref.no_log and combo.no_log == no_log and combo.ablation == mode
    borrowed = mode in (*BORROWED_READS, EXACT_DEMAND, EXACT_ALL)
    stops = (17, 21, 25, 29, 37, 45, 128) if borrowed else (17, 28, 48)
    if mode == EXACT_DEMAND:
        stops = (24, 40, 41, 43, 45, 128)
    elif reference == EXACT_ALL:
        stops = (24, 25, 41, 45, 61, 109, 157, 189, 252, 253)
    block = block128(range(stops[-1]), device)
    start = 0
    # First private overflow, saturated summary queue, then shared-tier merges.
    for stop in stops:
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        for cache in (ref, combo):
            cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
        for name in LADDER_FIELDS:
            assert torch.equal(getattr(ref, name), getattr(combo, name)), name
        if borrowed:
            assert ref._deferred_depths == combo._deferred_depths
            assert ref._on_demand_summaries == combo._on_demand_summaries
            old, new = (c._borrowed_pages.get((0, 0)) for c in (ref, combo))
            assert old == new and list(old or {}) == list(new or {})
        if borrowed or mode == "deferred_flat":
            assert np.array_equal(ref._deferred_pages, combo._deferred_pages)
        if mode == "deferred_flat":
            assert combo._semantic_page_offsets().any()
        start = stop
    assert combo.level_w.max() > 1 and combo.level_w.sum() == stops[-1]
    if mode in CAPPED:
        assert (ref.large_log_mass, combo.large_log_mass) == (3, 4)
    if no_log:
        assert (ref.log_scale, combo.log_scale) == (1, 0)
    elif mode in (EXACT_SOFT, EXACT_STANDARD):
        assert (ref.large_log_mass, combo.large_log_mass) == (4, 0)
        assert (ref.log_scale, combo.log_scale) == (1, 0.5 if mode == EXACT_SOFT else 1)
    if borrowed:
        assert combo.level_w.max() > 4
    if mode in MASS_READS:
        assert combo.level_w.max() >= 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("mode,no_log", [("deferred_hierarchical", False), ("deferred_flat", True)])
@torch.inference_mode()
def test_deferred_int8_decode_preserves_softmax_tile_order(mode, no_log):
    pytest.importorskip("triton")
    from litgpt.log_kv_int8_attention import attention

    torch.manual_seed(29)
    shape = (2, 2, 2048, 128)
    opts = dict(F, **P3, B_prime=43, allocate_second_order=False, rope_n_elem=128, device="cuda",
                dtype=torch.float32, cos_cache=torch.ones(shape[2:], device="cuda"),
                sin_cache=torch.zeros(shape[2:], device="cuda"))
    ref, mapped = (LogStructuredKVCache(shape, shape, ablation=ablation, no_log=no_log, **opts)
                   for ablation in ("none", mode))
    ref.token_count = mapped.token_count = shape[2]
    assert ref.K_max * ref.L_alloc * ref.B > 512
    ref.level_w.random_(0, 8)
    for codes, scales in ((ref.level_k, ref.level_k_scale), (ref.level_v, ref.level_v_scale)):
        codes.random_(-127, 128)
        scales.uniform_(0.005, 0.02)
    for b, g, c in np.ndindex(mapped._deferred_pages.shape[:-1]):
        lane = b, g, c
        pages = mapped._deferred_pages[lane]
        pages[:-1] = np.roll(pages[:-1], b + 2 * g + c)
        for name in ("level_k", "level_v", "level_k_scale", "level_v_scale", "level_w"):
            getattr(mapped, name)[lane][pages.tolist()] = getattr(ref, name)[lane]
    mapped._deferred_pages_dirty = True
    q = torch.randn(2, 4, 4, 128, device="cuda")
    k, v = torch.randn(2, 2, 2, 4, 128, device="cuda")
    args = q, k, v, 128**-0.5, True
    assert torch.equal(attention(ref, *args), attention(mapped, *args))


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_deferred_flat_direct_tier_fill_matches_ordered_fallback(device):
    fast, ref = (cache_for(device, **P3, ablation="deferred_flat", cluster_k_max=2) for _ in range(2))
    ref._deferred_tier_used = None
    ref._phase2_merges = MergeCounts(ref, boundary=32)
    lanes = [(0, 0, 1), (0, 1, 0), (0, 1, 1)]
    block = block128(range(114), device)
    start = 0
    # Each lane fills 28 tokens privately. Group 1 then fills its eight shared slots before group 0.
    for n, used in [(28, {}), (2, {0: 1, 1: 2}), (6, {0: 4, 1: 8}), (2, None)]:
        stop = start + n * len(lanes)
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        for cache in (fast, ref):
            with cache._semantic_deferred_scalars():
                cache._semantic_append_entries_batched(lanes, [n] * len(lanes), rows)
        assert fast._deferred_tier_used == used
        for name in ("tier_cluster", "level_w", "level_p_lo", "level_p_hi", "level_sum_wp", "level_order",
                     "level_k", "level_v", "level_k_scale", "level_v_scale"):
            assert torch.equal(getattr(fast, name), getattr(ref, name)), name
        start = stop
    counts = ref._phase2_merges.finish(ref)
    assert sum(counts[1]["beta"]) > 0 and sum(counts[1]["tier"]) == 2
    fast.reset_parameters()
    assert fast._deferred_tier_used == {} and (fast.tier_cluster == -1).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", (SHARED_FIRST, EXACT_FIRST, EXACT_DEMAND))
@torch.inference_mode()
def test_shared_first_borrows_before_recursion_and_merges_oldest_pages(device, mode):
    cache = cache_for(device, **P3, ablation=mode, cluster_k_max=2)
    # Two owners share group 0. A single hot owner in group 1 can borrow both pages.
    lanes = [(0, 0, 0), (0, 0, 1), (0, 1, 1)]
    block = block128([0] * (len(lanes) * 321), device)
    positions = torch.arange(len(lanes) * 321, device=device).view(len(lanes), -1)
    start = 0
    # Exact-first top mass by group, before both policies reach the same layout.
    exact_top = {16: (0, 0), 17: (4, 4), 20: (4, 4), 21: (8, 8), 24: (8, 8), 25: (8, 12), 29: (8, 16)}
    exact = mode != SHARED_FIRST
    early = exact_top if exact else (28, 29, 32, 36)
    for stop in (*early, 37, 44, 45, 321):
        indices = positions[:, start:stop].flatten()
        rows = tuple(x[indices] if x is not None else None for x in block)
        cache._semantic_append_entries_batched(lanes, [stop - start] * len(lanes), rows)
        for i, lane in enumerate(lanes):
            b, g, c = lane
            owner = cache.tier_cluster[b, g] == c
            private = cache._deferred_pages[lane][:-1].tolist()[::-1]
            top = cache.level_w[b, g, :, -1].flatten()[owner]
            if stop in (28, 32, 36):
                sizes = cache.level_w[lane][private].sum(-1).tolist()
                assert sizes == ([8, 8, 4, 4] if stop == 32 else [8, 8, 8, 4])
            if exact and stop < 37:
                pages = int(stop > 16) + int(g == 1 and stop > 20)
                assert owner.sum() == pages * cache.B
                assert top.sum() == exact_top[stop][g]
            elif stop <= 45:
                pages = int(stop > 28) + int(g == 1 and stop > 36)
                assert owner.sum() == pages * cache.B
                assert top.sum() == 8 * pages + 8 * (stop >= 37 + g * 8)

            # Check every represented interval, including after the shared tier saturates.
            def entries(field):
                return torch.cat((field[b, g, :, -1].flatten()[owner], field[lane][private].flatten()))

            w = entries(cache.level_w)
            lo, hi = entries(cache.level_p_lo), entries(cache.level_p_hi)
            if exact and stop <= 20 + g * 4:
                assert (w[w > 0] == 1).all()
            if exact and stop == 21 + g * 4:
                # Only the oldest eight tokens are compressed, including both shared pages in group 1.
                assert ((w > 0) & (lo < i * 321 + 8)).sum() == 4
                assert (w[(w > 0) & (lo >= i * 321 + 8)] == 1).all()
            assert (lo[:len(top)] < i * 321 + top.sum()).all()
            private_lo = lo[len(top):][w[len(top):] > 0]
            assert (private_lo[1:] > private_lo[:-1]).all()
            order = lo.argsort()
            order = order[w[order] > 0]
            lo, hi = lo[order], hi[order]
            assert lo[0] == i * 321 and hi[-1] == i * 321 + stop - 1
            assert torch.equal(hi[:-1] + 1, lo[1:])
            assert torch.equal(w[order], hi - lo + 1)
            assert torch.equal(2 * entries(cache.level_sum_wp)[order], (lo + hi) * w[order].long())
        start = stop
    cache.reset_parameters()
    assert not cache._shared_tier_started and (cache.tier_cluster == -1).all()
    n = 17 if exact else 29
    cache._semantic_append_entries_batched([lanes[0]], [n], tuple(x[:n] if x is not None else None for x in block))
    assert (cache.tier_cluster[0, 0] == 0).sum() == 4 and cache.level_w.sum() == n


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", [EXACT_DEMAND, EXACT_ALL])
@torch.inference_mode()
def test_exact_first_on_demand_only_compacts_the_deficit_after_gamma_reinsert(device, mode):
    cache = cache_for(device, **P3, ablation=mode, cluster_k_max=2)
    width = cache.B

    def archive(positions, total, singletons=None):
        # All four lanes have one hot owner. It borrows both shared pages before any merge.
        n = len(positions)
        pos = torch.tensor(positions, device=device).repeat(2, 1)
        kv = torch.ones((2, 2, n, 128), device=device)
        with cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(np.zeros((2, 2, n), dtype=np.int8), np.tile(np.arange(n), (2, 1)),
                                          np.array([n, n]), kv, kv, pos, pos.tolist(), record=False)
        idx, _, _, valid = cache._semantic_mid_attention_plan()
        w = cache.level_w.flatten(2).gather(2, idx).masked_fill(~valid, 0)
        assert (w.sum(-1) == total).all()
        if singletons is not None:
            assert ((w == 1).sum(-1) == singletons).all()

    archive(range(24), 24, 24)
    archive(range(24, 40), 40, 8)
    archive([40], 41, 7)  # Two full depth-zero pages keep seven singletons instead of one.
    archive([42], 42, 6)
    archive([41], 43, 5)  # Sorting L0 and the delayed token must only consume one more slot.
    for lane in np.ndindex(2, 2):
        page = cache._deferred_pages[(*lane, 0, 0)]
        assert cache.level_p_lo[(*lane, 0, page)].tolist() == list(range(43 - width, 43))
    archive(range(43, 80), 80)
    assert (cache.level_sum_wp.flatten(2).sum(-1) == sum(range(80))).all()
    archive([80], 81)
    assert cache._on_demand_summaries
    cache.reset_parameters()
    assert not cache._on_demand_summaries and not cache._borrowed_pages


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_exact_first_on_demand_retains_asymmetric_summaries_and_finishes_before_reborrowing(device):
    cache = cache_for(device, **P3, ablation=EXACT_DEMAND, cluster_k_max=2, B_prime=5)
    a, b = (0, 0, 0), (0, 0, 1)
    block = block128([0] * 30 + [10] + [0] * 70, device)
    block[1][34:50].normal_(generator=torch.Generator(device=device).manual_seed(53))

    def rows(index):
        return tuple(x[index] if x is not None else None for x in block)

    # Two differently sized Beta jobs in the same batch. The first four inputs of A split 1|3.
    cache._semantic_append_entries_batched([a, b], [42, 41], rows([*range(42), *range(60, 101)]))
    assert cache._on_demand_summaries == {a: 2, b: 1}
    cache._semantic_clear_clusters([b])
    cache._semantic_append_entries_batched([a], [1], rows(slice(42, 43)))
    assert cache._on_demand_summaries == {a: 3}
    pair = cache._deferred_pages[a][[1, 0]].tolist()
    assert cache.level_w[a][pair[0]].tolist() == [1, 3, 2, 1, 1]
    assert cache.level_p_lo[a][pair].flatten().tolist() == [30, 31, 34, *range(36, 43)]
    codes, scales = encode(block[1][36:43])
    assert torch.equal(cache.level_v[a][pair].flatten(0, 1)[3:], codes)
    assert torch.equal(cache.level_v_scale[a][pair].flatten(0, 1)[3:], scales)
    # Finish the two missing summaries and borrow B's freed page for the rest of this burst.
    cache._semantic_append_entries_batched([a], [7], rows(slice(43, 50)))
    assert not cache._on_demand_summaries and (cache.tier_cluster[0, 0] == 0).all()
    assert cache.level_w.sum() == 50 and cache.level_sum_wp.sum() == sum(range(50))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,freed", [(EXACT_DEMAND, 4), (EXACT_ALL, 1)])
@torch.inference_mode()
def test_exact_first_one_row_deficit_at_each_depth_and_first_spill(device, mode, freed):
    cache = cache_for(device, **P3, ablation=mode, cluster_k_max=2)
    cache.tier_insertions = 0
    block = block128([0] * 253, device)
    start = 0

    def append(stop):
        nonlocal start
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
        start = stop
        idx, _, _, valid = cache._semantic_mid_attention_plan()
        w = cache.level_w.flatten(2).gather(2, idx)[valid]
        assert w.sum() == stop and cache.level_sum_wp.sum() == sum(range(stop))
        lo = cache.level_p_lo.flatten(2).gather(2, idx)[valid]
        return w[lo.argsort()]

    # Six pages of four. Exercise borrowed, cross-boundary and private pairs,
    # then the first row-wise spill when depths are 0, 1, 2, 3, 4, 5.
    for full, mass in [(24, 1), (28, 1), (44, 2), (60, 2), (108, 4), (156, 8), (188, 16), (252, None)]:
        before = append(full)
        inserted = cache.tier_insertions
        after = append(full + 1)
        assert before.numel() == 24 and after.numel() == 24 - freed + 1
        if mass is None:
            assert cache.tier_insertions - inserted == freed
        else:
            assert (after == 2 * mass).sum() == (before == 2 * mass).sum() + freed
            assert (after[:-1] >= after[1:]).all()  # Always coarsen the oldest rows of that depth.


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spill_first", [True, False])
@torch.inference_mode()
def test_all_on_demand_spill_during_another_owners_partial_merge(device, spill_first):
    cache = cache_for(device, **P3, ablation=EXACT_ALL, cluster_k_max=2, B_prime=5)
    lanes = [(0, 0, 0), (0, 0, 1)]
    block = block128([0] * 512, device)
    block[1].normal_(generator=torch.Generator(device=device).manual_seed(53))
    codes, scales = encode(block[1])
    start = (0, 0)
    # Both owners borrow one page. One spills at 156 while its peer is partway
    # through the first depth-one merge across the borrowed/private boundary.
    for stop in [(155, 46), (156, 47), (162, 51), (200, 178)]:
        if not spill_first:
            stop = stop[::-1]
        indices = [256 * c + j for c in range(2) for j in range(start[c], stop[c])]
        rows = tuple(x[indices] if x is not None else None for x in block)
        cache._semantic_append_entries_batched(lanes, [end - old for old, end in zip(start, stop)], rows)
        start = stop
        for c, lane in enumerate(lanes):
            owner = cache.tier_cluster[0, 0] == c

            def entries(field):
                return torch.cat((field[lane][:-1].flatten(0, 1), field[0, 0, :, -1].flatten(0, 1)[owner]))

            w, lo, hi = (entries(x) for x in (cache.level_w, cache.level_p_lo, cache.level_p_hi))
            order = lo.argsort()
            assert (w > 0).all() and w.sum() == stop[c]
            assert torch.equal(hi[order], 256 * c + w[order].long().cumsum(0) - 1)
            assert torch.equal(hi - lo + 1, w)
            assert torch.equal(2 * entries(cache.level_sum_wp), (lo + hi) * w.long())
            singletons = lo[w == 1].long()
            assert torch.equal(entries(cache.level_v)[w == 1], codes[singletons])
            assert torch.equal(entries(cache.level_v_scale)[w == 1], scales[singletons])


@pytest.mark.parametrize("width", [4, 28])
@pytest.mark.parametrize("variant", [EXACT_DEMAND, EXACT_ALL])
@torch.inference_mode()
def test_exact_first_on_demand_matches_whole_pages_on_aligned_bursts(width, variant):
    # Width 28 leaves only L0 and the shared tier, so there is never a private pair.
    ref, demand = (cache_for(**P3, ablation=mode, cluster_k_max=2, B_prime=width)
                   for mode in (EXACT_STANDARD, variant))
    block = block128(range(112), "cpu")
    for cache in (ref, demand):
        cache._semantic_append_entries_batched([(0, 0, 0)], [112], block)
    assert not demand._on_demand_summaries and ref._deferred_depths == demand._deferred_depths
    for name in LADDER_FIELDS:
        assert torch.equal(getattr(ref, name), getattr(demand, name)), name


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_shared_first_reclaims_by_owner_and_reuses_the_page(device):
    cache = cache_for(device, **P3, ablation=SHARED_FIRST, cluster_k_max=2)
    block = block128(range(66), device)
    # Cluster 1 borrows physical page 0, and cluster 0 borrows physical page 1.
    lanes = [(0, 0, 1), (0, 0, 0)]
    cache._semantic_append_entries_batched(lanes, [29, 29], tuple(x[:58] if x is not None else None for x in block))
    tags = cache.tier_cluster[0, 0]
    assert tags.tolist() == [1] * 4 + [0] * 4
    private = cache.level_p_lo[0, 0, 0, :-1].clone()
    cache._semantic_clear_clusters([lanes[0]])
    assert tags.tolist() == [-1] * 4 + [0] * 4
    assert torch.equal(private, cache.level_p_lo[0, 0, 0, :-1])
    assert cache.level_w.sum() == 29 and cache.level_sum_wp.sum() == sum(range(29, 58))
    cache._semantic_append_entries_batched([lanes[1]], [8], tuple(x[58:] if x is not None else None for x in block))
    assert (tags == 0).all()
    assert cache.level_w[0, 0, :, -1].sum(-1).tolist() == [8, 8]
    assert cache.level_p_lo[0, 0, :, -1].amin(-1).tolist() == [37, 29]
    assert cache.level_w.sum() == 37 and cache.level_sum_wp.sum() == sum(range(29, 66))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", (*DEFERRED, SHARED_FIRST, EXACT_FIRST, EXACT_DEMAND, EXACT_ALL, "on_demand_flat"))
@torch.inference_mode()
def test_deferred_ragged_bulk_append_preserves_visible_rows(device, mode):
    cache = cache_for(device, **P3, ablation=mode, cluster_k_max=2)
    block = block128([0] * 100 + [(-1)**i * i for i in range(100, 113)], device)
    cache._semantic_append_entries_batched([(0, 0, 0), (0, 1, 0), (0, 0, 1)], [100, 0, 13], block)
    # The cold cluster remains unmerged even while the other has reached the shared tier.
    cold = cache.level_w[0, 0, 1, :-1] > 0
    assert (cache.level_w[0, 0, 1, :-1][cold] == 1).all()
    pos = cache.level_p_lo[0, 0, 1, :-1][cold].long()
    assert pos.sort().values.tolist() == list(range(100, 113))
    codes, scales = encode(block[1][pos])
    assert torch.equal(cache.level_v[0, 0, 1, :-1][cold], codes)
    assert torch.equal(cache.level_v_scale[0, 0, 1, :-1][cold], scales)
    assert (cache.tier_cluster[0, 0] == 0).all()
    idx, _, _, valid = cache._semantic_mid_attention_plan()
    assert torch.equal(valid.sum(-1), cache.level_w.flatten(2).count_nonzero(-1))
    for field, total in [(cache.level_w, 113), (cache.level_sum_wp, sum(range(113)))]:
        visible = field.flatten(2).gather(2, idx).masked_fill(~valid, 0)
        assert visible.sum(-1).tolist() == [[total, 0], [0, 0]]
    if mode == "on_demand_flat":
        # One saturated lane spills to the full tier as the cold lane compacts its first four rows.
        rows = block128([0] * 6, device)
        for i in (8, 9, 10, 11):
            rows[i].add_(113)
        cache._semantic_append_entries_batched([(0, 0, 0), (0, 0, 1)], [1, 5], rows)
        assert cache.level_w[0, 0, 1, :-1].sum() == 18
        assert (cache.level_w[0, 0, 1, :-1] > 0).sum() == 16
        assert cache.level_sum_wp.sum() == sum(range(119))
        cache._semantic_clear_clusters([(0, 0, 1)])
        assert cache.level_w.sum() == 101
        cache._semantic_append_entries_batched([(0, 0, 1)], [16], block128([0] * 16, device))
        assert (cache.level_w[0, 0, 1, :-1] == 1).all()
        return
    hot = cache._deferred_pages[0, 0, 0].copy()
    assert cache._semantic_page_offsets()[0, 0, 1].any()
    cache._semantic_clear_clusters([(0, 0, 1)])
    assert cache._deferred_pages[0, 0, 1].tolist() == list(range(cache.L_alloc))
    assert not cache._semantic_page_offsets()[0, 0, 1].any()
    assert np.array_equal(cache._deferred_pages[0, 0, 0], hot)
    assert cache.level_w.sum() == 100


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
            assert c.no_log == (options.get("no_log", False) or c.ablation == "no_log")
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
    run(ablation="deferred_hierarchical")
    run(ablation=SHARED_FIRST)
    run(ablation=EXACT_FIRST)
    run(ablation=EXACT_DEMAND, sink_tokens=2)
    run(ablation=EXACT_ALL, sink_tokens=2)
    run(ablation="exact_only")
    for mode in MASS_READS:
        assert all(not torch.equal(a, b) for a, b in zip(baseline, run(ablation=mode)))
    torch.testing.assert_close(run(ablation="no_log"), run(no_log=True), rtol=0, atol=0)
    for mode in FLAT:
        original = run(ablation=mode)
        combo = run(ablation=mode, no_log=True)
        assert all(not torch.equal(a, b) for a, b in zip(original, combo))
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
    with pytest.raises(RuntimeError, match="evaluation-only"):
        cache_for(**P3, no_log=True).route_and_flush_batch(record_op_log=True)
    with pytest.raises(ValueError, match="requires the P3"):
        cache_for(no_log=True)
    with pytest.raises(ValueError, match="requires the P3"):
        cache_for(ablation="single_stage")
    for mode in (*MASS_READS, *CAPPED, EXACT_SOFT, *EXACT_ALL_READS, *(name + "_tau3" for name in CAPPED)):
        with pytest.raises(ValueError, match="no_log"):
            cache_for(**P3, ablation=mode, no_log=True)
