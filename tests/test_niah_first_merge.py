from types import SimpleNamespace

import pytest
import torch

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
