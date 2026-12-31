import numpy as np
import pytest
import torch

from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.log_kv_figure4_trace import MemberTrace, snapshot


OPTIONS = dict(B=128, recent_size=8, semantic_clusters=True, cluster_k_max=4, semantic_flush_granularity=8,
               semantic_anchor_mode="post_rope_mean", alpha_exact_tokens=8, alpha_span_max_tokens=4,
               budget_mode="direct_int8", storage_bits=8, shared_tier=True, B_prime=4,
               gamma_level_slack=0, gamma_level0_reinsert=True, gamma_top_merge="lightest",
               beta_novelty=True, beta_adaptive_merge=True, alpha_score="novelty_tok", alpha_swap_policy="p3")


def cache_for(device="cpu", **options):
    shape = (1, 2, 192, 128)
    return LogStructuredKVCache(shape, shape, device=device, dtype=torch.float32, allocate_second_order=False,
                                cos_cache=torch.ones(shape[2:], device=device), sin_cache=torch.zeros(shape[2:], device=device),
                                rope_n_elem=128, **(OPTIONS | options))


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_real_cuts_reinsertion_and_shared_slot_reuse(device):
    cache = cache_for(device)
    cache.tier_insertions = 0
    torch.manual_seed(18)

    def commit(positions):
        pos = torch.tensor([positions], device=device)
        order = np.argsort([positions])
        ids = np.tile(np.array([[[3], [1]]]), (1, 1, pos.size(1)))
        k, v = torch.randn(2, 1, 2, pos.size(1), 128, device=device)
        if max(positions) < 8:
            k.fill_(1.)
            v.fill_(1.)
            if 3 in positions:
                k[:, :, positions.index(3)] = -1.
                v[:, :, positions.index(3)] = -1.
        with cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(ids, order, np.array([pos.size(1)]), k, v, pos, [positions], record=False)

    with MemberTrace(cache, 192) as trace:
        commit([7, 5, 3, 1])
        commit([6, 0, 4, 2])
        for g, entries in enumerate(snapshot(cache)):
            _, _, _, mass = trace.members(g, entries)
            np.testing.assert_array_equal(mass, [3, 3, 3, 1, 1, 1, 1, 1])
        for start in range(8, 176, 8):
            commit(list(range(start + 7, start - 1, -1)))
        assert cache.tier_insertions > cache.tier_cluster.numel()
        for g, entries in enumerate(snapshot(cache)):
            pos, batches, ids, mass = trace.members(g, entries)
            np.testing.assert_array_equal(pos, np.arange(176))
            np.testing.assert_array_equal(batches[:8], [1, 0] * 4)
            np.testing.assert_array_equal(ids, 3 if g == 0 else 1)
            np.testing.assert_array_equal(np.sort(mass), np.sort(np.repeat(entries[0], entries[0].astype(int))))
            with pytest.raises(ValueError, match="trace does not match"):
                trace.members(g, (entries[0] + 1, *entries[1:]))


@torch.inference_mode()
def test_p3_prefill_matches_unobserved_logits():
    from litgpt.config import Config
    from litgpt.model import GPT

    torch.manual_seed(127)
    model = GPT(Config(block_size=96, n_layer=1, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                       vocab_size=41, padding_multiple=1, rotary_percentage=1.)).eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    prompt = torch.randint(41, (1, 91))

    def run():
        return model(prompt, input_pos=torch.arange(91), input_pos_maxp1=91, lm_head_start=90)

    model.set_log_kv_cache(batch_size=1, prefill_block=8, second_order_scale=0., **OPTIONS)
    reference = run()
    model.set_log_kv_cache(batch_size=1, prefill_block=8, second_order_scale=0., **OPTIONS)
    cache = model.transformer.h[0].attn.kv_cache
    with MemberTrace(cache, 91) as trace:
        assert torch.equal(reference, run())
        for g, entries in enumerate(snapshot(cache)):
            pos, _, _, _ = trace.members(g, entries)
            assert pos.size == sum(cache._semantic_n_total[0][g]) > 0
            assert not set(cache._alpha_positions[0]).intersection(pos)


def test_a2_snapshot_ignores_stale_slots_and_padding():
    cache = cache_for(ablation="single_cluster", cluster_k_max=1)
    cache.level_w.fill_(2)
    cache._semantic_counts[0][0][0][0] = 3
    cache.pad_mask[0, 0, 0, 0, 1] = True
    cache.level_w[0, 0, 0, 0, 2] = 0
    cache.tier_cluster[0, 0, 2] = 0
    (w, *_), (empty, *_) = snapshot(cache)
    np.testing.assert_array_equal(w, [2, 2])
    assert not empty.size
    with pytest.raises(ValueError, match="P3 attach"):
        MemberTrace(cache, 192)


def test_trace_restores_hooks_on_error():
    cache = cache_for()
    with pytest.raises(RuntimeError, match="deferred commit"):
        with MemberTrace(cache, 192), cache._semantic_deferred_scalars():
            list(snapshot(cache))
    assert "_semantic_attach_commit" not in vars(cache)
    assert not hasattr(cache, "_phase2_merges")
