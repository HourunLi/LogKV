"""Alpha F + B+ evaluation. Only the archive destination may change for identical inputs."""
import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.model import GPT


F = dict(B=128, recent_size=8, semantic_clusters=True, cluster_k_max=4, semantic_flush_granularity=8,
         semantic_anchor_mode="post_rope_mean", alpha_exact_tokens=8, alpha_span_max_tokens=4,
         budget_mode="direct_int8", storage_bits=8, shared_tier=True, B_prime=4,
         gamma_level_slack=0, gamma_level0_reinsert=True, gamma_top_merge="lightest",
         beta_novelty=True, beta_adaptive_merge=True, alpha_score="novelty_tok")


def cache_for(device="cpu", **options):
    shape = (2, 2, 128, 128)
    return LogStructuredKVCache(shape, shape, device=device, dtype=torch.float32, allocate_second_order=False,
                                cos_cache=torch.ones(shape[2:], device=device), sin_cache=torch.zeros(shape[2:], device=device),
                                rope_n_elem=128, **(F | options))


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_bplus_archives_once_and_preserves_routing(device):
    torch.manual_seed(127)
    base, bp = cache_for(device), cache_for(device, alpha_bplus=True)
    for start in range(0, 112, 8):
        k, v = torch.randn(2, 2, 2, 8, 128, device=device)
        pos = torch.arange(start, start + 8, device=device).repeat(2, 1)
        for cache in (base, bp):
            cache.route_and_flush_batch(k, v, pos, positions_host=pos.tolist(), span_ends=[[True] * 8] * 2)
        if not start:
            assert not bp._bplus_owner and not bp._shared_tier_started
        if start == 8:
            assert bp._shared_tier_started
            totals = np.array(base._semantic_n_total)
            for b, g in np.ndindex(2, 2):
                c = int(totals[b, g].argmax())
                assert bp._bplus_owner[b, g] == c
                assert (bp.tier_cluster[b, g] == c).sum() == min(bp.B, totals[b, g, c])
        assert bp._alpha_positions == base._alpha_positions
        assert bp._semantic_n_total == base._semantic_n_total
        assert torch.equal(bp.centroid, base.centroid) and torch.equal(bp.n_eff, base.n_eff)
        idx, _, _, valid = bp._semantic_mid_attention_plan()
        mass = bp.level_w.flatten(2).gather(2, idx).masked_fill(~valid, 0).sum(-1)
        assert (mass + bp.alpha_valid.sum(-1, keepdim=True) == start + 8).all()
        assert torch.equal(valid.sum(-1), bp.level_w.flatten(2).count_nonzero(-1))
        exact = (bp.alpha_pos * bp.alpha_valid).sum(-1, keepdim=True)
        assert (bp.level_sum_wp.flatten(2).sum(-1) + exact == sum(range(start + 8))).all()
        for (b, g), c in bp._bplus_owner.items():
            expected = max(0, bp.B - base._semantic_n_total[b][g][c])
            assert bp._bplus_remaining.get((b, g, c), 0) == expected
    bp.reset_parameters()
    assert not bp._bplus_owner and not bp._bplus_remaining and not bp._shared_tier_started
    assert (bp.tier_cluster == -1).all()


@torch.inference_mode()
def test_bplus_delayed_evictions_use_arrival_order_without_rewriting_old_rows():
    cache = cache_for(alpha_bplus=True)

    def commit(positions, ids, counts):
        pos = torch.tensor(positions)
        k, v = torch.randn(2, 2, 2, pos.size(1), 128)
        cache._semantic_attach_commit(np.array(ids), np.tile(np.arange(pos.size(1)), (2, 1)),
                                      np.array(counts), k, v, pos, positions, record=False)

    # Row 1 has no archive yet. Ties in row 0 go to the lowest cluster.
    commit([[8, 9, 10, 11], [0]*4], [[[1, 0, 1, 0], [2, 2, 2, 3]], [[-1]*4]*2], [4, 0])
    assert cache._bplus_owner == {(0, 0): 0, (0, 1): 2}
    commit([[0, 1, 12, 13], [4, 5, 6, 7]], [[[0]*4, [2]*4], [[3]*4, [1]*4]], [4, 4])
    assert cache._bplus_owner == {(0, 0): 0, (0, 1): 2, (1, 0): 3, (1, 1): 1}
    assert not cache._bplus_remaining
    commit([[2, 3], [0, 1]], [[[0]*2, [2]*2], [[3]*2, [1]*2]], [2, 2])
    for (b, g), c in cache._bplus_owner.items():
        direct = cache.level_p_lo[b, g, :, -1].flatten()[cache.tier_cluster[b, g] == c]
        expected = ([9, 11, 0, 1] if g == 0 else [8, 9, 10, 0]) if b == 0 else [4, 5, 6, 7]
        assert direct.tolist() == expected


@torch.inference_mode()
def test_bplus_opt_in_model_prefill_and_decode():
    torch.manual_seed(127)
    cfg = Config(block_size=96, n_layer=2, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                 vocab_size=41, padding_multiple=1, rotary_percentage=1.)
    model = GPT(cfg).eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    tokens = torch.randint(41, (1, 63))

    def run(**options):
        model.set_log_kv_cache(batch_size=1, prefill_block=8, second_order_scale=0., **F, **options)
        prefill = model(tokens[:, :-1], input_pos=torch.arange(62))
        decode = model(tokens[:, -1:], input_pos=torch.tensor([62]))
        caches = [layer.attn.kv_cache for layer in model.transformer.h]
        assert all(c.alpha_bplus == options.get("alpha_bplus", False) for c in caches)
        return prefill, decode, caches

    before, last, default = run()
    bp, bp_last, enabled = run(alpha_bplus=True)
    assert all(c._bplus_owner and c._shared_tier_started for c in enabled)
    assert not torch.equal(bp, before) and not torch.equal(bp_last, last)
    after, final, disabled = run(alpha_bplus=False)
    assert torch.equal(before, after) and torch.equal(last, final)
    for a, b in zip(default, disabled):
        assert a._alpha_positions == b._alpha_positions
        for name, buf in a.named_buffers():
            assert torch.equal(buf, b.get_buffer(name)), name


def test_bplus_rejects_other_policies_and_replay():
    with pytest.raises(ValueError, match="B\\+"):
        cache_for(alpha_bplus=True, alpha_swap_policy="p3")
    cache = cache_for(alpha_bplus=True)
    with pytest.raises(RuntimeError, match="evaluation-only"):
        cache.route_and_flush_batch(record_op_log=True)
