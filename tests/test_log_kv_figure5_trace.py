import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_figure5_trace import PairedTrace
from litgpt.log_kv_int8 import read_exact_attention
from litgpt.model import GPT
from test_log_kv_figure4_trace import OPTIONS, cache_for


@torch.inference_mode()
@pytest.mark.parametrize("seed", [None, 123])
def test_replay_p3_after_reset(seed):
    torch.manual_seed(127)
    model = GPT(Config(block_size=192, n_layer=1, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                       vocab_size=41, padding_multiple=1, rotary_percentage=1.)).eval()
    model.set_alpha_span_boundary_ids([0, 3, 7], line_end_ids=[7])
    prompt = torch.randint(41, (1, 188))
    model.set_log_kv_cache(batch_size=1, prefill_block=8, second_order_scale=0., **OPTIONS)
    cache = model.transformer.h[0].attn.kv_cache

    def run():
        return model(prompt, input_pos=torch.arange(188), input_pos_maxp1=188, lm_head_start=187)

    reference = run()
    model.reset_log_kv_cache()
    with PairedTrace(cache, 188, seed) as trace:
        assert trace.shuffled.cache.cos_cache is cache.cos_cache
        assert trace.shuffled.cache.level_k.data_ptr() != cache.level_k.data_ptr()
        assert torch.equal(reference, run())
        groups = list(trace.groups())
        assert len(groups) == 2
        assert trace.total == 2 * groups[0][0].numel()
        assert trace.batches == trace.semantic.batch == trace.shuffled.batch > 1
        assert (trace.changed > 0) == (seed is not None)
        np.testing.assert_array_equal(trace.semantic.batches, trace.shuffled.batches)
        for batch in range(trace.batches):
            mask = trace.semantic.batches == batch
            np.testing.assert_array_equal(np.sort(trace.semantic.clusters[:, mask]),
                                          np.sort(trace.shuffled.clusters[:, mask]))
        keys, values, valid = read_exact_attention(cache, cache.alpha_count)
        for g, (pos, k, v, left, right) in enumerate(groups):
            assert pos.dtype == torch.long and torch.all(pos[1:] > pos[:-1])
            assert len(pos) + len(k) == 188
            for pool, recent, actual in ((keys, cache.recent_k, k), (values, cache.recent_v, v)):
                assert torch.equal(actual, torch.cat((pool[0, g, valid[0, g]], recent[0, g, :cache.recent_count])))
            for source, (sk, sv, w, index) in ((trace.semantic.cache, left), (trace.shuffled.cache, right)):
                physical, _, _, mask = source._semantic_attention_plan()
                lo = source.level_p_lo[0, g].flatten()[physical[0, g, mask[0, g]]]
                assert torch.equal(lo, torch.stack([pos[index == i].min() for i in range(len(w))]))
                assert len(sk) == len(sv) == len(w)
                assert w.dtype == index.dtype == torch.long
                assert torch.equal(torch.bincount(index), w)
                assert len(index) == len(pos)
            if seed is None:
                assert all(torch.equal(a, b) for a, b in zip(left, right))
        cache.recent_pos[0, 0] = 0
        with pytest.raises(ValueError, match="partition"):
            list(trace.groups())
    assert "_semantic_attach_commit" not in vars(cache)


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_shared_merges_and_padded_admissions(device):
    cache = cache_for(device)
    cache.tier_insertions = 0
    with PairedTrace(cache, 176, 7) as trace:
        for start in range(0, 176, 8):
            pos = torch.tensor([list(range(start + 7, start - 1, -1)) + [0]], device=device)
            ids = np.array([[[2] * 7 + [1, -1], [3] * 7 + [0, -1]]], dtype=np.int8)
            k, v = torch.randn(2, 1, 2, 9, 128, device=device)
            order = np.array([list(range(7, -1, -1)) + [8]])
            with cache._semantic_deferred_scalars():
                cache._semantic_attach_commit(ids, order, np.array([8]), k, v, pos, pos.tolist(), record=False)
        cache.token_count = 176
        assert trace.total == 352
        for route in (trace.semantic, trace.shuffled):
            assert route.cache.tier_insertions > cache.tier_cluster.numel()
        for pos, k, v, left, right in trace.groups():
            assert torch.equal(pos, torch.arange(176, device=device))
            assert len(k) == len(v) == 0
            assert not torch.equal(left[3], right[3])
            for _, _, w, index in (left, right):
                assert torch.equal(torch.bincount(index), w)
