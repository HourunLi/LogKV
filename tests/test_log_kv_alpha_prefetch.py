from unittest.mock import patch

import pytest
import torch

from litgpt import alpha_log_kv, log_kv_int8
from test_alpha_bplus import cache_for


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@torch.inference_mode()
def test_novelty_prefetch_matches_scores_selection_and_cache_bytes(monkeypatch, device):
    torch.manual_seed(101)
    k, v = torch.randn(2, 2, 2, 80, 128, device=device, dtype=torch.bfloat16)
    caches = [cache_for(device, alpha_swap_policy="p3", ablation="dh_exact_first_all_on_demand",
                        sink_tokens=2) for _ in range(2)]
    for cache in caches:
        cache._alpha_prefetch_on_cpu = True
        cache._convert_dtype(k.dtype)
    for start in range(0, k.size(2), 8):
        block = k[:, :, start:start + 8]
        ends = [[i % stride == 0 for i in range(start, start + 8)] for stride in (3, 5)]
        for enabled, cache in enumerate(caches):
            monkeypatch.setenv("LOGKV_ALPHA_PREFETCH_K_ONLY", str(enabled))
            cache.add_recent(block, v[:, :, start:start + 8], k_raw=block, span_ends=ends)
        if not start:
            continue
        ref, actual = caches
        for cache in caches:
            ready = cache._alpha_prefetch[-1]
            if ready is not None:
                ready.synchronize()
        assert torch.equal(ref._alpha_prefetch[-2].view(torch.uint8), actual._alpha_prefetch[-2].view(torch.uint8))
        assert ref._alpha_positions == actual._alpha_positions
        assert ref._alpha_spans == actual._alpha_spans
        for name, value in ref.named_buffers():
            assert torch.equal(value.reshape(-1).view(torch.uint8),
                               actual.get_buffer(name).reshape(-1).view(torch.uint8)), name
    assert actual.level_w.sum() > 0


@pytest.mark.parametrize("flag,score,budget,skip_v", [
    (None, "novelty_tok", "direct_int8", False),
    ("1", "novelty_tok", "direct_int8", True),
    ("1", "cache", "direct_int8", False),
    ("1", "novelty_tok", "direct", False),
])
@torch.inference_mode()
def test_k_only_prefetch_scope(monkeypatch, flag, score, budget, skip_v):
    monkeypatch.delenv("LOGKV_ALPHA_PREFETCH_K_ONLY", raising=False)
    if flag is not None:
        monkeypatch.setenv("LOGKV_ALPHA_PREFETCH_K_ONLY", flag)
    cache = cache_for(alpha_score=score, budget_mode=budget)
    cache._alpha_prefetch_on_cpu = True
    for _ in range(2):
        k, v = torch.randn(2, 2, 2, 8, 128)
        cache.add_recent(k, v, k_raw=k, span_ends=[[True] * 8] * 2)
    with patch.object(log_kv_int8, "decode", wraps=log_kv_int8.decode) as decode, \
         patch.object(alpha_log_kv, "score_spans", wraps=alpha_log_kv.score_spans) as scores:
        cache._alpha_prefetch_scores()
    assert (scores.call_args.args[1] is None) == skip_v
    expected_decodes = 2 - int(skip_v) if cache.real_int8 else 0
    assert decode.call_count == expected_decodes
