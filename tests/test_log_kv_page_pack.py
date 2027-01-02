"""Direct prefill packing must keep Flash's padded width, slot order and exact suffix."""
from unittest.mock import patch

import pytest
import torch

import litgpt.log_kv_cache as kv
from test_alpha_bplus import cache_for


def _cache(device, width, dtype, shared):
    torch.manual_seed(41)
    cache = cache_for(device, B_prime=width, alpha_swap_policy="p3", ablation="dh_exact_first_all_on_demand",
                      semantic_pack_backend="triton" if device == "cuda" else "auto")
    cache._convert_dtype(dtype)
    cache._skip_empty_shared_tier = True
    if shared is None:
        return cache
    cache._shared_tier_started = shared
    # Leave (0,0) empty apart from the shared tier. Other lanes have different
    # partial pages and one has rotated its private pages.
    cache._deferred_pages[1, 0, :, :-1] = cache._deferred_pages[1, 0, :, :-1][:, ::-1].copy()
    for c in range(cache.K_max):
        for level in range(cache.L_alloc - 1):
            cache._set_semantic_level_count(1, 0, c, level, width - int(level == 0))
        cache._set_semantic_level_count(0, 1, c, 0, 2)
    cache.level_w.random_(1, 11)
    cache.level_w[..., -1, ::2] = 0  # Holes in the shared tier.
    cache.level_w[..., 0, 0] = 0
    for name in ("level_k", "level_v", "alpha_k_raw", "alpha_v"):
        getattr(cache, name).random_(-127, 128)
        getattr(cache, name + "_scale").uniform_(0.001, 0.02)
    cache.alpha_count = 5
    cache.alpha_valid[:, :5] = True
    cache.alpha_valid[0, 3] = False
    cache.alpha_pos.random_(0, 128)
    cache.cos_cache.fill_(0.8)
    cache.sin_cache.fill_(0.6)
    cache.recent_count = 7
    cache.recent_k.normal_()
    cache.recent_v.normal_()
    return cache


@pytest.mark.parametrize("width,shared", [(4, None), (4, False), (4, True), (35, True), (354, True)])
def test_page_descriptors_match_expanded_plan(width, shared):
    cache = _cache("cpu", width, torch.bfloat16, shared)
    pages, pooled, max_pad = cache._semantic_prefill_pages()
    idx, _, _, valid = cache._semantic_mid_attention_plan(pack_only=True)
    if shared is None:
        assert pages is None and pooled == max_pad == idx.size(-1) == 0
        return
    assert pooled == idx.size(-1) and max_pad == pages[:, -1, 2].max() > width
    assert pages.dtype == torch.int32 and pages.is_contiguous()
    for lane, ranges in enumerate(pages.tolist()):
        cursor = 0
        for src, dst, n in ranges:
            assert dst == cursor
            rows = slice(dst, dst + n)
            if src >= 0:
                assert torch.equal(idx.flatten(0, 1)[lane, rows], torch.arange(src, src + n))
                weights = cache.level_w.flatten(0, 1)[lane].flatten()[src:src + n]
                assert torch.equal(valid.flatten(0, 1)[lane, rows], weights > 0)
            else:
                assert not valid.flatten(0, 1)[lane, rows].any()
            cursor += n
        assert cursor == pooled


@torch.inference_mode()
def test_page_pack_cpu_falls_back(monkeypatch):
    from test_log_kv_pack import _math_packed

    cache = _cache("cpu", 4, torch.bfloat16, True)
    k, v = torch.randn(2, 2, 2, 8, 128, dtype=torch.bfloat16)
    q = k.repeat_interleave(4, dim=1)
    monkeypatch.setenv("LOGKV_DIRECT_PAGE_PACK", "1")
    monkeypatch.setenv("LOGKV_PREFILL_PAGE_PLAN", "1")
    with (patch.object(kv, "_mid_flash_supported", return_value=True),
          patch.object(kv, "_packed_flash_attention", _math_packed),
          patch.object(cache, "_semantic_prefill_pages", side_effect=AssertionError)):
        ref = kv.log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., cache._semantic_attention_plan(), reuse_prefix=True)
        actual = kv.log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., reuse_prefix=True)
        assert torch.equal(ref.view(torch.int16), actual.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA, Triton and Flash")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width,shared", [(4, None), (4, False), (4, True), (35, True)])
@torch.inference_mode()
def test_page_pack_cuda_bytes_and_flash(monkeypatch, dtype, width, shared):
    from litgpt.log_kv_pack_triton import pack

    cache = _cache("cuda", width, dtype, shared)
    k, v = torch.randn(2, 2, 2, 16, 128, device="cuda", dtype=dtype)[:, :, :, ::2]
    q = k.repeat_interleave(4, dim=1)
    plan = cache._semantic_mid_attention_plan(pack_only=True)
    ref = pack(cache, plan, k, v, 136)
    actual = pack(cache, None, k, v, 136, pages=cache._semantic_prefill_pages())
    for x, y in zip(ref, actual):
        assert torch.equal(x.view(torch.int16), y.view(torch.int16))

    monkeypatch.setenv("LOGKV_DIRECT_PAGE_PACK", "1")
    monkeypatch.delenv("LOGKV_PREFILL_PAGE_PLAN", raising=False)
    with (patch.object(cache, "_semantic_prefill_pages", wraps=cache._semantic_prefill_pages) as make,
          patch.object(cache, "_semantic_mid_attention_plan", side_effect=AssertionError)):
        expected = kv.log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., plan, reuse_prefix=True)
        make.assert_not_called()
        result = kv.log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., reuse_prefix=True)
        make.assert_called_once_with()
        assert ("LOGKV_DIRECT_PAGE_PACK" in cache.inference_kernels) == (shared is not None)
        assert torch.equal(expected.view(torch.int16), result.view(torch.int16))
