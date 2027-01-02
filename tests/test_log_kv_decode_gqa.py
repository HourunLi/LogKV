"""Opt-in GQA decode must preserve the split kernel's addresses and reduction."""
from inspect import signature
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


@torch.inference_mode()
def test_decode_gqa_launch_layout(monkeypatch):
    # Capture the real launch arguments without requiring a Triton installation.
    kernel = MagicMock()
    triton = SimpleNamespace(language=SimpleNamespace(constexpr=int), cdiv=lambda n, d: (n + d - 1) // d)

    def jit(fn):
        def launch(*args, **kwargs):
            params = signature(fn).bind(*args).arguments
            launches.append(params)
            params["OUT"].zero_()
            params["LSE"].zero_()

        kernel.__getitem__.return_value.side_effect = launch
        return kernel

    launches = []
    triton.jit = jit
    with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
        attention = runpy.run_path(str(Path(__file__).parents[1] / "litgpt/log_kv_int8_attention.py"))["attention"]
    cache = MagicMock(n_groups=8, alpha_count=0, token_count=1024, recent_size=2048, recent_count=1024)
    cache.cos_cache = cache.sin_cache = torch.empty(1024, 128)
    q = torch.randn(2, 32, 3, 128, dtype=torch.bfloat16)[:, :, 1:2]
    k = torch.randn(2, 8, 1, 128, dtype=q.dtype)
    monkeypatch.delenv("LOGKV_DECODE_GQA", raising=False)
    attention(cache, q, k, k, 128**-0.5, True)
    kernel.__getitem__.assert_called_with((1, 64, 3))
    monkeypatch.setenv("LOGKV_DECODE_GQA", "1")
    attention(cache, q, k, k, 128**-0.5, True)
    kernel.__getitem__.assert_called_with((1, 16, 3))
    old, new = launches
    assert old["CAUSAL"] and not new["CAUSAL"]
    assert new["Q"].data_ptr() == q.data_ptr()
    assert new["H"] == new["G"] == 8 and new["QT"] == 4
    strides = tuple(new[f"Q{i}"] for i in range(4))
    rows = new["Q"].as_strided((2, 8, 4, 128), strides)
    assert torch.equal(rows.flatten(1, 2), q.squeeze(2))
    for name in ("OUT", "LSE"):
        assert old[name].shape == new[name].shape
        assert new[name].stride(0) == 2 * new["H"] * new["QT"] * (128 if name == "OUT" else 1)
    pair = k.expand(-1, -1, 2, -1)
    attention(cache, q, pair, pair, 128**-0.5, False)
    assert launches[-1]["H"] == 8 and launches[-1]["T"] == 2 and not launches[-1]["CAUSAL"]
    # Multi-token causal queries cannot share this mask.
    attention(cache, q.expand(-1, -1, 2, -1), pair, pair, 128**-0.5, True)
    assert launches[-1]["H"] == 32 and launches[-1]["QT"] == 2 and launches[-1]["CAUSAL"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@torch.inference_mode()
def test_decode_gqa_matches_separate_heads_bitwise(monkeypatch):
    pytest.importorskip("triton")
    from test_alpha_bplus import F
    from litgpt.log_kv_cache import LogStructuredKVCache
    from litgpt.log_kv_int8_attention import attention

    torch.manual_seed(31)
    shape = (1, 2, 2048, 128)
    phase = torch.randn(shape[2:], device="cuda")
    cache = LogStructuredKVCache(
        shape, shape, **(F | {"B_prime": 43}), ablation="dh_exact_first_all_on_demand", alpha_swap_policy="p3",
        dtype=torch.bfloat16, device="cuda", allocate_second_order=False, rope_n_elem=128,
        cos_cache=phase.cos(), sin_cache=phase.sin(),
    )
    # Leave the first split empty. Rotate two pages of the last cluster.
    assert (cache.K_max - 1) * cache.L_alloc * cache.B > 512
    cache.level_w[:, :, -1].random_(0, 8)
    cache._deferred_pages[:, :, -1, :2] = [1, 0]
    cache._deferred_pages_dirty = True
    cache.alpha_count = 5
    cache.alpha_pos[:, :5] = torch.arange(5, device="cuda")
    cache.alpha_valid[:, :4] = True
    for field in (cache.level_k, cache.level_v, cache.alpha_k_raw, cache.alpha_v):
        field.random_(-127, 128)
    for field in (cache.level_k_scale, cache.level_v_scale, cache.alpha_k_raw_scale, cache.alpha_v_scale):
        field.uniform_(0.005, 0.02)
    cache.recent_count = 3
    cache.recent_k.normal_()
    cache.recent_v.normal_()
    q = torch.randn(1, 8, 3, 128, dtype=torch.bfloat16, device="cuda")[:, :, 1:2]
    for tokens in (1, 2):
        k, v = torch.randn(2, 1, 2, tokens, 128, dtype=q.dtype, device=q.device)
        args = cache, q, k, v, 128**-0.5, tokens == 1
        monkeypatch.setenv("LOGKV_DECODE_GQA", "0")
        expected = attention(*args)
        monkeypatch.setenv("LOGKV_DECODE_GQA", "1")
        actual = attention(*args)
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
