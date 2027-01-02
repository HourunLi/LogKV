"""Split decode reduction keeps the original head layout with or without GQA."""
from inspect import signature
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

SOURCE = Path(__file__).parents[1] / "litgpt/log_kv_int8_attention.py"


@torch.inference_mode()
def test_decode_reduce_dispatch(monkeypatch):
    reduce = MagicMock()

    def jit(fn):
        if fn.__name__ != "_attention":
            return reduce if fn.__name__ == "_decode_reduce" else fn

        def launch(*args, **kwargs):
            params = signature(fn).bind(*args).arguments
            params["OUT"].fill_(1.)
            params["LSE"].zero_()

        kernel = MagicMock()
        kernel.__getitem__.return_value.side_effect = launch
        return kernel

    triton = SimpleNamespace(language=SimpleNamespace(constexpr=int), jit=jit, cdiv=lambda n, d: (n + d - 1) // d,
                             next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
        attention = runpy.run_path(str(SOURCE))["attention"]

    cache = MagicMock(n_groups=8, alpha_count=0, token_count=1024, recent_size=65536, recent_count=1024,
                      inference_kernels=set())
    cache.cos_cache = cache.sin_cache = torch.empty(1, 128)
    q = torch.empty(2, 32, 3, 128, dtype=torch.bfloat16)[:, :, 1:2]
    k = torch.empty(2, 8, 1, 128, dtype=q.dtype)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.delenv("LOGKV_FUSED_DECODE_REDUCE", raising=False)
    assert attention(cache, q, k, k, 128**-0.5, True).eq(1).all()
    reduce.__getitem__.assert_not_called()
    assert not cache.inference_kernels
    monkeypatch.setenv("LOGKV_FUSED_DECODE_REDUCE", "1")
    for gqa in ("0", "1"):
        monkeypatch.setenv("LOGKV_DECODE_GQA", gqa)
        tail = k.expand(-1, -1, 1 + int(gqa), -1)
        result = attention(cache, q, tail, tail, 128**-0.5, True)
        assert cache.inference_kernels == {"LOGKV_FUSED_DECODE_REDUCE"}
        reduce.__getitem__.assert_called_with((64, 4))
        partial, lse, out, chunks, block = reduce.__getitem__.return_value.call_args.args
        assert partial.shape == (3, *q.shape) and lse.shape == partial.shape[:-1]
        assert result is out and result.shape == q.shape and result.dtype == q.dtype
        assert (chunks, block) == (3, 4)
    reduce.reset_mock()
    for query in (q.float(), q.expand(-1, -1, 2, -1), q[..., :64]):
        attention(cache, query, k, k, 128**-0.5, True)
    cache.recent_count = 65536
    attention(cache, q, k, k, 128**-0.5, True)
    reduce.__getitem__.assert_not_called()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_decode_reduce_matches_fp32_reference(dtype):
    device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    triton = pytest.importorskip("triton")
    kernel = runpy.run_path(str(SOURCE))["_decode_reduce"]
    rng = torch.Generator(device=device).manual_seed(131)
    for chunks in (2, 3, 58, 75, 79, 92, 126, 128):
        partial = torch.randn(chunks, 1, 32, 1, 128, device=device, generator=rng)
        lse = torch.randn(*partial.shape[:-1], device=device, generator=rng)
        lse[0] = -torch.inf
        lse[:, :, 0] = -torch.inf
        lse[-1, :, 1] = 1e4
        lse[:, :, 2] -= 1e4
        partial.masked_fill_(lse[..., None].isneginf(), 0.)
        expected = (partial * lse.softmax(0).nan_to_num()[..., None]).sum(0)
        actual = torch.empty_like(expected, dtype=dtype)
        kernel[(32, 4)](partial, lse, actual, chunks, triton.next_power_of_2(chunks),
                        num_warps=4, enable_fp_fusion=False)
        assert actual[:, 0].eq(0).all()
        torch.testing.assert_close(actual.float(), expected, rtol=torch.finfo(dtype).eps, atol=2e-6)
