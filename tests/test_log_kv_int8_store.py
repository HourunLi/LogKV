"""Opt-in writes to the private group-32 ladder."""
from unittest.mock import Mock, patch

import pytest
import torch

from litgpt.log_kv_cache import _fused_on, _triton_updates
from litgpt.log_kv_int8 import store_rows
from litgpt.log_kv_shared import _store_private
from test_alpha_bplus import cache_for
from test_log_kv_ablations import EXACT_ALL, LADDER_FIELDS, P3, block128


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FLAG = "LOGKV_FUSED_LADDER_STORE"


def test_store_requires_opt_in_and_inference(monkeypatch):
    cache = cache_for(**P3, ablation=EXACT_ALL)
    fields = cache._semantic_flat_level_fields()
    rows = block128(range(5), "cpu")
    dst = torch.arange(5)
    backend = Mock()
    with patch("litgpt.log_kv_cache._fused_on", return_value=True):
        monkeypatch.delenv(FLAG, raising=False)
        with torch.inference_mode():
            _store_private(cache, fields, dst, rows, backend, [(0, 5)])
        monkeypatch.setenv(FLAG, "1")
        with torch.enable_grad():
            _store_private(cache, fields, dst, rows, backend, [(0, 5)])
        backend._store_private_rows.assert_not_called()
        assert not cache.inference_kernels
        with torch.inference_mode():
            _store_private(cache, fields, dst, rows, backend, [(0, 5)])
        backend._store_private_rows.assert_called_once()
        assert cache.inference_kernels == {FLAG}


@torch.inference_mode()
def test_store_private_rolls(monkeypatch):
    ref, fast = [cache_for(DEVICE, **P3, ablation=EXACT_ALL, cluster_k_max=2) for _ in range(2)]
    rows = block128(range(45), DEVICE)
    rows[0].normal_(generator=torch.Generator(device=DEVICE).manual_seed(74))
    backend = _triton_updates() if _fused_on(fast.level_k) else None
    start = 0
    for stop in (24, 25, 28, 45):
        block = tuple(x[start:stop] if x is not None else None for x in rows)
        monkeypatch.delenv(FLAG, raising=False)
        ref._semantic_append_entries_batched([(0, 0, 0)], [stop - start], block)
        monkeypatch.setenv(FLAG, "1")
        with patch("litgpt.log_kv_shared.store_rows", wraps=store_rows) as eager:
            fast._semantic_append_entries_batched([(0, 0, 0)], [stop - start], block)
        assert eager.called == (backend is None)
        for name in LADDER_FIELDS:
            assert torch.equal(getattr(ref, name), getattr(fast, name)), name
        start = stop


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_store_rounding_scatter_and_tail(dtype, monkeypatch):
    ref, fast = [cache_for(DEVICE, **P3, ablation=EXACT_ALL) for _ in range(2)]
    if not _fused_on(fast.level_k) or _triton_updates() is None:
        pytest.skip("requires CUDA Triton or TRITON_INTERPRET=1 LOGKV_TRITON_CPU=1")
    monkeypatch.setenv(FLAG, "1")
    rows = list(block128(range(17), DEVICE))
    generator = torch.Generator(device=DEVICE).manual_seed(207)
    for i in (0, 1):
        x = torch.randn((17, 128), dtype=dtype, device=DEVICE, generator=generator)
        x[0].zero_()
        x[1, :32] = 0
        x[1, :7] = x.new_tensor([127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5])
        rows[i] = x
    rows[10].add_(2**42)
    rows[12][::2] = True
    spans = [(31, 38), (0, 10)]
    (dst,) = fast._semantic_index_tensors(fast.level_k.device, spans)
    store_rows(ref, ref._semantic_flat_level_fields(), dst, rows)
    with patch("litgpt.log_kv_shared.store_rows", side_effect=AssertionError("unexpected fallback")):
        _store_private(fast, fast._semantic_flat_level_fields(), dst, rows, _triton_updates(), spans)
    for name in LADDER_FIELDS:
        assert torch.equal(getattr(ref, name).view(torch.uint8), getattr(fast, name).view(torch.uint8)), name


@torch.inference_mode()
def test_store_rejects_unsafe_inputs():
    cache = cache_for(DEVICE, **P3, ablation=EXACT_ALL)
    fused = _triton_updates()
    if fused is None:
        pytest.skip("requires Triton")
    fields = cache._semantic_flat_level_fields()
    rows = list(block128(range(5), DEVICE))
    dst = torch.arange(5, device=DEVICE)
    store = fused._store_private_rows
    assert not store(cache, fields, dst, [rows[0].double(), *rows[1:]], [(0, 5)])
    assert not store(cache, fields, torch.arange(10, device=DEVICE)[::2], rows, [(0, 5)])
    for spans in ([(1, 4), (3, 5)], [(-1, 4)], [(0, 4)], [(len(fields[0]), len(fields[0]) + 5)]):
        with pytest.raises(ValueError, match="invalid or overlapping"):
            store(cache, fields, dst, rows, spans)
    rows[2] = fields[2][1:6]
    assert not store(cache, fields, dst, rows, [(0, 5)])
