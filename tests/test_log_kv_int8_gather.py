from unittest.mock import patch

import pytest
import torch

from litgpt.log_kv_cache import _fused_on, _triton_updates
from litgpt.log_kv_int8 import ladder_rows
from litgpt.log_kv_shared import _int8_fields, _move_int8_rows
from test_alpha_bplus import cache_for
from test_log_kv_ablations import EXACT_ALL, LADDER_FIELDS, block128


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("flag", ["LOGKV_FUSED_LADDER_READ", "LOGKV_FUSED_LADDER_MOVE"])
@torch.inference_mode()
def test_private_beta_gather_matches_rolls(monkeypatch, flag):
    monkeypatch.delenv("LOGKV_FUSED_LADDER_READ", raising=False)
    monkeypatch.delenv("LOGKV_FUSED_LADDER_MOVE", raising=False)
    caches = [cache_for(DEVICE, alpha_swap_policy="p3", ablation=EXACT_ALL, cluster_k_max=2) for _ in range(2)]
    block = block128(range(45), DEVICE)
    block[0].normal_(generator=torch.Generator(device=DEVICE).manual_seed(17))
    start = 0
    for stop in (24, 25, 28, 45):
        rows = tuple(x[start:stop] if x is not None else None for x in block)
        for enabled, cache in enumerate(caches):
            if enabled:
                monkeypatch.setenv(flag, "1")
            else:
                monkeypatch.delenv(flag, raising=False)
            with patch("litgpt.log_kv_shared.ladder_rows", wraps=ladder_rows) as read, \
                 patch("litgpt.log_kv_shared._move_int8_rows", wraps=_move_int8_rows) as move:
                cache._semantic_append_entries_batched([(0, 0, 0)], [stop - start], rows)
            if stop == 25:  # First partial roll needs exactly two rows.
                fused = _fused_on(cache.level_k) and _triton_updates() is not None
                assert read.call_count == (0 if enabled and fused and flag == "LOGKV_FUSED_LADDER_READ" else 1)
                assert (move.call_args.args[4] is not None) == bool(enabled and fused and flag == "LOGKV_FUSED_LADDER_MOVE")
        for name in LADDER_FIELDS:
            assert torch.equal(getattr(caches[0], name), getattr(caches[1], name)), name
        start = stop


@torch.inference_mode()
def test_overlapping_private_move_preserves_raw_bytes():
    cache = cache_for(DEVICE, alpha_swap_policy="p3", ablation=EXACT_ALL, B_prime=32)
    fields = cache._semantic_flat_level_fields()
    data = [x for x in _int8_fields(cache, fields) if x is not None]
    torch.manual_seed(72)
    for x in data:
        if x.dtype == torch.bool:
            x.random_(0, 2)
        else:
            x.view(torch.uint8).random_(0, 256)
    fused = _triton_updates() if _fused_on(fields[0]) else None
    # Cross a 256-row block boundary, then reverse direction. Both moves overlap.
    for a, b in ((7, 0), (0, 7)):
        ranges = ([(a, a + 259)], [(b, b + 259)])
        move, keep = cache._semantic_index_tensors(fields[0].device, *ranges)
        expected = [x.clone() for x in data]
        for x in expected:
            x.index_copy_(0, keep, x.index_select(0, move))
        _move_int8_rows(cache, fields, move, keep, fused, ranges)
        for x, ref in zip(data, expected, strict=True):
            assert torch.equal(x.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("dest", [[(0, 3), (2, 4)], [(-1, 4)], [(100000, 100005)]])
def test_private_move_checks_host_bounds_and_unique_destinations(dest):
    cache = cache_for(alpha_swap_policy="p3", ablation=EXACT_ALL)
    fields = cache._semantic_flat_level_fields()
    ranges = ([(0, 5)], dest)
    move, keep = cache._semantic_index_tensors(fields[0].device, *ranges)
    with pytest.raises(ValueError, match="invalid or overlapping"):
        _move_int8_rows(cache, fields, move, keep, object(), ranges)


@torch.inference_mode()
def test_gather_int8_rows_matches_indexing():
    cache = cache_for(DEVICE, alpha_swap_policy="p3", ablation=EXACT_ALL)
    if not _fused_on(cache.level_k) or _triton_updates() is None:
        pytest.skip("requires CUDA Triton or TRITON_INTERPRET=1 LOGKV_TRITON_CPU=1")
    fields = cache._semantic_flat_level_fields()
    torch.manual_seed(74)
    for field in fields:
        if field is not None:
            if field.dtype == torch.bool:
                field.random_(0, 2)
            else:
                field.random_(-127, 128)
    fields[10].add_(2**42)
    for scale in (cache.level_k_scale, cache.level_v_scale):
        scale.uniform_(0, 2)
        scale.view(-1, 4)[0].zero_()
    idx = torch.tensor([2, 0, len(fields[0]) - 1, 7, 7, 18, 1, 2, 10], device=DEVICE)
    for indices in (idx, idx[:0], idx[::2], [1, -1], torch.tensor([-1, 0], device=DEVICE)):
        ranges = [(i, i + 1) for i in (indices if isinstance(indices, list) else indices.tolist())]
        expected = ladder_rows(cache, fields, indices)
        actual = _triton_updates()._gather_private_rows(cache, fields, indices, ranges)
        for a, b in zip(expected, actual, strict=True):
            if a is None:
                assert b is None
            else:
                assert a.shape == b.shape and a.dtype == b.dtype
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
