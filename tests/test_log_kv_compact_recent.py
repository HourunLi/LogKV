"""One physical recent window must preserve every exact-first flush and read."""
from unittest.mock import patch

import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.model import GPT
from test_alpha_bplus import F, cache_for


DEMAND = dict(ablation="dh_exact_first_all_on_demand", alpha_swap_policy="p3", sink_tokens=2)
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def _same_state(old, new):
    assert (old.token_count, old.recent_count, old.alpha_count) == (new.token_count, new.recent_count, new.alpha_count)
    assert old._alpha_positions == new._alpha_positions and old._alpha_spans == new._alpha_spans
    assert old._semantic_n_total == new._semantic_n_total
    assert old._deferred_depths == new._deferred_depths and old._borrowed_pages == new._borrowed_pages
    for name in ("_recent_pos_host", "_recent_span_ends"):
        assert [row[:new.recent_size] for row in getattr(old, name)] == getattr(new, name)
    for name, x in old.named_buffers():
        y = new.get_buffer(name)
        if name.startswith("recent_"):
            dim = 1 if name == "recent_pos" else 2
            x = x.narrow(dim, 0, new.recent_size)
            assert not y.narrow(dim, new.recent_count, new.recent_size - new.recent_count).count_nonzero()
        torch.testing.assert_close(x, y, atol=0, rtol=0, msg=name)
    a, b = (getattr(c, "_alpha_prefetch", None) for c in (old, new))
    assert (a is None) == (b is None)
    if a is not None:
        for ready in (a[-1], b[-1]):
            if ready is not None:
                ready.synchronize()
        assert a[2:5] == b[2:5]
        torch.testing.assert_close(a[-2], b[-2], atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_compact_recent_cache_and_bytes(monkeypatch, device):
    torch.manual_seed(123)
    monkeypatch.setattr(LogStructuredKVCache, "_route_overlap", False)
    monkeypatch.setattr(LogStructuredKVCache, "_alpha_prefetch_on_cpu", True)
    monkeypatch.delenv("LOGKV_COMPACT_RECENT", raising=False)
    old = cache_for(device, **DEMAND)
    monkeypatch.setenv("LOGKV_COMPACT_RECENT", "1")
    new = cache_for(device, **DEMAND)
    assert old.recent_capacity == 16 and new.recent_capacity == old.recent_size == new.recent_size == 8
    sizes = [sum(x.untyped_storage().nbytes() for name, x in c.named_buffers() if name.startswith("recent_"))
             for c in (old, new)]
    assert sizes == [2 * 8 * (3 * 2 * 128 * 4 + 8) * factor for factor in (2, 1)]
    counts = (3, 5, 8, 3, 7, 1, 5, 8, 8, 8, 8, 1, 8, 7, 6, 2, 8, 8)
    with patch.object(new, "_count_tokens", wraps=new._count_tokens) as count:
        for i, n in enumerate(counts):
            k, raw, v = torch.randn(3, 2, 2, n, 128, device=device)
            pos = torch.arange(old.token_count, old.token_count + n, device=device)
            ends = [[j % 3 == b for j in range(n)] for b in range(2)]
            for cache in (old, new):
                cache.add_recent(k, v, k_raw=raw, input_pos=(None, pos, pos.expand(2, -1))[i % 3], span_ends=ends)
            _same_state(old, new)
        assert [call.args[0] for call in count.call_args_list] == list(counts)
    assert old.token_count == sum(counts) and old.level_w.sum() > 0
    old.reset_parameters()
    new.reset_parameters()
    _same_state(old, new)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("together,window", [(False, 8), (True, 8), (True, 16)])
@torch.no_grad()
def test_compact_recent_prefill_decode_logits(monkeypatch, device, together, window):
    torch.manual_seed(53)
    monkeypatch.setattr(LogStructuredKVCache, "_route_overlap", False)
    monkeypatch.setattr(LogStructuredKVCache, "_alpha_prefetch_on_cpu", True)

    def configure(i):
        monkeypatch.setenv("LOGKV_COMPACT_RECENT", str(i))
        for flag in ("EVAL_SHARED_POS", "PREFILL_PAGE_PLAN", "ALPHA_PREFETCH_K_ONLY",
                     "FUSED_LADDER_READ", "FUSED_LADDER_MOVE", "DECODE_GQA"):
            monkeypatch.setenv("LOGKV_" + flag, str(i if together else 0))
        for flag in ("DIRECT_PAGE_PACK", "FUSED_LADDER_STORE"):
            monkeypatch.setenv("LOGKV_" + flag, str(i if window == 16 else 0))

    # With GQA and a prefix spanning several 512-token splits, also exercise the combined decode path.
    cfg = Config(block_size=512, n_layer=2, n_embd=64, n_head=8 if together else 2, head_size=128, n_query_groups=2,
                 vocab_size=41, padding_multiple=1, rotary_percentage=1.)
    models = [GPT(cfg).eval().to(device) for _ in range(2)]
    models[1].load_state_dict(models[0].state_dict())
    for i, model in enumerate(models):
        configure(i)
        if device == "cuda":
            model.bfloat16()
        model.set_alpha_span_boundary_ids([0, 3, 7])
        options = F | {"B_prime": 43} if together else F
        # The 4K experiment flushes twice the exact pool capacity. Compare layouts at the same schedule.
        options = options | dict(recent_size=window, semantic_flush_granularity=window)
        model.set_log_kv_cache(batch_size=1, device=device, prefill_block=window, second_order_scale=0., **options, **DEMAND)
    ids = torch.randint(41, (1, 128), device=device)
    start = 0
    for n in (19, 13, 65, 1, 1, 1, 1, 1, 1, 1, 1, 1):
        pos = torch.arange(start, start + n, device=device)
        logits = []
        for i, model in enumerate(models):
            configure(i)
            logits.append(model(ids[:, start:start + n], input_pos=pos))
        torch.testing.assert_close(*logits, atol=0, rtol=0)
        for a, b in zip(*(model.transformer.h for model in models), strict=True):
            _same_state(a.attn.kv_cache, b.attn.kv_cache)
            torch.testing.assert_close(a.attn._log_kv_pending, b.attn._log_kv_pending, atol=0, rtol=0)
        start += n


@torch.no_grad()
def test_compact_recent_guards_and_aliases(monkeypatch):
    monkeypatch.setenv("LOGKV_COMPACT_RECENT", "1")
    monkeypatch.setattr(LogStructuredKVCache, "_route_overlap", True)
    assert cache_for(**DEMAND).recent_capacity == 16
    monkeypatch.setattr(LogStructuredKVCache, "_route_overlap", False)
    assert cache_for(**DEMAND, semantic_flush_granularity=4).recent_capacity == 16
    assert cache_for(alpha_swap_policy="p3").recent_capacity == 16
    cache = cache_for(**DEMAND)
    k, raw, v = torch.randn(3, 2, 2, 8, 128)
    cache.add_recent(k, v, k_raw=raw, span_ends=[[True] * 8] * 2)
    with pytest.raises(ValueError, match="span boundaries"):
        cache.add_recent(k, v, k_raw=raw, span_ends=[[True]] * 2)
    with pytest.raises(ValueError, match="shape"):
        cache.add_recent(k, v[:, :, :-1], k_raw=raw, span_ends=[[True] * 8] * 2)
    with pytest.raises(ValueError, match="shape"):
        cache.add_recent(k, v, k_raw=raw.unsqueeze(-2), span_ends=[[True] * 8] * 2)
    assert cache.token_count == 8 and cache.alpha_count == 0
    # Cross-alias the current K and V. The first copy must not change the second input.
    cache.add_recent(cache.recent_v, cache.recent_k, k_raw=cache.recent_k_raw, span_ends=[[True] * 8] * 2)
    assert torch.equal(cache.recent_k, v) and torch.equal(cache.recent_v, k)
    assert torch.equal(cache.recent_k_raw, raw) and cache.token_count == 16
