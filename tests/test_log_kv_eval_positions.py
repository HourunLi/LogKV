"""Shared position validation on the direct INT8, exact-first evaluation path."""
from unittest.mock import patch

import pytest
import torch

from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache
from litgpt.model import CausalSelfAttention, GPT
from test_alpha_bplus import F


def _model(device="cpu", batch=1):
    torch.manual_seed(53)
    model = GPT(Config(block_size=128, n_layer=3, n_embd=64, n_head=2, head_size=128, n_query_groups=2,
                       vocab_size=41, padding_multiple=1, rotary_percentage=1.)).eval().to(device)
    if device == "cuda":
        model.bfloat16()
    model.set_alpha_span_boundary_ids([0, 3, 7])
    model.set_log_kv_cache(batch_size=batch, device=device, prefill_block=8, second_order_scale=0., **F,
                           alpha_swap_policy="p3", ablation="dh_exact_first_all_on_demand", sink_tokens=2)
    return model


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("batch", [1, 2])
@torch.no_grad()
def test_shared_positions_match_prefill_pending_decode(monkeypatch, device, batch):
    models = [_model(device, batch), _model(device, batch)]
    ids = torch.randint(41, (batch, 48), device=device)
    checks = CausalSelfAttention._assert_log_kv_input_pos_contiguous
    positions = LogStructuredKVCache._semantic_input_positions_host
    start = 0
    counts = [[0, 0], [0, 0]]
    for n in (17, 12, 1, 1, 1):
        pos = torch.arange(start, start + n, device=device)
        if batch > 1:
            pos = pos.expand(batch, -1)
        outputs = []
        for i, model in enumerate(models):
            if i:
                monkeypatch.setenv("LOGKV_EVAL_SHARED_POS", "1")
            else:
                monkeypatch.delenv("LOGKV_EVAL_SHARED_POS", raising=False)
            with (
                patch.object(CausalSelfAttention, checks.__name__, autospec=True, side_effect=checks) as checked,
                patch.object(LogStructuredKVCache, positions.__name__, autospec=True, side_effect=positions) as host,
            ):
                outputs.append(model(ids[:, start:start + n], input_pos=pos))
            counts[i][0] += checked.call_count
            counts[i][1] += sum(call.args[2] is not None for call in host.call_args_list)
        start += n
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        for a, b in zip(*(m.transformer.h for m in models), strict=True):
            x, y = a.attn.kv_cache, b.attn.kv_cache
            assert x.token_count == y.token_count == start - start % 2
            assert x.recent_count == y.recent_count and x._recent_pos_host == y._recent_pos_host
            assert x._alpha_positions == y._alpha_positions and x._semantic_n_total == y._semantic_n_total
            torch.testing.assert_close(dict(x.named_buffers()), dict(y.named_buffers()), atol=0, rtol=0)
            torch.testing.assert_close(a.attn._log_kv_pending, b.attn._log_kv_pending, atol=0, rtol=0)
    # Five forwards and seven commits per layer. No explicit positions reach the host on the shared path.
    assert counts == [[15, 21], [5, 0]]


@torch.no_grad()
def test_shared_positions_reject_invalid_appends(monkeypatch):
    monkeypatch.setenv("LOGKV_EVAL_SHARED_POS", "1")
    model = _model(batch=2)
    ids = torch.ones((2, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="per-sample input_pos"):
        model(ids, input_pos=torch.tensor([[0, 1, 2], [1, 2, 3]]))
    with pytest.raises(ValueError, match="append-only contiguous"):
        model(ids, input_pos=torch.tensor([0, 2, 3]))
    model(ids, input_pos=torch.arange(3))
    with pytest.raises(ValueError, match="Expected 3..3"):
        model(ids[:, :1], input_pos=torch.tensor([2]))
    last = model.transformer.h[-1].attn
    last._log_kv_pending = None
    with pytest.raises(ValueError, match="Expected 2..2"):
        model(ids[:, :1], input_pos=torch.tensor([3]))
    assert all(b.attn.kv_cache.token_count == 2 for b in model.transformer.h)
    with pytest.raises(ValueError, match="Expected 2..2"):
        last(model.transformer.wte(ids[:, :1]), model.cos[None, 3:4], model.sin[None, 3:4],
             input_pos=torch.tensor([3]))
    model.reset_log_kv_cache()
    model.transformer.h[0].attn.kv_cache.max_seq_length = 1
    with pytest.raises(RuntimeError, match="token overflow"):
        model(ids[:, :2], input_pos=torch.arange(2))


@pytest.mark.parametrize("training", [True, False])
def test_shared_positions_disabled_outside_inference(monkeypatch, training):
    monkeypatch.setenv("LOGKV_EVAL_SHARED_POS", "1")
    model = _model().train(training)
    checks = CausalSelfAttention._assert_log_kv_input_pos_contiguous
    with torch.set_grad_enabled(not training), patch.object(
        CausalSelfAttention, checks.__name__, autospec=True, side_effect=checks
    ) as checked:
        out = model(torch.ones((1, 2), dtype=torch.long), input_pos=torch.arange(2))
        if not training:
            out.sum().backward()
            assert model.transformer.wte.weight.grad is not None
    assert checked.call_count == model.config.n_layer
