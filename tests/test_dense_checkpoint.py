from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from torch.utils._python_dispatch import TorchDispatchMode

from litgpt.config import Config
from litgpt.dense_checkpoint import enable_flash_reuse, flash_result_bytes
from litgpt.model import Block, GPT


class _CountFlash(TorchDispatchMode):
    def __init__(self):
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
                    torch.ops.aten._scaled_dot_product_flash_attention.default):
            self.calls += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires BF16 CUDA"))])
def test_checkpoint_reuses_only_flash_results_with_sufficient_memory(device):
    production = Config.from_name("Qwen3-8B-Base", block_size=262144)
    cost = flash_result_bytes(production, 1, 8)
    assert cost == 36 * (256 + 4) * 2**20
    torch.manual_seed(27)
    # CPU SDPA only dispatches to Flash with matching Q/K head counts.
    cfg = Config.from_name("Qwen3-8B-Base", n_layer=2, block_size=64, n_embd=128, head_size=128,
                           n_head=4, n_query_groups=4 if device == "cpu" else 1,
                           intermediate_size=192, vocab_size=97, padded_vocab_size=97)
    base = GPT(cfg).to(device, dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    base.set_ulysses(SimpleNamespace(size=1, sequence_to_heads=lambda q, k, v: (q, k, v),
                                    heads_to_sequence=lambda output: output))
    tokens = torch.randint(97, (1, 64), device=device)

    def run(room):
        model = deepcopy(base)
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
        layers = enable_flash_reuse(model, Block, cost, room)
        assert layers == (2 if room >= 2 * cost else 0)
        with _CountFlash() as counter:
            output = model(tokens)
            output.float().square().mean().backward()
        assert counter.calls == 2 * cfg.n_layer - layers
        return output.detach(), [p.grad for p in model.parameters()]

    normal = run(2 * cost - 1)
    reuse = run(2 * cost)
    torch.testing.assert_close(reuse, normal, rtol=0 if device == "cpu" else .02, atol=0 if device == "cpu" else 1e-4)
