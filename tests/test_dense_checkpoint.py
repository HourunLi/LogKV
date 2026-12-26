import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from torch.utils._python_dispatch import TorchDispatchMode

from litgpt.config import Config
from litgpt.dense_checkpoint import enable_flash_reuse, flash_result_bytes
from litgpt.log_kv_timing import logkv_begin_step, logkv_take_host_stats, logkv_timed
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


@pytest.mark.parametrize("wrapped", [True, False])
def test_smoke_keeps_a_single_backward_for_adam(wrapped):
    # Load the actual probe without initializing demo.py's BF16 global defaults or dataset dependencies.
    tree = ast.parse((Path(__file__).parents[1] / "demo.py").read_text())
    nodes = [n for n in tree.body if getattr(n, "name", "") in ("_probe_dense_flash", "_training_speed_metrics")]
    scope = dict(torch=torch, time=time, math=math, json=json, Block=Block,
                 logkv_begin_step=logkv_begin_step, logkv_take_host_stats=logkv_take_host_stats)
    exec(compile(ast.Module(nodes, []), "demo.py", "exec"), scope)
    cfg = Config.from_name("Qwen3-8B-Base", n_layer=2, block_size=32, n_embd=64, head_size=32,
                           n_head=2, n_query_groups=2, intermediate_size=96, vocab_size=64, padded_vocab_size=64)
    model = GPT(cfg).float()
    if wrapped:
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
    tokens = torch.arange(32).unsqueeze(0)
    optim = torch.optim.AdamW(model.parameters())
    fabric = Mock(device=torch.device("cpu"), world_size=1, global_rank=0)
    fabric.all_reduce.side_effect = lambda value, reduce_op: value
    monitor = Mock()
    monitor.sample.side_effect = [100, 300, 100, 200]
    passes = []

    def run():
        assert not optim.state and all(p.grad is None for p in model.parameters())
        loss = model(tokens).float().square().mean()
        loss.backward()
        passes.append([p.grad.clone() for p in model.parameters()])
        return loss.item()

    logkv_begin_step()
    with logkv_timed("data"):
        pass
    _, layers, info, data, _ = scope["_probe_dense_flash"](fabric, model, optim, cfg, monitor, run)
    logkv_take_host_stats()
    assert data["data_n"] == 1 and len(passes) == (3 if wrapped else 2)
    assert info["baseline"]["host_sampled_peak_bytes"] == 300
    if wrapped:
        assert layers == info["reuse"]["saved"] == info["reuse"]["reused"] == 2
        assert info["reuse"]["host_sampled_peak_bytes"] == 200
        assert info["speedup"] > 0
    else:
        assert not layers and "skipped" in info and "speedup" not in info
    torch.testing.assert_close([p.grad for p in model.parameters()], passes[0], atol=0, rtol=0)
    optim.step()
    assert all(state["step"].item() == 1 for state in optim.state.values())
