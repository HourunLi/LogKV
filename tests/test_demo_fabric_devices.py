"""Check actual Fabric topology arguments without importing training dependencies."""

import ast
import sys
from pathlib import Path
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("low_memory,expected", [(False, "SHARD_GRAD_OP"), (True, "FULL_SHARD")])
def test_fsdp_memory_policy_preserves_block_checkpointing(low_memory, expected):
    from lightning.fabric.strategies import FSDPStrategy

    tree = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    call = next(node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FSDPStrategy")
    scope = dict(FSDPStrategy=FSDPStrategy, fsdp_low_memory=low_memory, activation_checkpointing=True,
                 Block=type("Block", (), {}), timedelta=timedelta)
    strategy = eval(compile(ast.Expression(call), "demo.py", "eval"), scope)
    assert strategy.sharding_strategy.name == expected
    assert strategy._activation_checkpointing_kwargs["auto_wrap_policy"]._module_classes == {scope["Block"]}


def test_fabric_devices_follow_launcher():
    source = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    fabric = next(
        node for node in ast.walk(source)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "L" and node.func.attr == "Fabric"
    )
    topology = {kw.arg: compile(ast.Expression(kw.value), "demo.py", "eval")
                for kw in fabric.keywords if kw.arg in ("devices", "num_nodes")}
    for env, configured, expected in [
        ({}, 1, (1, 1)),
        ({}, 4, (4, 1)),
        ({"LOCAL_WORLD_SIZE": "2", "GROUP_WORLD_SIZE": "1", "WORLD_SIZE": "2"}, 8, (2, 1)),
        ({"LOCAL_WORLD_SIZE": "4", "GROUP_WORLD_SIZE": "1", "WORLD_SIZE": "4"}, 8, (4, 1)),
        ({"LOCAL_WORLD_SIZE": "8", "GROUP_WORLD_SIZE": "1", "WORLD_SIZE": "8"}, 1, (8, 1)),
        ({"LOCAL_WORLD_SIZE": "8", "GROUP_WORLD_SIZE": "2", "WORLD_SIZE": "16"}, 1, (8, 2)),
        ({"LOCAL_WORLD_SIZE": "8", "GROUP_WORLD_SIZE": "4", "WORLD_SIZE": "32"}, 1, (8, 4)),
        ({"LOCAL_WORLD_SIZE": "1", "GROUP_WORLD_SIZE": "1", "WORLD_SIZE": "1"}, 8, (1, 1)),
    ]:
        scope = {"os": SimpleNamespace(environ=env), "num_devices": configured}
        devices, nodes = (eval(topology[key], scope) for key in ("devices", "num_nodes"))
        assert (devices, nodes) == expected
        if "WORLD_SIZE" in env:
            assert devices * nodes == int(env["WORLD_SIZE"])


def _batch_setup(scope):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    start = next(index for index, node in enumerate(main.body)
                 if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "launch")
    stop = next(index for index, node in enumerate(main.body)
                if any(isinstance(child, ast.Constant) and child.value == "Tensorboard root:"
                       for child in ast.walk(node)))
    scope.update(_o=lambda name, default: default, ulysses_selection_size=None)
    scope.setdefault("ulysses_size", 1)
    exec(compile(ast.Module(body=main.body[start + 1:stop], type_ignores=[]), "demo.py", "exec"), scope)


@pytest.mark.parametrize("world_size,expected", [(1, 32), (2, 16), (4, 8), (8, 4)])
def test_accumulation_preserves_global_batch(world_size, expected):
    fabric = SimpleNamespace(world_size=world_size, print=Mock())
    scope = dict(fabric=fabric, global_batch_size=32, micro_batch_size=1, use_fsdp=False, fsdp_low_memory=False)
    _batch_setup(scope)
    assert scope["gradient_accumulation_steps"] == expected
    assert expected * world_size * scope["micro_batch_size"] == scope["global_batch_size"]
    log = fabric.print.call_args.args[0]
    assert f"world_size={world_size}" in log and "micro_batch_size=1" in log
    assert "global_batch_size=32" in log and f"gradient_accumulation_steps={expected}" in log


@pytest.mark.parametrize("global_batch,micro_batch,world_size,error", [
    (33, 1, 8, "must be divisible"),
    (4, 1, 8, "must be divisible"),
    (32, 3, 4, "must be divisible"),
    (0, 1, 1, "positive integers"),
    (-32, 1, 1, "positive integers"),
    (32, 0, 1, "positive integers"),
    (32, -1, 1, "positive integers"),
    (32.0, 1, 1, "positive integers"),
    (32, 1.5, 1, "positive integers"),
    (True, 1, 1, "positive integers"),
])
def test_invalid_batches_fail_before_model_loading(global_batch, micro_batch, world_size, error):
    scope = dict(fabric=SimpleNamespace(world_size=world_size, print=Mock()),
                 global_batch_size=global_batch, micro_batch_size=micro_batch, use_fsdp=False, fsdp_low_memory=False)
    with pytest.raises(ValueError, match=error):
        _batch_setup(scope)


@pytest.mark.parametrize("world_size,global_batch,accumulation", [(8, 1, 1), (32, 8, 2), (64, 8, 1)])
def test_ulysses_dense_batch_and_logkv_guard(monkeypatch, world_size, global_batch, accumulation):
    groups = world_size // 8
    make_group = Mock(return_value=SimpleNamespace(groups=groups))
    monkeypatch.setitem(sys.modules, "litgpt.ulysses", SimpleNamespace(Ulysses=make_group))
    scope = dict(fabric=SimpleNamespace(world_size=world_size, print=Mock()), ulysses_size=8,
                 config_obj=SimpleNamespace(n_query_groups=8), context_length=262144,
                 use_fsdp=True, fsdp_low_memory=True, global_batch_size=global_batch, micro_batch_size=1,
                 log_kv_dense_mode=True, log_kv_shared_tier=False, log_kv_alpha_exact_tokens=0,
                 log_kv_surprisal_precomputed=None, data_mix_yaml=None)
    _batch_setup(scope)
    make_group.assert_called_once_with(8, 8)
    assert scope["gradient_accumulation_steps"] == accumulation
    for change in (dict(log_kv_dense_mode=False), dict(context_length=262143), dict(data_mix_yaml="mix.yaml"),
                   dict(log_kv_alpha_exact_tokens=1), dict(log_kv_surprisal_precomputed="cache")):
        with pytest.raises(ValueError, match="Ulysses requires"):
            _batch_setup({**scope, **change})
    make_group.assert_called_once()
