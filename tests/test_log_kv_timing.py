"""Timing must separate replay/planning without synchronizing normal steps."""

from unittest.mock import Mock, patch
import ast
import inspect
import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from litgpt.log_kv_cache import LogStructuredKVCache, LogKVStreamTrainingAttention
import litgpt.log_kv_timing as timing


def test_profile_step_cli_list_is_not_parsed_as_a_scalar_int():
    source = ast.parse((Path(__file__).resolve().parents[1] / "utils.py").read_text())
    parse = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_coerce_cli_value")
    parse.returns = None
    scope = {"inspect": inspect, "yaml": yaml}
    exec(compile(ast.Module(body=[parse], type_ignores=[]), "utils.py", "exec"), scope)
    for annotation, value, expected in [
        ("list[int] | None", "[3,4,5]", [3, 4, 5]),
        ("list[int] | None", "null", None),
        ("list[bool]", "[true,false]", [True, False]),
        ("int", "3", 3),
        ("float", "0.5", .5),
    ]:
        param = inspect.Parameter("steps", inspect.Parameter.KEYWORD_ONLY, annotation=annotation, default=None)
        assert scope["_coerce_cli_value"](value, param) == expected


def test_host_counts_span_accumulation_and_reset_without_cuda_calls():
    cache = LogStructuredKVCache(
        (1, 2, 32, 8), (1, 2, 32, 8), B=3, recent_size=4,
        semantic_clusters=True, cluster_k_max=8, semantic_anchor_mode="mid",
        semantic_flush_granularity=4, allocate_second_order=False,
        cos_cache=torch.ones(32, 8), sin_cache=torch.zeros(32, 8), rope_n_elem=8,
    )
    with patch.object(torch.cuda, "Event", side_effect=AssertionError("normal step created a CUDA event")), \
            patch.object(torch.cuda, "synchronize", side_effect=AssertionError("normal step synchronized")):
        timing.logkv_begin_step()
        for _ in range(2):
            q = torch.randn(1, 4, 32, 8, requires_grad=True)
            k = torch.randn(1, 2, 32, 8, requires_grad=True)
            v = torch.randn_like(k, requires_grad=True)
            with timing.logkv_timed("forward"):
                y = LogKVStreamTrainingAttention.apply(q, k, v, cache, 8 ** -.5, 4, 0., k)
            with timing.logkv_timed("backward"):
                y.sum().backward()
        result = timing.logkv_take_host_stats()
        assert not result["cuda_profiled"]
        assert result["forward_n"] == result["backward_n"] == 2
        assert result["route_n"] == result["replay_n"] > 0
        assert result["plan_n"] == 16  # forward plans only; replay reuses them
        assert result["attn_fwd_n"] == 32  # forward and backward reconstruction
        assert result["attn_bwd_n"] == 16
        assert result["attn_s"] == result["plan_s"] + result["pack_s"]
        assert all(result[f"{stage}_n"] == 0 for stage in timing.CACHE_PROFILE_STAGES)
        inactive = {"alpha_select", "ulysses", "checkpoint_record", "checkpoint_reload",
                    "checkpoint_input_save", "checkpoint_input_reload"}
        assert all(result[stage + "_s"] > 0 for stage in timing.CACHE_STAGES if stage not in inactive)
        assert all(result[stage + "_n"] == 0 for stage in inactive)
        cleared = timing.logkv_take_host_stats()
        assert all(cleared[stage + "_n"] == 0 for stage in timing.CACHE_STAGES + timing.STEP_STAGES)


def test_cuda_events_are_consumed_once_at_step_end_and_disabled_afterwards():
    # Exercise lifecycle on CPU too; real CUDA event execution is checked below.
    events = []

    def event(**kwargs):
        result = Mock()
        result.elapsed_time.return_value = 12.5
        events.append(result)
        return result

    with patch.object(torch.cuda, "Event", side_effect=event), \
            patch.object(torch.cuda, "current_stream", return_value="stream"), \
            patch.object(torch.cuda, "synchronize") as sync:
        timing.logkv_begin_step(profile_cuda=True, device="cuda:0")
        for _ in range(2):
            with timing.logkv_timed("forward"):
                with timing.logkv_timed("plan"):
                    pass
        sync.assert_not_called()
        with pytest.raises(RuntimeError, match="consume"):
            timing.logkv_begin_step()
        result = timing.logkv_take_host_stats()
        sync.assert_called_once_with(torch.device("cuda:0"))
        assert len(events) == 8
        assert result["forward_cuda_s"] == result["plan_cuda_s"] == .025
        assert result["replay_cuda_s"] == 0
        for ev in events:
            ev.record.assert_called_once_with("stream")
        with timing.logkv_timed("pack"):
            pass
        assert len(events) == 8
        assert not timing.logkv_take_host_stats()["cuda_profiled"]
        assert sync.call_count == 1


@pytest.mark.parametrize("use_fsdp,low_memory", [(False, False), (False, True), (True, False), (True, True)])
def test_training_loop_profiles_global_steps_and_excludes_checkpoint_time(tmp_path, use_fsdp, low_memory):
    # Execute the actual training loop without loading datasets/model checkpoints.
    source = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    main = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    loop = next(node for node in main.body if isinstance(node, ast.While))
    clock, selections = [0.0], []

    def advance(seconds):
        clock[0] += seconds

    def begin(**kwargs):
        selections.append(kwargs["profile_cuda"])
        timing.logkv_begin_step(profile_cuda=kwargs["profile_cuda"], device="cuda:0")

    def forward(*args, **kwargs):
        with timing.logkv_timed("route_assign"):
            advance(1)
        return torch.tensor(1., requires_grad=True)

    def backward(loss):
        with timing.logkv_timed("replay_shared_append"):
            advance(2)

    def save(path, **kwargs):
        advance(100)
        return path

    fabric = Mock()
    fabric.device, fabric.global_rank, fabric.world_size = torch.device("cpu"), 0, 1
    fabric.no_backward_sync.side_effect = lambda *args, **kwargs: nullcontext()
    fabric.backward.side_effect = backward
    model = Mock(side_effect=forward)
    optimizer = Mock()
    optimizer.param_groups = [{"lr": 0.}]
    optimizer.step.side_effect = lambda: advance(3)
    step_stats = Mock()
    step_stats.averages.return_value = {}
    scope = dict(
        global_step=2, max_steps=4, training_finished=False, step_active=False,
        profile_steps={3}, micro_batch_idx=0, gradient_accumulation_steps=2,
        loader_iter=iter([torch.ones(1, 5)] * 4), context_length=4, data_epoch=1, num_epochs=1, synthetic_kit=None,
        log_kv_dense_mode=False, use_fsdp=use_fsdp, fsdp_low_memory=low_memory, ulysses=None, dense_ulysses=False,
        dense_flash_probe=False,
        fabric=fabric, model=model, optimizer=optimizer, step_stats=step_stats,
        log_kv_second_order_warmup_steps=0, log_kv_second_order_scale=0., entropy_chunk_size=4,
        get_log_kv_second_order_scale=lambda *args: 0., get_lr=lambda *args: .1,
        total_steps=4, warmup_steps=0, learning_rate=.1, min_lr=0.,
        time=SimpleNamespace(perf_counter=lambda: clock[0]), datetime=datetime,
        logkv_begin_step=begin, logkv_timed=timing.logkv_timed, logkv_take_host_stats=timing.logkv_take_host_stats,
        CACHE_STAGES=timing.CACHE_STAGES, CACHE_PROFILE_STAGES=timing.CACHE_PROFILE_STAGES, STEP_STAGES=timing.STEP_STAGES,
        save_ckpt=True, save_interval=3, save_path="unused", _unique_save_dir=lambda path: path,
        _save_training_checkpoint=save,
        torch=torch, json=json, run_start_step=2, run_time_s=0., run_tokens=0,
        log_kv_surprisal_precomputed=None, container_memory=Mock(finish=lambda: {"train/container_host_peak_bytes": 80}),
        speed_log_path=tmp_path / "training_metrics.jsonl",
    )
    speed_helper = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef) and node.name == "_training_speed_metrics")
    event = Mock()
    event.elapsed_time.return_value = 1.0
    with patch.object(torch.cuda, "Event", return_value=event), \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "synchronize"):
        exec(compile(ast.Module(body=[speed_helper, loop], type_ignores=[]), "demo.py", "exec"), scope)
    assert selections == [True, False]  # resumed global steps 3 and 4
    assert [call.kwargs["enabled"] for call in fabric.no_backward_sync.call_args_list] == (
        [False] * 4 if use_fsdp and low_memory else [True, False, True, False]
    )
    assert optimizer.step.call_count == 2  # Syncing each micro-batch must not increase optimizer updates.
    assert [call.args[0].item() for call in fabric.backward.call_args_list] == [0.5] * 4
    assert scope["global_step"] == 4 and not scope["step_active"]
    assert clock[0] == 218  # two 9-second steps plus two 100-second checkpoint writes
    for call in fabric.log_dict.call_args_list:
        metrics = call.args[0]
        assert metrics["train/step_host_s"] == 9
        assert metrics["train/step_forward_calls"] == metrics["train/step_backward_calls"] == 2
        assert metrics["train/step_optimizer_calls"] == 1
        assert metrics["train/tokens"] == 8  # Both micro-batches, not the configured global batch size.
        assert metrics["train/samples"] == 2
        assert metrics["train/tokens_per_sec"] == pytest.approx(8 / 9)
        assert metrics["train/tokens_per_sec_per_device"] == pytest.approx(8 / 9)
    rows = [json.loads(line) for line in scope["speed_log_path"].read_text().splitlines()]
    assert [row["step"] for row in rows] == [3, 4]
    for stage in ("route_assign", "replay_shared_append"):
        assert rows[0][f"train/logkv_{stage}_calls"] == 2
        assert rows[0][f"train/logkv_host_{stage}_s"] > 0
        assert rows[0][f"train/logkv_cuda_{stage}_s"] == pytest.approx(.002)
        assert f"train/logkv_{stage}_calls" not in rows[1]
    assert rows[-1]["train/run_time_s"] == 18
    assert rows[-1]["train/run_tokens"] == 16
    assert rows[-1]["train/container_host_peak_bytes"] == 80
    assert rows[-1]["run_start_step"] == 2


def test_training_speed_uses_actual_global_tokens_and_slowest_rank():
    source = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    helper = next(node for node in source.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_training_speed_metrics")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "demo.py", "exec"), scope)

    def reduce(value, reduce_op):
        if reduce_op == "sum":
            return value + value.new_tensor([12, 3])
        assert reduce_op == "max"
        return torch.maximum(value, value.new_tensor([4., 0., 0.]))

    fabric = SimpleNamespace(device=torch.device("cpu"), world_size=2, all_reduce=reduce)
    metrics = scope["_training_speed_metrics"](fabric, elapsed_s=2., tokens=8, samples=2)
    assert metrics["train/tokens"] == 20
    assert metrics["train/step_time_s"] == 4
    assert metrics["train/tokens_per_sec"] == 5
    assert metrics["train/tokens_per_sec_per_device"] == 2.5
    assert metrics["train/samples_per_sec"] == 1.25


def test_dense_headroom_uses_tightest_rank_and_peak_reservation():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "demo.py").read_text())
    helper = next(node for node in tree.body if getattr(node, "name", "") == "_training_speed_metrics")
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 30
    cuda.max_memory_reserved.return_value = 45
    cuda.memory_reserved.return_value = 40
    cuda.mem_get_info.return_value = (35, 80)
    scope = {"torch": SimpleNamespace(cuda=cuda, int64=torch.int64, float64=torch.float64,
                                     tensor=lambda values, **kw: torch.tensor(values, dtype=kw["dtype"]))}
    exec(compile(ast.Module([helper], []), "demo.py", "exec"), scope)

    def reduce(value, reduce_op):
        if reduce_op == "sum":
            return value * 2
        assert reduce_op == "max" and value.tolist() == [2., 30., 45., -30., 90.]
        return torch.maximum(value, value.new_tensor([1., 31., 50., -25., 95.]))

    fabric = SimpleNamespace(device=torch.device("cuda"), world_size=2, all_reduce=reduce)
    metrics = scope["_training_speed_metrics"](fabric, elapsed_s=2., tokens=8, samples=1,
                                               dense=True, monitor=SimpleNamespace(run_high=90))
    assert metrics["train/min_estimated_cuda_headroom_bytes"] == 25
    assert metrics["train/max_host_sampled_run_peak_bytes"] == 95
    assert metrics["train/peak_memory_reserved_bytes"] == 50


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_event_spans_cover_forward_and_backward():
    timing.logkv_begin_step(profile_cuda=True, device="cuda")
    x = torch.randn(128, 128, device="cuda", requires_grad=True)
    with timing.logkv_timed("attn_fwd"):
        y = x @ x
    with timing.logkv_timed("attn_bwd"):
        y.sum().backward()
    result = timing.logkv_take_host_stats()
    assert result["cuda_profiled"]
    assert result["attn_fwd_cuda_s"] > 0
    assert result["attn_bwd_cuda_s"] > 0
