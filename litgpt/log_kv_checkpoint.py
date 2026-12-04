"""Bind routing logs to one non-reentrant Block checkpoint invocation.

The frame owns the op-log, CPU replay schedules, and optional routing updates.
It can also keep the attention output and its packing plans on the forward
device for recompute. Recompute contexts support retained-graph backward.
"""

from contextvars import ContextVar
from functools import partial
import os
import weakref

import torch

from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.utils.checkpoint import checkpoint

from litgpt.log_kv_timing import logkv_timed


_route_pass = ContextVar("logkv_checkpoint_route_pass", default=None)
_offload_routes = ContextVar("logkv_offload_routes", default=False)


class _RouteContext:
    def __init__(self, records, recompute, reuse_attention_output):
        self.records = records
        self.recompute = recompute
        self.reuse_attention_output = reuse_attention_output

    def __enter__(self):
        # A fresh cursor per entry supports repeated backward on the same graph.
        self.token = _route_pass.set([self.records, self.recompute, 0, self.reuse_attention_output])

    def __exit__(self, exc_type, exc, tb):
        state = _route_pass.get()
        _route_pass.reset(self.token)
        if not self.recompute and exc_type is not None:
            self.records.clear()
        # PyTorch may stop recompute early once saved tensors are restored.
        if self.recompute and exc_type is None and state[2] != len(self.records):
            raise RuntimeError("LogKV checkpoint recompute did not consume all routing records")


def logkv_checkpoint_contexts(*, reuse_attention_output=False):
    records = []
    return _RouteContext(records, False, reuse_attention_output), _RouteContext(records, True, reuse_attention_output)


_attention_reuse_contexts = partial(logkv_checkpoint_contexts, reuse_attention_output=True)


def checkpoint_route_replay(cache, signature):
    """Return the matching route log and optional saved attention during recompute."""
    state = _route_pass.get()
    if state is None:
        return None  # ordinary forward, outside an enabled checkpoint
    if not cache.semantic_clusters or cache.K_max <= 1:
        raise RuntimeError("LogKV checkpoint routing replay requires semantic clusters with K > 1")
    records, recompute, cursor, _ = state
    if not recompute:
        return None
    if cursor >= len(records):
        raise RuntimeError("LogKV checkpoint recompute has no matching routing record")
    cache_ref, expected, log, attention = records[cursor]
    if cache_ref() is not cache or signature != expected:
        raise RuntimeError("LogKV checkpoint routing record does not match this cache/input/configuration")
    if any(part is None for part in log):
        raise RuntimeError("LogKV checkpoint routing record is incomplete")
    state[2] += 1
    if len(log) == 5 and log[0].is_cuda:
        updates = log[4]
        if updates.tensors and updates.tensors[0].device.type == "cpu":
            with logkv_timed("checkpoint_reload"):
                log = (*log[:4], type(updates)(updates.flushes, [t.to(log[0].device) for t in updates.tensors]))
    return log, attention


def checkpoint_record_routes(cache, signature, log, *, attention_output=None, plan_tensors=()):
    state = _route_pass.get()
    if state is None or state[1]:
        return
    with logkv_timed("checkpoint_record"):
        if any(part is None for part in log):
            raise RuntimeError("LogKV checkpoint forward did not produce a complete routing record")
        attention = None
        if state[3]:
            if attention_output is None:
                raise RuntimeError("LogKV checkpoint forward did not produce an attention output")
            attention = (attention_output.detach(), tuple(plan_tensors))
        offload = _offload_routes.get() and len(log) == 5 and log[0].is_cuda
        if len(log) == 5 and os.environ.get("LOGKV_REPLAY_MEMORY") == "1" and int(os.environ.get("RANK", "0")) == 0:
            import psutil

            updates = log[4]
            sizes = [t.numel() * t.element_size() for t in updates.tensors]
            snapshot = sum(sizes[i] for flush in updates.flushes.values() for i in flush[2])
            device = log[0].device
            cuda_stats = "cuda_peak_bytes=0"
            if device.type == "cuda":
                free, total = torch.cuda.mem_get_info(device)
                cuda_stats = (f"cuda_peak_bytes={torch.cuda.max_memory_allocated(device)} "
                              f"cuda_peak_reserved_bytes={torch.cuda.max_memory_reserved(device)} "
                              f"cuda_free_bytes={free} cuda_total_bytes={total}")
            print(f"LogKV layer cache={id(cache)} snapshot_bytes={snapshot} "
                  f"other_tensor_bytes={sum(sizes) - snapshot} rss_bytes={psutil.Process().memory_info().rss} "
                  f"replay_device={'cpu' if offload else device.type} {cuda_stats}", flush=True)
        if offload:
            updates = log[4]
            updates.wait(log[0].device)
            log = (*log[:4], type(updates)(updates.flushes, [t.cpu() for t in updates.tensors]))
        state[0].append((weakref.ref(cache), signature, log, attention))


def _offload_checkpoint_inputs(fn, model_ref, offload_routes, *args, **kwargs):
    from torch.autograd.graph import save_on_cpu, saved_tensors_hooks
    token = _offload_routes.set(offload_routes)
    try:
        if model_ref is None:
            return fn(*args, **kwargs)
        model = model_ref()
        rope_storage = {(buf.device, buf.untyped_storage().data_ptr()) for buf in (model.cos, model.sin)}
        offload = save_on_cpu(pin_memory=True)

        def pack(tensor):
            if tensor.numel() and (tensor.device, tensor.untyped_storage().data_ptr()) in rope_storage:
                return tensor.device, tensor.detach()
            with logkv_timed("checkpoint_input_save"):
                return offload.pack_hook(tensor)

        def unpack(saved):
            if saved[0] == saved[1].device:
                return saved[1]
            with logkv_timed("checkpoint_input_reload"):
                return offload.unpack_hook(saved)

        with saved_tensors_hooks(pack, unpack):
            return fn(*args, **kwargs)
    finally:
        _offload_routes.reset(token)


def enable_logkv_checkpoint_replay(
    model, block_type, *, offload_inputs=False, offload_routes=None, input_gpu_layers=0, route_gpu_layers=0,
    reuse_attention_output=False,
):
    """Attach to existing Fabric/PyTorch wrappers, preserving checkpoint options."""
    updates = []
    blocks = [module for module in model.modules() if isinstance(module, block_type)]
    wrappers = [module for module in model.modules()
                if isinstance(module, CheckpointWrapper)
                and isinstance(module._checkpoint_wrapped_module, block_type)]
    if not blocks or len(wrappers) != len(blocks):
        raise RuntimeError("LogKV routing replay requires a checkpoint wrapper for every Block")
    if offload_routes is None:
        offload_routes = offload_inputs
    for name, count, offload in (("checkpoint_input", input_gpu_layers, offload_inputs),
                                 ("checkpoint_route", route_gpu_layers, offload_routes)):
        if type(count) is not int or not 0 <= count <= len(wrappers):
            raise ValueError(f"{name}_gpu_layers must be an integer between 0 and {len(wrappers)}")
        if count and not offload:
            raise ValueError(f"{name}_gpu_layers requires {name}_offload")
    for wrapper in wrappers:
        fn = wrapper.checkpoint_fn
        if not isinstance(fn, partial) or fn.func is not checkpoint or fn.keywords.get("use_reentrant") is not False:
            raise RuntimeError("LogKV routing replay requires the standard non-reentrant PyTorch checkpoint")
        options = dict(fn.keywords)
        if (options.get("context_fn") not in (None, logkv_checkpoint_contexts, _attention_reuse_contexts)
                or options.get("debug", False)):
            raise RuntimeError("LogKV routing replay cannot replace a custom/debug checkpoint context")
        options["context_fn"] = _attention_reuse_contexts if reuse_attention_output else logkv_checkpoint_contexts
        updates.append((wrapper, partial(fn.func, *fn.args, **options)))
    offload_model_ref = weakref.ref(model) if offload_inputs else None
    # Spread GPU placement across the forward pass, starting at the first block.
    gpu_input_indices = {i * len(wrappers) // input_gpu_layers for i in range(input_gpu_layers)}
    gpu_route_indices = {i * len(wrappers) // route_gpu_layers for i in range(route_gpu_layers)}
    for index, (wrapper, fn) in enumerate(updates):
        model_ref = None if index in gpu_input_indices else offload_model_ref
        route_on_cpu = offload_routes and index not in gpu_route_indices
        if model_ref is not None or route_on_cpu:
            fn = partial(_offload_checkpoint_inputs, fn, model_ref, route_on_cpu)
        wrapper.checkpoint_fn = fn
    return len(wrappers)
