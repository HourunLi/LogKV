"""Per-process host counters, with optional CUDA event spans for selected steps.

CUDA spans include stream idle/wait time, not just kernel execution. Model-level
forward/backward spans contain the LogKV spans; never add the two sets together.
alpha_select covers span selection inside route (do not add that part to the
route total again) plus the post-flush score prefetch, which runs outside route.
The detailed route spans are inclusive too. In particular, route_commit can
contain route_shared_append, which can contain route_beta and route_update_record.
The host route_readback span includes the wait for previously queued GPU work.
"""

from collections import Counter
from contextlib import contextmanager
import os
import time
import warnings

import torch


CACHE_STAGES = ("route", "replay", "plan", "pack", "attn_fwd", "attn_bwd", "alpha_select", "ulysses",
                "checkpoint_record", "checkpoint_reload", "checkpoint_input_save", "checkpoint_input_reload",
                "replay_plan_build")
CACHE_PROFILE_STAGES = ("route_assign", "route_readback", "route_commit", "route_shared_append", "route_beta",
                        "route_shared_tier", "route_update_record", "replay_shared_append")
STEP_STAGES = ("data", "forward", "backward", "optimizer")
_ALL_STAGES = CACHE_STAGES + CACHE_PROFILE_STAGES + STEP_STAGES
HOST_STATS = {f"{stage}_{suffix}": 0 for stage in _ALL_STAGES for suffix in ("s", "n")}
_events = []
_device = None
_diagnostics = None


class _CacheDiagnostics:
    def __init__(self):
        self.cache = None
        self.rows = {phase: Counter() for phase in ("route", "replay")}
        self.tier_merges = {phase: [] for phase in self.rows}
        self.prefix_rows = []
        self.sync_sites = Counter()

    @contextmanager
    def warn_on_sync(self, phase):
        mode = torch.cuda.get_sync_debug_mode()
        warn_always = torch.is_warn_always_enabled()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            torch.set_warn_always(True)
            try:
                torch.cuda.set_sync_debug_mode("warn")
                yield
            finally:
                torch.cuda.set_sync_debug_mode(mode)
                torch.set_warn_always(warn_always)
        for warning in caught:
            if "called a synchronizing CUDA operation" in str(warning.message):
                self.sync_sites[phase, warning.filename, warning.lineno] += 1
            else:
                warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)

    def report(self):
        for phase, parts in self.tier_merges.items():
            if parts:
                self.rows[phase]["computed_rows"] += int(torch.count_nonzero(torch.cat(parts) >= 0).item())
        return {
            "rows": self.rows,
            "packed_prefix_rows_per_block": self.prefix_rows,
            "sync_warnings": [
                {"phase": phase, "file": file, "line": line, "calls": calls}
                for (phase, file, line), calls in sorted(self.sync_sites.items())
            ],
        }


def logkv_cache_diagnostics(cache):
    if _diagnostics is not None and cache.shared_tier:
        if _diagnostics.cache is None:
            _diagnostics.cache = cache
        if _diagnostics.cache is cache:
            return _diagnostics
    return None


def logkv_begin_step(*, profile_cuda=False, device=None):
    """Reset once per optimizer step, before its first accumulation micro-batch."""
    global _device, _diagnostics
    if _events:
        raise RuntimeError("consume LogKV CUDA timings before beginning another step")
    HOST_STATS.update(dict.fromkeys(HOST_STATS, 0))
    _device = torch.device(device) if profile_cuda else None
    if _device is not None and _device.type != "cuda":
        _device = None
        raise ValueError("log_kv_profile_steps requires a CUDA training device")
    _diagnostics = (_CacheDiagnostics() if _device is not None and os.environ.get("RANK", "0") == "0"
                    and os.environ.get("LOGKV_CACHE_DIAGNOSTICS") == "1" else None)


@contextmanager
def logkv_timed(stage, *, cuda=True, enabled=True):
    if not enabled or (_device is None and stage in CACHE_PROFILE_STAGES):
        yield
        return
    stream = start = end = None
    if cuda and _device is not None:
        stream = torch.cuda.current_stream(_device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        HOST_STATS[f"{stage}_s"] += time.perf_counter() - t0
        HOST_STATS[f"{stage}_n"] += 1
        if start is not None:
            end.record(stream)
            _events.append((stage, start, end))


def logkv_take_host_stats():
    """Consume counters; only selected profiling steps synchronize the GPU."""
    global _device, _diagnostics
    out = dict(HOST_STATS)
    out["cuda_profiled"] = _device is not None
    if _device is not None:
        torch.cuda.synchronize(_device)
        for stage in _ALL_STAGES:
            out[f"{stage}_cuda_s"] = 0.0
        for stage, start, end in _events:
            out[f"{stage}_cuda_s"] += start.elapsed_time(end) / 1000.0
    if _diagnostics is not None:
        out["cache_diagnostics"] = _diagnostics.report()
        _diagnostics = None
    # Compatibility for consumers of the old combined input-preparation metric.
    out["attn_s"] = out["plan_s"] + out["pack_s"]
    out["attn_n"] = out["pack_n"]
    _events.clear()
    _device = None
    HOST_STATS.update(dict.fromkeys(HOST_STATS, 0))
    return out
