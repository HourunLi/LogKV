"""Opt-in, single-rank P1 diagnostics. No sampling, synchronization or file IO in normal runs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def emit(name, row):
    root = Path(os.environ["LOGKV_P1_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / (name + ".jsonl")).open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def record_prompt(tokens):
    data = tokens.detach().cpu().numpy().astype("<i8", copy=False).tobytes()
    emit("prompts", dict(tokens=tokens.numel(), sha256=hashlib.sha256(data).hexdigest()))


def decision(winner, direct, nearest, s_winner, best, second, near_sq, next_sq, attach, seed, prior):
    return dict(winner=int(winner), direct=bool(direct), nearest=int(nearest),
                cost_gap=float(second - best) if np.isfinite(second) else None,
                nearest_sq_gap=float(next_sq - near_sq) if np.isfinite(next_sq) else None,
                admission_slack=float(s_winner - attach), seed_slack=float(prior - seed))


def compare_attach(plan, replay, actual, order, counts, positions, alive, scales, attach, seed):
    """Observe the frozen pre-commit state. Neither alternate output is committed."""
    import torch

    trace = {}
    reference = plan(trace=trace).cpu().numpy()
    no_fps = plan(seeds=0).cpu().numpy()
    valid = np.arange(actual.shape[-1])[None, None, :] < counts[:, None, None]
    diff = np.argwhere(valid & (reference != actual))
    out = dict(torch_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
               mismatches=len(diff), no_fps_mismatches=int(np.count_nonzero(valid & (no_fps != reference))),
               reasons={}, details=[])
    if not len(diff):
        return out

    # Trace a second launch so the original kernel and its readback stay untouched.
    # Do not interpret the extra fields if instrumenting the kernel changed decisions.
    debug = torch.empty((*actual.shape, 8), device=scales.device, dtype=torch.float32)
    out["replay_exact"] = np.array_equal(replay(debug).cpu().numpy(), actual)
    if not out["replay_exact"]:
        return out
    fields = debug.cpu().numpy()
    data = {k: v.detach().cpu().numpy() for k, v in trace.items()}
    attach_r2 = (attach * scales).cpu().numpy()
    seed_r2 = (seed * scales).cpu().numpy()
    for b, g, j in diff.tolist():
        # winner/direct use raw token offsets, cdist and Triton use sorted slots.
        t = order[b, j]
        a, s = attach_r2[b, g], seed_r2[b, g]
        top = np.sort(data["cost"][b, g, t])[:2]
        near = np.sort(data["distances"][b, g, j])[:2] ** 2
        ref = decision(data["winner"][b, g, t], data["direct"][b, g, t], data["nearest"][b, g, j],
                       data["s_winner"][b, g, t], *top, *near, a, s, data["prior"][b, g, j])
        row = fields[b, g, j]
        fused = decision(*row, a, s, row[6])
        c, d = int(reference[b, g, j]), int(actual[b, g, j])
        if not alive[b, g, c]:
            reason = "torch_opened"
        elif ref["direct"] != fused["direct"]:
            reason = "admission"
        elif ref["direct"]:
            reason = "winner"
        else:
            reason = "nearest"
        out["reasons"][reason] = out["reasons"].get(reason, 0) + 1
        if len(out["details"]) < 8:
            out["details"].append(dict(b=b, g=g, pos=int(positions[b, t]), reason=reason,
                                       torch_assign=c, triton_assign=d, torch=ref, triton=fused))
    return out


def dispatch(cache, path, alive, assign, counts, positions, seconds, device, *, comparison=None, loads=None):
    """Called after normal host readback. Duration includes route decision and readback, not commit."""
    valid = np.arange(assign.shape[2])[None, None, :] < counts[:, None, None]
    if np.any(valid & ((assign < 0) | (assign >= cache.K_max))) or np.any(~valid & (assign != -1)):
        raise ValueError("invalid committed assignment")
    b, g, t = np.where(np.broadcast_to(valid, assign.shape))
    after = alive.copy()
    after[b, g, assign[b, g, t]] = True
    free = ~alive.all(-1) & (counts[:, None] > 0)
    opened = (after & ~alive).sum(-1)
    event = dict(layer=cache._p1_layer, path=path, device=str(device),
                 interpreter=os.environ.get("TRITON_INTERPRET") == "1",
                 start=int(positions.min()), lanes=int(alive.shape[0]*alive.shape[1]),
                 free=int(free.sum()), mixed=bool(free.any() and not free.all()),
                 opened=int(opened.sum()), zero_with_free=int((free & (opened == 0)).sum()),
                 active_after=after.sum(-1).tolist(), valid=int(b.size), decision_ms=seconds*1000,
                 assignment_sha256=hashlib.sha256(assign.tobytes()).hexdigest())
    if comparison is not None:
        event["comparison"] = comparison
    if loads is not None:
        event["loads"] = loads
    emit("dispatch", event)
