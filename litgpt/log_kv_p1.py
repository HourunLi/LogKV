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


def dispatch(cache, path, alive, assign, counts, positions, seconds, device):
    """Called after normal host readback. Duration includes route decision and readback, not commit."""
    valid = np.arange(assign.shape[2])[None, None, :] < counts[:, None, None]
    if np.any(valid & ((assign < 0) | (assign >= cache.K_max))) or np.any(~valid & (assign != -1)):
        raise ValueError("invalid committed assignment")
    b, g, t = np.where(np.broadcast_to(valid, assign.shape))
    after = alive.copy()
    after[b, g, assign[b, g, t]] = True
    free = ~alive.all(-1) & (counts[:, None] > 0)
    opened = (after & ~alive).sum(-1)
    emit("dispatch", dict(layer=cache._p1_layer, path=path, device=str(device),
                          interpreter=os.environ.get("TRITON_INTERPRET") == "1",
                          start=int(positions.min()), lanes=int(alive.shape[0]*alive.shape[1]),
                          free=int(free.sum()), mixed=bool(free.any() and not free.all()),
                          opened=int(opened.sum()), zero_with_free=int((free & (opened == 0)).sum()),
                          active_after=after.sum(-1).tolist(), valid=int(b.size), decision_ms=seconds*1000,
                          assignment_sha256=hashlib.sha256(assign.tobytes()).hexdigest()))
