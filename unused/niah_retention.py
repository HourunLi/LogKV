"""Read the live copy pool and exact evidence positions at the end of prefill."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


def _snapshot(blocks, positions, targets, roles, events=()):
    cells = []
    for layer, block in enumerate(blocks):
        attn = block.attn
        cache = attn.kv_cache
        recent = set(cache._recent_pos_host[0][:cache.recent_count])
        if attn._log_kv_pending is not None:
            recent.update(attn._log_kv_pending[3].reshape(-1).tolist())
        singleton = cache.level_p_lo[0].masked_fill(cache.level_w[0] != 1, -1).flatten(1)
        for group in range(cache.n_groups):
            lane = cache._copy_pool_lane(0, group)
            pool_pos = cache.alpha_pos[lane].masked_fill(~cache.alpha_valid[lane], -1)
            masks = [torch.isin(targets, singleton[group]), torch.isin(targets, pool_pos)]
            masks.extend(event[layer, group] for event in events)
            ladder, pool, *history = [set(p for p, present in zip(positions, mask) if present)
                                      for mask in torch.stack(masks).tolist()]
            states = dict(exact=recent | ladder | pool, recent=recent, singleton=ladder, pool=pool)
            if events:
                offered, stored, removed = history
                states.update(nominated=offered, never_admitted=offered - stored, evicted=removed)
            cell = dict(layer=layer, group=group)
            for role, span in roles.items():
                cell[role] = {name: sorted(source & span) for name, source in states.items()}
            cells.append(cell)
    return cells


def snapshot_evidence(model, evidence):
    blocks = model.transformer.h
    roles = {role: set(span["positions"]) for role, span in evidence.items()}
    positions = sorted(set.union(*roles.values()))
    targets = torch.tensor(positions, device=blocks[0].attn.kv_cache.level_w.device)
    return _snapshot(blocks, positions, targets, roles)


@contextmanager
def observe_prefill(model, prompt_length, capture):
    seen, observed = 0, False

    def end_prefill(_, inputs, kwargs, _output):
        nonlocal seen, observed
        if not observed:
            seen += (inputs[0] if inputs else kwargs["idx"]).size(-1)
            if seen == prompt_length:
                capture()
                observed = True

    hook = model.register_forward_hook(end_prefill, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()
    if not observed:
        raise RuntimeError("retention diagnostic did not observe the end of prefill")


@contextmanager
def record_retention(model, prompt_length, evidence):
    """Record target nominations and actual slot overwrites using native commit and writes."""
    from litgpt import log_kv_copy_pool
    from litgpt.log_kv_cache import LogStructuredKVCache

    blocks = model.transformer.h
    cache = blocks[0].attn.kv_cache
    layers = {block.attn.kv_cache: i for i, block in enumerate(blocks)}
    roles = {role: set(span["positions"]) for role, span in evidence.items()}
    positions = sorted(roles["key"] | roles["value"])
    targets = torch.tensor(positions, device=cache.level_w.device)
    nominated, admitted, evicted = torch.zeros((3, len(blocks), cache.n_groups, len(positions)),
                                               dtype=torch.bool, device=targets.device)
    cells = []
    commit = log_kv_copy_pool.commit_candidates
    store = LogStructuredKVCache._store_copy_rows

    def observe_commit(cache):
        if not cells and cache in layers:
            for (_, group), chunks in cache._copy_candidates.items():
                candidates = torch.cat([chunk[0] for chunk in chunks])
                nominated[layers[cache], group] |= torch.isin(targets, candidates)
        return commit(cache)

    def observe_store(cache, batch, group, slots, positions, keys, values, scores):
        if not cells and cache in layers:
            lane = cache._copy_pool_lane(batch, group)
            old = cache.alpha_pos[lane][slots]
            replaced = cache.alpha_valid[lane][slots] & (old != positions)
            evicted[layers[cache], group] |= torch.isin(targets, old.masked_fill(~replaced, -1))
            admitted[layers[cache], group] |= torch.isin(targets, positions)
        return store(cache, batch, group, slots, positions, keys, values, scores)

    def capture():
        cells.extend(_snapshot(blocks, positions, targets, roles, (nominated, admitted, evicted)))

    with ExitStack() as stack:
        stack.enter_context(patch.object(log_kv_copy_pool, "commit_candidates", observe_commit))
        stack.enter_context(patch.object(LogStructuredKVCache, "_store_copy_rows", observe_store))
        stack.enter_context(observe_prefill(model, prompt_length, capture))
        yield cells


def summarize_retention(row, policy):
    result = row[policy]
    cells = result["retention"]
    counts = {}
    for role, span in row["evidence"].items():
        counts[role] = dict(full=sum(len(cell[role]["exact"]) == len(span["positions"]) for cell in cells),
                            **{name: sum(len(cell[role][name]) for cell in cells)
                               for name in ("nominated", "never_admitted", "evicted")})
    counts["full_key_and_value"] = sum(
        all(len(cell[role]["exact"]) == len(span["positions"]) for role, span in row["evidence"].items())
        for cell in cells
    )
    return dict(matches_previous=result["matches_previous"], cells=len(cells), **counts)
