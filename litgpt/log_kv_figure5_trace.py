"""Frozen Figure 5 replay. Only the original cache participates in model attention."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from litgpt.log_kv_figure4_trace import MemberTrace, snapshot


class PairedTrace:
    """Replay each P3 admission with independently permuted labels per KV group."""

    def __init__(self, cache, length, seed):
        self.semantic = MemberTrace(cache, length)
        # Share the model's RoPE tables, never the mutable ladder or host mirrors.
        replica = deepcopy(cache, {id(t): t for t in (cache.cos_cache, cache.sin_cache)})
        self.shuffled = MemberTrace(replica, length)
        self.rng = None if seed is None else np.random.default_rng(seed)
        self.changed = self.total = self.batches = 0

    def __enter__(self):
        with ExitStack() as stack:
            stack.enter_context(self.semantic)
            stack.enter_context(self.shuffled)
            stack.enter_context(patch.object(self.semantic.cache, "_semantic_attach_commit", self._commit))
            self.hooks = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.hooks.close()

    def _commit(self, assign, order, counts, k_raw, v, positions, positions_host, *, record, group=None):
        args = order, counts, k_raw, v, positions, positions_host
        self.semantic._commit(assign, *args, record=record, group=group)
        permuted = assign.copy()
        valid = permuted[0, :, :counts[0]]
        original = assign[0, :, :counts[0]]
        if self.rng is not None:
            for row in valid:
                self.rng.shuffle(row)
            if not np.array_equal(np.sort(valid), np.sort(original)):
                raise ValueError("per-group cluster traffic changed")
        self.changed += np.count_nonzero(valid != original)
        self.total += valid.size
        self.batches += 1
        cache = self.shuffled.cache
        with cache._semantic_deferred_scalars():
            cache._semantic_attach_commit(permuted, *args, record=False)

    @staticmethod
    def _routes(trace):
        cache = trace.cache
        plan = cache._semantic_attention_plan()
        state = cache.get_attention_state(plan=plan)
        physical = plan[0]
        width = physical.size(-1)
        minima = cache.level_p_lo.flatten(2).gather(2, physical)
        for g, entries in enumerate(snapshot(cache)):
            pos, roots, mass = trace.member_roots(g, entries)
            valid = state.slot_valid[0, g, :width]
            lo = minima[0, g, valid].cpu().numpy()
            w = state.slot_w[0, g, :width][valid]
            if not np.array_equal(np.sort(lo), np.sort(entries[1])) or not np.array_equal(mass[lo], w.cpu().numpy()):
                raise ValueError("attention slots disagree with archive membership")
            # The read plan visits levels top-down, unlike the physical snapshot.
            local = np.empty_like(mass)
            local[lo] = np.arange(len(lo))
            index = torch.as_tensor(local[roots], device=w.device, dtype=torch.long)
            k, v = state.slot_k[0, g], state.slot_v[0, g]
            route = k[:width][valid], v[:width][valid], w.long(), index
            yield pos, route, k[width:], v[width:]

    def groups(self):
        """Yield sorted positions, common exact K/V, and both (K,V,mass,member index) tuples."""
        cache = self.semantic.cache
        length = self.semantic.batches.size
        exact_pos = torch.cat((cache.alpha_pos[cache.alpha_valid], cache.recent_pos[0, :cache.recent_count]))
        expected = np.flatnonzero(self.semantic.batches < 0)
        if cache.token_count != length or not np.array_equal(np.sort(exact_pos.cpu().numpy()), expected):
            raise ValueError("archive, exact pool and recent window must partition the prefix")
        exact_valid = torch.cat((cache.alpha_valid[0, :cache.alpha_count],
                                 cache.alpha_valid.new_ones(cache.recent_count)))
        for left, right in zip(self._routes(self.semantic), self._routes(self.shuffled), strict=True):
            pos, semantic, k, v = left
            other, shuffled, _, _ = right
            if not np.array_equal(pos, other):
                raise ValueError("paired archives cover different positions")
            if self.rng is None and not all(torch.equal(a, b) for a, b in zip(semantic, shuffled)):
                raise ValueError("identity replay differs from original archive")
            yield torch.as_tensor(pos, device=k.device), k[exact_valid], v[exact_valid], semantic, shuffled
