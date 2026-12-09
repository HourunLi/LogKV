"""Matched inference backends and phase counters for the Multikey probe."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from litgpt.log_kv_recenter import CopyPoolRecenter
from unused.niah_retention import observe_prefill


@contextmanager
def recenter_probe(model, caches, prompt_length, *, enabled):
    stats = Counter()
    states = []

    def start_decode():
        for state in states:
            state.phase = "decode"

    def restore_positions(cache):
        cache.alpha_pos = cache.alpha_pos.to(torch.int64)

    with ExitStack() as stack:
        for cache in caches:
            stack.enter_context(patch.object(cache, "semantic_pack_backend", "torch"))
            stack.enter_context(patch.object(cache, "_copy_recenter_compare", True))
        if enabled:
            for cache in caches:
                state = CopyPoolRecenter(cache)
                states.append(state)
                # Keep positions and owners in the original eight bytes per slot.
                stack.callback(restore_positions, cache)
                cache.alpha_pos = cache.alpha_pos.to(torch.int32)
                stack.enter_context(patch.object(cache, "_copy_recenter", state))
            stack.enter_context(observe_prefill(model, prompt_length, start_decode))
        yield stats
        for state in states:
            stats.update(state.stats)
