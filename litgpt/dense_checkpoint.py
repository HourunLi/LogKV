"""Keep only fused FlashAttention results during Dense Ulysses block recomputation."""

from functools import partial

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


def flash_result_bytes(config, batch_size, ulysses_size):
    # One local BF16 output per query head plus the FP32 log-sum-exp used by backward.
    rows = batch_size * config.block_size * (config.n_head // ulysses_size)
    return config.n_layer * rows * (2 * config.head_size + 4)


def enable_flash_reuse(model, block_type, result_bytes, headroom, *, probe=None):
    """Leave at least half the measured spare capacity for workspaces and fragmentation."""
    if result_bytes * 2 > headroom:
        return 0
    wrappers = [m for m in model.modules() if isinstance(m, CheckpointWrapper)
                and isinstance(m._checkpoint_wrapped_module, block_type)]
    if not wrappers or len(wrappers) != sum(isinstance(m, block_type) for m in model.modules()):
        return 0
    for wrapper in wrappers:
        fn = wrapper.checkpoint_fn
        if (not isinstance(fn, partial) or fn.func is not checkpoint or fn.keywords.get("use_reentrant") is not False
                or fn.keywords.get("context_fn") is not None or fn.keywords.get("debug")):
            return 0
    ops = [torch.ops.aten._scaled_dot_product_flash_attention.default,
           torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default]
    def count_flash(ctx, op, *args, **kwargs):
        if op in ops:
            probe["reused" if ctx.is_recompute else "saved"] += 1
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    context = partial(create_selective_checkpoint_contexts, ops if probe is None else count_flash)
    for wrapper in wrappers:
        wrapper.checkpoint_fn = partial(wrapper.checkpoint_fn, context_fn=context)
    return len(wrappers)
