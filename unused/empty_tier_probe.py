"""Probe K24 LongBench2 answer flips with paired BF16 attention or FP32 replay."""

import argparse
from contextlib import ExitStack
import inspect
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch


def answer(scores):
    return "ABCD"[max(range(4), key=lambda index: scores[index][0])]


def select_cases(paths, all_flips):
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    a, b = reports
    settings = {
        key for key in a.keys() | b.keys()
        if key.startswith("log_kv_")
    } | {"checkpoint_dir", "ulysses_size", "eval_prefill_chunk", "inference_mlp_chunk_size"}
    differing = sorted(key for key in settings if a.get(key) != b.get(key))
    if differing:
        raise ValueError(f"Saved runs differ in {differing}")
    if (a["log_kv_cluster_k_max"], a["log_kv_copy_pool_tokens"], a["ulysses_size"],
            a["eval_prefill_chunk"]) != (24, 1024, 1, 32768):
        raise ValueError("Expected K24/P1024 evaluation with one GPU per request and 32K outer chunks")
    for report in reports:
        if [row["scored_continuations"] for row in report["inference_metrics"]["loglikelihood"]] != [4] * 16:
            raise ValueError("Expected shared scoring on all 16 questions")
    rows = [{row["doc_id"]: row for row in r["results"]["samples"]["longbench2_code"]} for r in reports]
    if len(rows[0]) != 16 or rows[0].keys() != rows[1].keys():
        raise ValueError("Expected the same 16 questions in both reports")
    flips = []
    for doc_id, left in rows[0].items():
        right = rows[1][doc_id]
        if (left["target"], left["arguments"]) != (right["target"], right["arguments"]):
            raise ValueError(f"Doc {doc_id}: input or target changed")
        before, after = left["filtered_resps"], right["filtered_resps"]
        if len(before) != 4 or len(after) != 4 or not all(math.isfinite(p) for p, _ in before + after):
            raise ValueError(f"Doc {doc_id}: expected four finite scores per side")
        if answer(before) != answer(after):
            flips.append((len(left["arguments"][0][0]), doc_id, left, before, after))
    if not flips:
        raise ValueError("The saved reports have no answer flips")
    selected = sorted(flips) if all_flips else [min(flips)]
    cases = []
    for _, doc_id, row, before, after in selected:
        context, choices = zip(*row["arguments"])
        if len(choices) != 4 or len(set(context)) != 1 or [c.strip() for c in choices] != list("ABCD"):
            raise ValueError("Expected one rendered prompt followed by choices A/B/C/D")
        print(f"doc_id={doc_id} gold={row['target']} saved={answer(before)}->{answer(after)} "
              f"flips={len(flips)} git={a.get('git_commit')}->{b.get('git_commit')}", flush=True)
        cases.append((doc_id, context[0], choices, (before, after)))
    return {key: a[key] for key in settings if key in a}, cases


class AttentionProbe:
    def __init__(self, torch, pack, flash, layers):
        self.torch = torch
        self.original_pack = pack
        self.original_flash = flash
        self.layers = layers
        self.pending = None
        self.compared = 0
        self.first_difference = None

    def pack(self, cache, plan, k, v, dim, **kwargs):
        packed = self.original_pack(cache, plan, k, v, dim, **kwargs)
        if self.first_difference is not None or not cache.shared_tier or cache._shared_tier_started:
            return packed
        cache._skip_empty_shared_tier = True
        try:
            compact = cache._semantic_attention_plan()
        finally:
            cache._skip_empty_shared_tier = False
        indices, _, _, valid = plan
        baseline_width, compact_width = indices.size(-1), compact[0].size(-1)
        if baseline_width == compact_width:
            return packed
        spot = (f"layer={self.layers[id(cache)]} cached_tokens={cache.token_count} "
                f"q_chunk={k.size(2)} pooled={baseline_width}->{compact_width}")
        drop = (indices // cache.B_prime) % cache.L_alloc == cache.L_alloc - 1
        weights = cache.level_w.flatten(2).gather(2, indices)
        if ((drop.sum(-1) != baseline_width - compact_width).any()
                or valid[drop].any() or weights[drop].count_nonzero()):
            raise RuntimeError(f"{spot}: removed rows are not all zero-weight shared-tier slots")
        torch = self.torch
        for old, new in zip(plan, compact):
            if not torch.equal(old[~drop].reshape(new.shape), new):
                raise RuntimeError(f"{spot}: retained attention plan changed")
        short_kv = self.original_pack(cache, compact, k, v, dim)
        for old, new in zip(packed, short_kv):
            kept_prefix = old[..., :baseline_width, :][~drop].reshape(*new.shape[:2], compact_width, dim)
            if (not torch.equal(kept_prefix, new[..., :compact_width, :])
                    or not torch.equal(old[..., baseline_width:, :], new[..., compact_width:, :])):
                raise RuntimeError(f"{spot}: retained packed K/V changed")
        self.pending = (spot, short_kv)
        return packed

    def flash(self, q, k, v, scale, causal_tail, v_dim):
        baseline = self.original_flash(q, k, v, scale, causal_tail, v_dim)
        if self.pending is None:
            return baseline
        spot, (short_k, short_v) = self.pending
        self.pending = None
        compact = self.original_flash(q, short_k, short_v, scale, causal_tail, v_dim)
        self.compared += 1
        if not self.torch.equal(baseline, compact):
            repeat = self.original_flash(q, k, v, scale, causal_tail, v_dim)
            self.first_difference = spot
            print(f"{spot} removed_weight=0 packed_retained_equal=True dtype={q.dtype} "
                  f"max_AB={(baseline.float() - compact.float()).abs().max().item():.9g} "
                  f"max_AA={(baseline.float() - repeat.float()).abs().max().item():.9g} "
                  f"changed={(baseline != compact).count_nonzero().item()}/{baseline.numel()}", flush=True)
        return baseline


def encode_case(lm, prompt, choices):
    context = lm.tokenizer.encode(prompt).tolist()
    continuations = [lm.tokenizer.encode(choice, bos=False).tolist() for choice in choices]
    if not all(len(tokens) == 1 for tokens in continuations):
        raise ValueError("The saved options must tokenize to one token each")
    return context, continuations


def replay_bf16(lm, caches, case, torch, log_kv_cache, log_kv_pack):
    _, prompt, choices, saved = case
    context, continuations = encode_case(lm, prompt, choices)
    print(f"prompt_tokens={len(context)} max_seq_length={lm.model.max_seq_length}", flush=True)
    probe = AttentionProbe(torch, log_kv_pack.pack_mid_kv, log_kv_cache._packed_flash_attention,
                           {id(cache): layer for layer, cache in enumerate(caches)})
    with patch.object(log_kv_pack, "pack_mid_kv", probe.pack), patch.object(
            log_kv_cache, "_packed_flash_attention", probe.flash):
        baseline = lm._score_continuations(context, continuations)
    if probe.compared == 0:
        raise RuntimeError("No packed Flash Attention calls with shortened K/V were compared")
    if probe.first_difference is None:
        print(f"Exact BF16 attention equality in all {probe.compared} shortened calls", flush=True)

    for cache in caches:
        cache._skip_empty_shared_tier = True
    skip_empty = lm._score_continuations(context, continuations)
    for side, scores, previous in zip(("baseline", "skip_empty"), (baseline, skip_empty), saved):
        max_delta = max(abs(p - old_p) for (p, _), (old_p, _) in zip(scores, previous))
        print(f"{side}: answer={answer(scores)} saved_answer={answer(previous)} "
              f"max_delta_vs_saved={max_delta:.9g} scores={scores}", flush=True)


def load_probe_model(eval_module, model, torch, options, fp32, sharded):
    with ExitStack() as patches:
        if sharded:
            class ShardedGPT(model.GPT):
                def __init__(self, config):
                    with torch.device("meta"):
                        super().__init__(config)

                def bfloat16(self):
                    return self

                def load_state_dict(self, state_dict, strict=True):
                    result = super().load_state_dict(state_dict, strict=strict, assign=True)
                    unloaded = [name for name, p in self.named_parameters() if p.is_meta]
                    if unloaded:
                        raise RuntimeError(f"Checkpoint did not supply parameters: {', '.join(unloaded[:8])}")
                    return result

            load_checkpoint = eval_module._load_lit_model_checkpoint

            def load_on_cpu(checkpoint_dir, map_location):
                return load_checkpoint(checkpoint_dir, map_location="cpu")

            patches.enter_context(patch.object(eval_module, "GPT", ShardedGPT))
            patches.enter_context(patch.object(eval_module, "_load_lit_model_checkpoint", load_on_cpu))
        elif fp32:
            patches.enter_context(patch.object(model.GPT, "bfloat16", model.GPT.float))
        return eval_module.LogKVLM(**options, config_overrides={
            "block_size": 263168,
            "rope_adjustments": {"factor": 8.0, "beta_fast": 32, "beta_slow": 1, "original_max_seq_len": 32768},
        })


def move_block_inputs(forward, device, torch):
    def move(arg):
        return arg.to(device) if torch.is_tensor(arg) else arg

    def forward_on_device(*args, **kwargs):
        with torch.cuda.device(device):
            return forward(*(move(arg) for arg in args), **{name: move(arg) for name, arg in kwargs.items()})

    return forward_on_device


def place_sharded_model(lm, devices, torch, model):
    gpt = lm.model
    blocks = gpt.transformer.h
    if len(devices) > len(blocks):
        raise ValueError("Layer sharding requires at least one transformer block per GPU")
    first, last = devices[0], devices[-1]
    gpt.transformer.wte.to(first, dtype=torch.float32)
    gpt.transformer.ln_f.to(last, dtype=torch.float32)
    gpt.transformer.ln_f.register_forward_pre_hook(lambda _, args: (args[0].to(last),))
    gpt.lm_head.to(last, dtype=torch.float32)
    gpt.lm_head.register_forward_hook(lambda _, args, out: out.to(first))
    gpt.cos, gpt.sin = (table.to(first) for table in gpt.rope_cache(device=torch.device("cpu")))
    rope = {device: (gpt.cos.to(device), gpt.sin.to(device)) for device in devices}
    for index, block in enumerate(blocks):
        device = devices[index * len(devices) // len(blocks)]
        block.to(device, dtype=torch.float32)
        block.forward = move_block_inputs(block.forward, device, torch)
    lm._device = first
    build_cache = model.CausalSelfAttention.build_log_kv_cache

    def build_local_cache(attn, batch_size, max_seq_length, rope_cache_length, device, dtype, **kwargs):
        device = next(attn.parameters()).device
        if kwargs["cos_cache"] is gpt.cos and kwargs["sin_cache"] is gpt.sin:
            kwargs["cos_cache"], kwargs["sin_cache"] = rope[device]
        with torch.cuda.device(device):
            return build_cache(attn, batch_size, max_seq_length, rope_cache_length, device, dtype, **kwargs)

    with patch.object(model.CausalSelfAttention, "build_log_kv_cache", build_local_cache):
        lm._set_eval_cache()
    counts = [sum(next(block.parameters()).device == device for block in blocks) for device in devices]
    print(f"FP32 layers per device: {dict(zip(map(str, devices), counts))}", flush=True)


def split_slot_attention(attention, torch):
    def by_group(q, k, v, weights, *, slot_M, slot_valid, **kwargs):
        # Heads in distinct KV groups have independent softmax denominators.
        groups = k.size(1)
        heads = q.size(1) // groups
        parts = []
        for group in range(groups):
            rows = slice(group, group + 1)
            part = attention(q[:, group * heads:(group + 1) * heads], k[:, rows], v[:, rows], weights[:, rows],
                             slot_M=slot_M[:, rows], slot_valid=slot_valid[:, rows], **kwargs)
            parts.append(part)
        return torch.cat(parts, dim=1)

    return by_group


def replay_fp32(lm, caches, cases, torch, model, log_kv_cache, devices):
    original_attention = model.log_kv_chunk_attention
    layers = {id(cache): layer for layer, cache in enumerate(caches)}
    checked = 0

    def checked_attention(cache, q, k, v, *args, **kwargs):
        nonlocal checked
        if q.dtype != torch.float32 or k.dtype != q.dtype or v.dtype != q.dtype:
            raise RuntimeError(f"Expected FP32 Q/K/V, got {q.dtype}/{k.dtype}/{v.dtype}")
        if cache.shared_tier and not cache._shared_tier_started:
            if (cache.level_w[..., -1, :] > 0).any().item():
                raise RuntimeError(f"Positive-weight shared slot before first insertion: doc_id={doc_id} "
                                   f"side={side} layer={layers[id(cache)]} cached_tokens={cache.token_count}")
            checked += 1
        return original_attention(cache, q, k, v, *args, **kwargs)

    print("FP32 activations and weights, TF32 disabled, original LogKV cache policy.", flush=True)
    with ExitStack() as patches:
        patches.enter_context(patch.object(model, "log_kv_chunk_attention", checked_attention))
        if len(devices) > 1:
            sliced = split_slot_attention(log_kv_cache.log_kv_slot_attention, torch)
            patches.enter_context(patch.object(log_kv_cache, "log_kv_slot_attention", sliced))
        for doc_id, prompt, choices, saved in cases:
            context, continuations = encode_case(lm, prompt, choices)
            first, second = ("ABCD".index(answer(scores)) for scores in saved)
            print(f"doc_id={doc_id} prompt_tokens={len(context)} saved_winner_pair={answer(saved[0])}/{answer(saved[1])}",
                  flush=True)
            results = []
            for skip, side in ((False, "baseline"), (True, "skip_empty")):
                checked = 0
                for cache in caches:
                    cache._skip_empty_shared_tier = skip
                for device in devices:
                    torch.cuda.reset_peak_memory_stats(device)
                print(f"doc_id={doc_id} side={side} starting FP32 replay", flush=True)
                scores = lm._score_continuations(context, continuations)
                if not checked:
                    raise RuntimeError(f"doc_id={doc_id} side={side}: no empty-tier attention calls checked")
                results.append(scores)
                margin = scores[first][0] - scores[second][0]
                print(f"doc_id={doc_id} side={side} answer={answer(scores)} saved_pair_margin={margin:.9g} "
                      f"empty_tier_checks={checked} scores={scores}", flush=True)
                allocated = [round(torch.cuda.max_memory_allocated(device) / 2**30, 2) for device in devices]
                reserved = [round(torch.cuda.max_memory_reserved(device) / 2**30, 2) for device in devices]
                print(f"doc_id={doc_id} side={side} peak_allocated_GiB={allocated} peak_reserved_GiB={reserved}", flush=True)
            left, right = results
            delta = [y[0] - x[0] for x, y in zip(left, right)]
            print(f"doc_id={doc_id} FP32 max_AB={max(map(abs, delta)):.9g} "
                  f"saved_pair_margin_shift={delta[first] - delta[second]:.9g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("skip_empty")
    parser.add_argument("--check", action="store_true", help="Select cases without loading CUDA")
    parser.add_argument("--fp32-flips", action="store_true", help="Replay every saved answer flip in FP32")
    parser.add_argument("--gpus", type=int, default=1, help="Share each FP32 replay across this many local GPUs")
    parser.add_argument("--checkpoint-dir", help="Local directory containing the same checkpoint's lit_model.pth")
    parser.add_argument("--tokenizer-dir")
    args = parser.parse_args()
    if args.gpus < 1 or (args.gpus > 1 and not args.fp32_flips):
        parser.error("--gpus must be positive, and multiple GPUs require --fp32-flips")
    report, cases = select_cases((args.baseline, args.skip_empty), args.fp32_flips)
    saved_checkpoint = report["checkpoint_dir"]
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir or saved_checkpoint)
    print(f"Checkpoint in reports: {saved_checkpoint}\nCheckpoint for replay: {checkpoint_dir}", flush=True)
    if args.check:
        return

    os.environ.update(LOGKV_SKIP_EMPTY_SHARED_TIER="0", LOGKV_ROUTE_OVERLAP="0",
                      LOGKV_EVAL_MLP_CHUNK=str(report["inference_mlp_chunk_size"]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import eval as eval_module
    import torch
    from litgpt import log_kv_cache, log_kv_pack, model

    visible = torch.cuda.device_count()
    if visible < args.gpus:
        raise SystemExit(f"Requested {args.gpus} CUDA devices, but only {visible} are visible")
    devices = [torch.device(f"cuda:{i}") for i in range(args.gpus)]
    sharded = len(devices) > 1
    if sharded and report["log_kv_second_order_scale"] != 0.0:
        raise ValueError("Multi-GPU FP32 replay requires first-order LogKV")
    print(f"Probe code: {eval_module._code_version()} | torch {torch.__version__}", flush=True)
    torch.cuda.set_device(devices[0])
    options = {key: report[key] for key in inspect.signature(eval_module.LogKVLM).parameters if key in report}
    options.update(checkpoint_dir=checkpoint_dir, device="meta" if sharded else "cuda:0",
                   tokenizer_dir=args.tokenizer_dir or os.getenv("EVAL_TOKENIZER_DIR"))
    if args.fp32_flips:
        torch.set_float32_matmul_precision("highest")
    lm = load_probe_model(eval_module, model, torch, options, args.fp32_flips, sharded)
    if sharded:
        place_sharded_model(lm, devices, torch, model)
    else:
        lm._set_eval_cache()
    caches = [block.attn.kv_cache for block in lm.model.transformer.h]
    if args.fp32_flips:
        replay_fp32(lm, caches, cases, torch, model, log_kv_cache, devices)
    else:
        replay_bf16(lm, caches, cases[0], torch, log_kv_cache, log_kv_pack)


if __name__ == "__main__":
    main()
