"""Replay one saved K24 LongBench2 answer flip and compare its packed BF16 attention."""

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch


def answer(scores):
    return "ABCD"[max(range(4), key=lambda index: scores[index][0])]


def select_case(paths):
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
    _, doc_id, row, before, after = min(flips)
    context, choices = zip(*row["arguments"])
    if len(choices) != 4 or len(set(context)) != 1 or [c.strip() for c in choices] != list("ABCD"):
        raise ValueError("Expected one rendered prompt followed by choices A/B/C/D")
    print(f"doc_id={doc_id} gold={row['target']} saved={answer(before)}->{answer(after)} "
          f"flips={len(flips)} git={a.get('git_commit')}->{b.get('git_commit')}", flush=True)
    return {key: a[key] for key in settings if key in a}, context[0], choices, (before, after)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("skip_empty")
    parser.add_argument("--check", action="store_true", help="Select the case without loading CUDA")
    parser.add_argument("--checkpoint-dir", help="Local directory containing the same checkpoint's lit_model.pth")
    parser.add_argument("--tokenizer-dir")
    args = parser.parse_args()
    report, prompt, choices, saved = select_case((args.baseline, args.skip_empty))
    saved_checkpoint = report["checkpoint_dir"]
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir or saved_checkpoint)
    print(f"Checkpoint in reports: {saved_checkpoint}\nCheckpoint for replay: {checkpoint_dir}", flush=True)
    if args.check:
        return

    os.environ.update(LOGKV_SKIP_EMPTY_SHARED_TIER="0", LOGKV_ROUTE_OVERLAP="0",
                      LOGKV_EVAL_MLP_CHUNK=str(report["inference_mlp_chunk_size"]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from eval import LogKVLM, _code_version
    from litgpt import log_kv_cache, log_kv_pack

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the BF16 attention comparison. Use --check to inspect the saved reports.")
    print(f"Probe code: {_code_version()} | torch {torch.__version__}", flush=True)
    torch.cuda.set_device(0)
    options = {key: report[key] for key in inspect.signature(LogKVLM).parameters if key in report}
    options.update(checkpoint_dir=checkpoint_dir, device="cuda:0",
                   tokenizer_dir=args.tokenizer_dir or os.getenv("EVAL_TOKENIZER_DIR"))
    lm = LogKVLM(**options, config_overrides={
        "block_size": 263168,
        "rope_adjustments": {"factor": 8.0, "beta_fast": 32, "beta_slow": 1, "original_max_seq_len": 32768},
    })
    context = lm.tokenizer.encode(prompt).tolist()
    continuations = [lm.tokenizer.encode(choice, bos=False).tolist() for choice in choices]
    if not all(len(tokens) == 1 for tokens in continuations):
        raise ValueError("The saved options must tokenize to one token each")
    print(f"prompt_tokens={len(context)} max_seq_length={lm.model.max_seq_length}", flush=True)
    lm._set_eval_cache()
    caches = [block.attn.kv_cache for block in lm.model.transformer.h]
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


if __name__ == "__main__":
    main()
