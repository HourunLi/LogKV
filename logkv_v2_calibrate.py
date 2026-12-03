"""Probe dense Qwen attention and calibrate exact-pool quotas."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval import LogKVLM, _load_yaml_config


def group_budgets(scores):
    """Apportion 32,768 exact slots per layer, breaking equal remainders by KV group index."""
    layers = []
    for row in scores:
        if len(row) != 8 or not np.isfinite(row).all() or (row < 0).any():
            raise ValueError("expected eight nonnegative, finite KV group scores")
        if row.sum() == 0:
            layers.append([4096] * 8)
            continue
        share = 512 + (32768 - 8 * 512) * row / row.sum()
        quota = np.floor(share).astype(int)
        order = np.argsort(-(share - quota), kind="stable")
        quota[order[:32768 - quota.sum()]] += 1
        layers.append(quota.tolist())
    return layers


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe"])
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--group-budgets-out", type=Path, help="also save per-group exact quotas")
    parser.add_argument("--arch", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--tokenizer-dir")
    args = parser.parse_args()
    if args.output is None:
        if not args.checkpoint.endswith(".yaml"):
            parser.error("provide a checkpoint and output, or probe followed by an experiment YAML")
        cfg = _load_yaml_config(args.checkpoint, "")
        args.checkpoint = cfg["save_path"] if Path(args.checkpoint).name.startswith("eval_") else cfg["ckpt_dir"]
        args.arch = cfg["arch_name"]
        args.tokenizer_dir = cfg.get("tokenizer_dir") or cfg["ckpt_dir"]
        args.group_budgets_out = Path(cfg["log_kv_group_budgets_path"])
        args.output = args.group_budgets_out.with_name("head_scores.json")

    n, tail, samples = 16384, 64, 50
    lm = LogKVLM(args.checkpoint, tokenizer_dir=args.tokenizer_dir, arch_name=args.arch,
                 log_kv_dense_mode=True,
                 config_overrides={"block_size": n, "rope_adjustments": None})
    cfg = lm.config
    if cfg.head_size != 128:
        raise ValueError("expected 128-dimensional Qwen heads")
    accum = np.zeros((cfg.n_layer, cfg.n_head))
    heads = cfg.n_head // cfg.n_query_groups
    rng = np.random.default_rng(42)
    for _ in range(samples):
        ids = rng.integers(lm.tokenizer.vocab_size, size=n)
        source = int(rng.integers(0, n - 2 * tail))
        ids[-tail:] = ids[source:source + tail]

        def collect(layer, q, _raw, k):
            for g in range(cfg.n_query_groups):
                hs = slice(g * heads, (g + 1) * heads)
                queries = q[0, hs, -tail:-1]
                logits = queries.float() @ k[0, g].float().T
                pos = torch.arange(tail - 1, device=k.device)
                logits.masked_fill_(torch.arange(n, device=k.device) > (n - tail + pos[:, None]), -torch.inf)
                accum[layer, hs] += (logits.argmax(-1) == source + pos + 1).sum(-1).cpu().numpy()

        for block in lm.model.transformer.h:
            block.attn.log_kv_calibration_hook = collect
        lm.model(torch.as_tensor(ids, device=lm._device).long()[None], lm_head_start=n - 1)
    result = accum.reshape(cfg.n_layer, cfg.n_query_groups, heads).max(-1) / (samples * (tail - 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.tolist(), indent=2) + "\n")
    if args.group_budgets_out:
        args.group_budgets_out.parent.mkdir(parents=True, exist_ok=True)
        args.group_budgets_out.write_text(json.dumps(group_budgets(result), indent=2) + "\n")


if __name__ == "__main__":
    main()
