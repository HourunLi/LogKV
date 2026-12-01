"""Dense Qwen head probe and attention-weighted variance calibration."""
import argparse
import json
import os
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from eval import LogKVLM, _load_yaml_config


def fit_group(raw, keys, queries, width, clusters, scale):
    from sklearn.cluster import KMeans

    # Only fully visible entries. The final 256 queries form a causal suffix.
    prefix = keys.size(0) - queries.size(1)
    labels = KMeans(clusters, n_init=1, random_state=42).fit_predict(raw[:prefix].float().cpu().numpy())
    entries, sizes = [], []
    for c in range(clusters):
        indices = np.flatnonzero(labels == c)
        mass = 1
        end = len(indices)
        while end:
            start = max(0, end - width * mass)
            rows = indices[start:end]
            entries.append(rows)
            sizes.extend(min(mass, len(rows) - i) for i in range(0, len(rows), mass))
            end, mass = start, mass * 2
    if not sizes:
        raise ValueError("no archived prefix for calibration")
    ids = torch.as_tensor(np.concatenate(entries), device=keys.device)
    k = keys[ids].float()
    counts = torch.tensor(sizes, device=k.device)
    group = torch.arange(len(sizes), device=k.device).repeat_interleave(counts)
    means = k.new_zeros(len(sizes), k.size(-1)).index_add_(0, group, k) / counts[:, None]
    m2 = (k - means[group]).reshape(len(k), 8, 16).square().sum(-1)
    var = k.new_zeros(len(sizes), 8).index_add_(0, group, m2) / (16 * counts[:, None])
    sums = k.new_zeros(2, dtype=torch.float64)
    for head in queries.float():
        for start in range(0, len(head), 16):
            q = head[start:start + 16]
            scores = q @ k.T * scale
            indices = group.expand(len(q), -1)
            maximum = scores.new_full((len(q), len(sizes)), -torch.inf)
            maximum.scatter_reduce_(1, indices, scores, reduce="amax")
            mass = torch.zeros_like(maximum).scatter_add_(1, indices, (scores - maximum.gather(1, indices)).exp())
            exact = maximum + mass.log()
            suffix = q @ keys[prefix:].float().T * scale
            suffix = suffix.masked_fill(torch.arange(len(head), device=k.device) >
                                        torch.arange(start, start + len(q), device=k.device)[:, None], -torch.inf)
            norm = torch.logaddexp(exact.logsumexp(1), suffix.logsumexp(1))
            weight = (exact - norm[:, None]).exp()
            r = exact - (q @ means.T * scale + counts.log())
            c = (q.reshape(len(q), 8, 16).square().sum(-1) @ var.T) * (0.5 * scale**2)
            sums += torch.stack(((weight * c * r).sum(), (weight * c.square()).sum())).double()
    return sums.cpu().numpy()


def write_lambda(output, accum):
    if not np.isfinite(accum).all() or np.any(accum[:, 1] <= 0):
        raise ValueError("variance coefficient has no finite support")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(np.clip(accum[:, 0] / accum[:, 1], 0, 1.5).tolist(), indent=2) + "\n")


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


def pg19_books(tokenizer, length):
    from eval_tasks.long_ppl import long_ppl_utils as books

    root = Path(os.environ.get("HF_HOME", "/home/ma-user/work/bucket-pangu-green/lihourun/data/hf_cache"))
    source = root / "hub/datasets--emozilla--pg19-test/snapshots/c5e39bf32e33f9111323aa68d7d9000d22722035"
    if os.environ.get("LONG_PPL_CONCAT") == "1":
        raise ValueError("automatic calibration requires single-book evaluation rows")
    excluded = set()
    def fingerprint(text):
        return hashlib.sha256(text.strip().encode()).hexdigest()
    # The general PPL suite also accepts 128K books. Exclude its source if enabled.
    if os.environ.get("LONG_PPL_DATA"):
        for path in books._files(os.environ["LONG_PPL_DATA"]):
            excluded.update(fingerprint(text) for text in books._texts(path))
    selected = []
    for path in books._files(str(source)):
        for row, text in enumerate(books._texts(path)):
            key = fingerprint(text)
            if key in excluded:
                continue
            ids = tokenizer.encode(text, bos=False, eos=False)
            # All formal long_ppl_books tasks require a source book of at least 256K.
            if length <= len(ids) < books.LONGEST_256K:
                print(f"Calibration book: {path}, row={row}, tokens={len(ids)}, sha256={key}", flush=True)
                selected.append(ids[:length].clone())
                excluded.add(key)
                if len(selected) == 2:
                    return selected
    raise ValueError(f"fewer than two distinct eligible PG19 books in {source}")


@torch.inference_mode()
def fit_layers(rank, workers, folder, meta, configs):
    from threadpoolctl import threadpool_limits

    torch.cuda.set_device(rank)
    threads = max(1, len(os.sched_getaffinity(0)) // workers) if hasattr(os, "sched_getaffinity") else 1
    rows = np.zeros((len(configs), meta["layers"], 2))
    with threadpool_limits(limits=threads):
        for layer in range(rank, meta["layers"], workers):
            for sample in range(2):
                raw, keys, queries = torch.load(folder / f"{sample}-{layer}.pt", weights_only=True)
                for g in range(len(raw)):
                    k, q = keys[g].cuda(), queries[g].cuda()
                    for i, cfg in enumerate(configs):
                        rows[i, layer] += fit_group(raw[g], k, q, cfg["log_kv_B_prime"],
                                                    cfg["log_kv_cluster_k_max"], meta["scale"])
            print(f"cuda:{rank} completed layer {layer + 1}/{meta['layers']}", flush=True)
    np.save(folder / f"fit-{rank}.npy", rows)


def parallel_lambda(paths):
    configs = [_load_yaml_config(str(path), "") for path in paths]
    sources = {(cfg["save_path"] if Path(path).name.startswith("eval_") else cfg["ckpt_dir"],
                cfg.get("tokenizer_dir") or cfg["ckpt_dir"], cfg["arch_name"]) for cfg, path in zip(configs, paths)}
    if len(sources) != 1:
        raise ValueError("shared calibration requires the same checkpoint, tokenizer and architecture")
    workers = torch.cuda.device_count()
    if not workers:
        raise ValueError("parallel calibration requires visible CUDA devices")
    checkpoint, tokenizer, arch = sources.pop()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "dump"
        subprocess.run([sys.executable, __file__, "dump", checkpoint, str(folder),
                        "--tokenizer-dir", tokenizer, "--arch", arch], check=True)
        meta = json.loads((folder / "manifest.json").read_text())
        workers = min(workers, meta["layers"])
        torch.multiprocessing.spawn(fit_layers, (workers, folder, meta, configs), nprocs=workers, join=True)
        rows = sum(np.load(folder / f"fit-{r}.npy") for r in range(workers))
        for cfg, accum in zip(configs, rows):
            write_lambda(Path(cfg["log_kv_kvar_lambda_path"]), accum)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probe", "lambda", "dump", "fit"])
    parser.add_argument("checkpoint")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--group-budgets-out", type=Path, help="also save per-group exact quotas in probe mode")
    parser.add_argument("--arch", default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--tokenizer-dir")
    parser.add_argument("--dump-dir", type=Path, help="directory of per-book, per-layer calibration tensors")
    parser.add_argument("--books", nargs=2, type=Path, help="two held-out UTF-8 book files")
    parser.add_argument("--width", type=int, default=660)
    parser.add_argument("--clusters", type=int, default=12)
    args = parser.parse_args()
    if args.output is None:
        if args.mode not in ("lambda", "probe") or not args.checkpoint.endswith(".yaml"):
            parser.error("provide a checkpoint and output, or lambda/probe followed by an experiment YAML")
        cfg = _load_yaml_config(args.checkpoint, "")
        if args.mode == "lambda" and "lambda_gpu" in cfg:
            visible = torch.cuda.device_count()
            gpu = 0 if visible == 1 else cfg["lambda_gpu"]
            if not 0 <= gpu < visible:
                parser.error(f"lambda_gpu={gpu} requires a visible CUDA device at that index (found {visible})")
            torch.cuda.set_device(gpu)
            print(f"Calibrating K={cfg['log_kv_cluster_k_max']} on cuda:{gpu}", flush=True)
        args.checkpoint = cfg["save_path"] if Path(args.checkpoint).name.startswith("eval_") else cfg["ckpt_dir"]
        args.arch = cfg["arch_name"]
        args.tokenizer_dir = cfg.get("tokenizer_dir") or cfg["ckpt_dir"]
        args.output = Path(cfg["log_kv_kvar_lambda_path"])
        if args.mode == "probe":
            args.group_budgets_out = Path(cfg["log_kv_group_budgets_path"])
            args.output = args.group_budgets_out.with_name("head_scores.json")
        args.clusters, args.width = cfg["log_kv_cluster_k_max"], cfg["log_kv_B_prime"]
    probe = args.mode == "probe"
    if args.group_budgets_out and not probe:
        parser.error("--group-budgets-out requires probe mode")
    n, tail = (16384, 64) if probe else (131072, 256)
    adjustments = None if probe else dict(factor=4, beta_fast=32, beta_slow=1, original_max_seq_len=32768)
    if args.mode == "fit":
        if not args.dump_dir:
            parser.error("fit requires --dump-dir")
        meta = json.loads((args.dump_dir / "manifest.json").read_text())
        if str(Path(args.checkpoint).resolve()) != meta["checkpoint"]:
            raise ValueError("dump belongs to another checkpoint")
        accum = np.zeros((meta["layers"], 2))
        for sample in range(2):
            for layer in range(meta["layers"]):
                raw, keys, queries = torch.load(args.dump_dir / f"{sample}-{layer}.pt", weights_only=True)
                for g in range(len(raw)):
                    accum[layer] += fit_group(raw[g], keys[g].cuda(), queries[g].cuda(), args.width,
                                              args.clusters, meta["scale"])
        write_lambda(args.output, accum)
        return
    if args.mode == "dump":
        args.output.mkdir(parents=True, exist_ok=False)
    lm = LogKVLM(args.checkpoint, tokenizer_dir=args.tokenizer_dir, arch_name=args.arch,
                 log_kv_dense_mode=True,
                 config_overrides={"block_size": n, "rope_adjustments": adjustments})
    cfg = lm.config
    if cfg.head_size != 128:
        raise ValueError("expected 128-dimensional Qwen heads")
    scale = (cfg.attention_scores_scalar or cfg.head_size) ** -0.5
    accum = np.zeros((cfg.n_layer, cfg.n_head if probe else 2))
    heads = cfg.n_head // cfg.n_query_groups
    rng = np.random.default_rng(42)
    automatic = pg19_books(lm.tokenizer, n) if not probe and not args.books else None
    for sample in range(50 if probe else 2):
        if probe:
            ids = rng.integers(lm.tokenizer.vocab_size, size=n)
            source = int(rng.integers(0, n - 2 * tail))
            ids[-tail:] = ids[source:source + tail]
        elif automatic is not None:
            ids = automatic[sample]
        else:
            ids = lm.tokenizer.encode(args.books[sample].read_text(), bos=False, eos=False)[:n]
            if len(ids) != n:
                raise ValueError(f"book too short: {args.books[sample]}")

        def collect(layer, q, raw, k):
            if args.mode == "dump":
                queries = q[0, :, -tail:].reshape(cfg.n_query_groups, heads, tail, cfg.head_size)
                torch.save((raw[0].cpu(), k[0].cpu(), queries.contiguous().cpu()), args.output / f"{sample}-{layer}.pt")
                return
            for g in range(cfg.n_query_groups):
                hs = slice(g * heads, (g + 1) * heads)
                queries = q[0, hs, -tail:]
                if probe:
                    logits = queries[:, :-1].float() @ k[0, g].float().T
                    pos = torch.arange(tail - 1, device=k.device)
                    logits.masked_fill_(torch.arange(n, device=k.device) > (n - tail + pos[:, None]), -torch.inf)
                    accum[layer, hs] += (logits.argmax(-1) == source + pos + 1).sum(-1).cpu().numpy()
                else:
                    accum[layer] += fit_group(raw[0, g], k[0, g], queries, args.width, args.clusters, scale)

        for block in lm.model.transformer.h:
            block.attn.log_kv_calibration_hook = collect
        lm.model(torch.as_tensor(ids, device=lm._device).long()[None], lm_head_start=n-1)
    if args.mode == "dump":
        meta = {"checkpoint": str(Path(args.checkpoint).resolve()), "layers": cfg.n_layer, "scale": scale}
        (args.output / "manifest.json").write_text(json.dumps(meta) + "\n")
        return
    if probe:
        result = (accum.reshape(cfg.n_layer, cfg.n_query_groups, heads).max(-1) / (50 * (tail - 1)))
    else:
        write_lambda(args.output, accum)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.tolist(), indent=2) + "\n")
    if args.group_budgets_out:
        args.group_budgets_out.parent.mkdir(parents=True, exist_ok=True)
        args.group_budgets_out.write_text(json.dumps(group_budgets(result), indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["lambda-parallel"] and len(sys.argv) >= 3:
        parallel_lambda(sys.argv[2:])
    else:
        main()
