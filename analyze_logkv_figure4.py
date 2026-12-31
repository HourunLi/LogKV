"""Collect Figure 4 from matched P3 and single-cluster prefills of natural text."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import resource
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from litgpt.log_kv_figure4_stats import SpanStats, TrafficStats
from long_eval_plan import LENGTHS, ORIGINAL, overrides_for

CONFIG_DIR = Path(__file__).resolve().parent / "exp/qwen8b-32k"
CONFIGS = {"LogKV": "eval_ulysses_p3_full.yaml", "Single": "eval_ablation_a2_single_cluster.yaml"}
SWITCH = ("log_kv_ablation", "log_kv_cluster_k_max", "log_kv_B_prime", "log_kv_semantic_replay_updates")
EDGES_K = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def settings(length_name):
    import eval as ev

    length = LENGTHS[length_name]
    configs = {}
    for series, name in CONFIGS.items():
        cfg = ev._coerce_yaml_sci_floats(ev.expand_env_vars(ev._load_yaml_config(str(CONFIG_DIR / name), "")))
        kwargs = {
            k: cfg[k]
            for k in inspect.signature(ev.LogKVLM).parameters
            if k.startswith("log_kv_") and cfg.get(k) is not None
        }
        kwargs.update(
            arch_name=cfg["arch_name"],
            eval_prefill_chunk=cfg["eval_prefill_chunk"],
            config_overrides=overrides_for(length, length / ORIGINAL, cfg["config_overrides"]),
            log_kv_ablation=cfg.get("log_kv_ablation", "none"),
            log_kv_B_prime=cfg["log_kv_B_prime_by_length"][length_name],
        )
        configs[series] = kwargs
        if series == "LogKV":
            source = cfg
    full, single = configs.values()
    changed = {k for k in full.keys() | single.keys() if full.get(k) != single.get(k)}
    if (
        changed != set(SWITCH)
        or full["log_kv_ablation"] != "none"
        or single["log_kv_ablation"] != "single_cluster"
        or (full["log_kv_cluster_k_max"], single["log_kv_cluster_k_max"]) != (24, 1)
        or 24 * full["log_kv_B_prime"] != single["log_kv_B_prime"]
        or (length_name == "512k" and full["log_kv_B_prime"] != 358)
        or not full["log_kv_beta_adaptive_merge"]
        or not full["log_kv_shared_tier"]
        or full["log_kv_recent_size"] != 2048
        or full["log_kv_alpha_exact_tokens"] != 2048
    ):
        raise ValueError("Figure 4 needs matched P3/A2 configurations, including equal slots per level")
    return source, configs


def layer_indices(value, n_layer):
    layers = list(range(n_layer)) if value is None else [int(x) for x in value.split(",")]
    if len(set(layers)) != len(layers) or not all(0 <= x < n_layer for x in layers):
        raise ValueError(f"--layers must be distinct zero-based indices in [0, {n_layer})")
    return layers


def measure(lm, ids, doc, layers, series, spans, traffic):
    import torch

    import eval as ev
    from litgpt.log_kv_figure4_trace import MemberTrace, snapshot

    device = lm._device
    ev._reset_inference_peak_memory(device)
    lm._set_eval_cache()
    blocks = lm.model.transformer.h
    first = blocks[0].attn.kv_cache
    if (
        not first.real_int8
        or first.K_max != lm.log_kv_cluster_k_max
        or first.B != lm.log_kv_B_prime
        or first.ablation != lm.log_kv_ablation
        or (len(ids) == 524288 and first.L_alloc != 7)
    ):
        raise RuntimeError(f"Unexpected cache configuration for {series}")
    tokens = torch.as_tensor(ids, device=device, dtype=torch.long)
    with ExitStack() as hooks:
        traces = {}
        if traffic is not None:
            for i in layers:
                traces[i] = hooks.enter_context(MemberTrace(blocks[i].attn.kv_cache, len(ids)))
        ev._synchronize_inference_device(device)
        start = time.perf_counter()
        lm._forward(tokens, 0, len(ids) - 1)
        ev._synchronize_inference_device(device)
        end = time.perf_counter()
        for i in layers:
            attn = blocks[i].attn
            cache = attn.kv_cache
            if attn._log_kv_pending is not None or cache.token_count != len(ids):
                raise RuntimeError(f"Uncommitted prefill at layer {i}")
            expected = len(ids) - cache.recent_count - int(cache.alpha_valid.sum())
            layer_spans = []
            for g, entries in enumerate(snapshot(cache)):
                w, lo, hi, _ = entries
                if w.sum() != expected or np.any(hi >= len(ids)):
                    raise RuntimeError(f"Incomplete snapshot at layer {i}, KV group {g}")
                if spans is not None:
                    layer_spans.append((w, lo, hi))
                if traffic is not None:
                    traffic.add(doc, *traces[i].members(g, entries), len(ids))
            # Pool spans once per layer. Traffic groups must stay separate.
            if layer_spans:
                spans.add(series, *(np.concatenate(column) for column in zip(*layer_spans)))
        ev._synchronize_inference_device(device)
        return dict(
            series=series,
            document=doc,
            prefill_s=end - start,
            statistics_s=time.perf_counter() - end,
            persistent_cache_bytes=lm.cache_budget["persistent_cache_bytes"],
            levels=first.L_alloc,
            cluster_k_max=first.K_max,
            effective_B=first.B,
            trace_array_bytes=sum(t.nbytes for t in traces.values()),
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
            **ev._inference_peak_memory(device),
        )


def collect(lm, configs, documents, layers, panel, output):
    import torch

    length = len(documents[0])
    spans = SpanStats() if panel != "b" else None
    traffic = TrafficStats([k * 1024 for k in EDGES_K if k * 1024 < length] + [length]) if panel != "a" else None
    measurements = []
    with torch.inference_mode():
        for series, config in configs.items():
            if series == "Single":
                # Same weights and tokenizer. Rebuild only the cache, never keep both allocations.
                lm.model.clear_kv_cache()
                lm._eval_cache_ready = False
                lm.cache_budget = {}
                for key in SWITCH:
                    setattr(lm, key, config[key])
            for doc, ids in enumerate(documents):
                print(f"{series} prefill {doc + 1}/{len(documents)} ({len(ids)} tokens)", flush=True)
                row = measure(lm, ids, doc, layers, series, spans, traffic if series == "LogKV" else None)
                measurements.append(row)
                print(json.dumps(row), flush=True)
    for name, stats in (("fig4a", spans), ("fig4b", traffic)):
        if stats is not None:
            rows = stats.rows()
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    return measurements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/logkv-figure4"), help="New output directory")
    parser.add_argument("--length", choices=[k for k in LENGTHS if k != "1m"], default="512k")
    parser.add_argument("--documents", type=int, default=1, help="Number of separate, sufficiently long books")
    parser.add_argument("--layers", help="Comma-separated zero-based diagnostic layers (default: all)")
    parser.add_argument("--panel", choices=("a", "b", "both"), default="both")
    parser.add_argument("--checkpoint", default=os.getenv("EVAL_CHECKPOINT_DIR"))
    parser.add_argument("--tokenizer", help="Local tokenizer directory")
    parser.add_argument("--books", default=os.getenv("LONG_PPL_BOOKS"), help="Local PG19 directory or file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan", action="store_true", help="Show the YAML plan without weights, data or GPU")
    args = parser.parse_args(argv)
    if args.documents < 1 or int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single process and at least one document")
    if not args.plan and args.output.exists():
        parser.error(f"{args.output} already exists, choose a new --output")

    import eval as ev

    source, configs = settings(args.length)
    length = LENGTHS[args.length]
    full = configs["LogKV"]
    if args.panel == "b":
        del configs["Single"]
    books = args.books or source["long_ppl_books"]
    if args.plan:
        arch = ev.Config.from_name(full["arch_name"])
        layers = layer_indices(args.layers, arch.n_layer)
        g = arch.n_query_groups
        trace_bytes = (4 + 5 * g) * length + 6 * g * full["log_kv_cluster_k_max"] * full["log_kv_B_prime"]
        print(
            json.dumps(
                dict(
                    length=length,
                    layers=layers,
                    kv_groups=g,
                    prefills=args.documents * len(configs),
                    trace_array_bytes=0 if args.panel == "a" else len(layers) * trace_bytes,
                    checkpoint=args.checkpoint or source["save_path"],
                    books=books,
                    overrides=full["config_overrides"],
                    arms={s: {k: c[k] for k in SWITCH} for s, c in configs.items()},
                ),
                indent=2,
            )
        )
        return

    import torch
    from transformers import AutoTokenizer

    from eval_tasks.long_ppl.long_ppl_utils import select_documents
    from unused.niah_needle_trace import _mount_candidates, _probe_model_paths

    started = time.perf_counter()
    checkpoint, default_tok = _probe_model_paths(ev, source, args.checkpoint)
    if not args.books:
        books = next((str(p) for p in _mount_candidates(books) if p.exists()), books)
    tokenizer_dir = str(ev._find_tokenizer_dir(checkpoint, args.tokenizer or default_tok))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    docs = select_documents(books, tokenizer, count=args.documents, longest=length)
    if len(docs) != args.documents:
        parser.error(f"Found only {len(docs)} separate documents with >= {length} tokens in {books}")
    del tokenizer
    ev._reset_inference_peak_memory(args.device)
    lm = ev.LogKVLM(checkpoint, tokenizer_dir=tokenizer_dir, device=args.device, **full)
    layers = layer_indices(args.layers, lm.config.n_layer)
    report = dict(
        checkpoint=checkpoint,
        tokenizer=tokenizer_dir,
        books=books,
        device=args.device,
        torch=torch.__version__,
        length=length,
        panel=args.panel,
        layers=layers,
        kv_groups=lm.config.n_query_groups,
        configs=configs,
        document_sha256=[hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest() for ids in docs],
        model_load=ev._inference_peak_memory(args.device),
        code=ev._code_version(),
    )
    args.output.mkdir(parents=True)
    report["measurements"] = collect(lm, configs, docs, layers, args.panel, args.output)
    report["elapsed_s"] = time.perf_counter() - started
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Figure 4 statistics in {args.output}")


if __name__ == "__main__":
    main()
