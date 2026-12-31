"""Collect Figure 5 in one P3 prefill, with frozen queries and a second, traffic-matched ladder."""

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

import analyze_logkv_figure4 as fig4
from litgpt.log_kv_figure5_metrics import group_errors
from litgpt.log_kv_figure5_stats import Figure5Stats
from litgpt.log_kv_figure5_trace import PairedTrace
from long_eval_plan import LENGTHS, MARGIN


def token_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest()


def inputs(args, source, configs, world):
    import eval as ev

    # Select by the Figure 4 length before taking a shorter prefix. Never swap in a shorter book.
    selection = LENGTHS["512k"]
    length = LENGTHS[args.length]
    report, docs = fig4.inputs(args, source, configs, selection, world)
    config = configs["LogKV"]
    arch = ev._config_for_evaluation(report["checkpoint"], config["config_overrides"], config["arch_name"])
    if arch.attention_scores_scalar not in (None, arch.head_size):
        raise ValueError("Figure 5 requires attention scaling by 1/sqrt(head_size)")
    if length + args.queries > arch.block_size or args.queries > min(
        config["log_kv_prefill_block"], config["log_kv_recent_size"]
    ):
        raise ValueError("The held-out queries must fit in one causal block after the prefix")
    if length + args.queries > selection:
        from transformers import AutoTokenizer

        from eval_tasks.long_ppl.long_ppl_utils import select_documents

        tok = AutoTokenizer.from_pretrained(report["tokenizer"], local_files_only=True)
        longer = select_documents(report["books"], tok, count=args.documents, longest=length + args.queries)
        if [token_hash(ids[:selection]) for ids in longer] != report["document_sha256"]:
            raise ValueError("A selected Figure 4 book lacks enough continuation tokens for these queries")
        docs = longer
    docs = [ids[:length + args.queries] for ids in docs]
    report.pop("panel")
    report.update(
        figure4_prefix_sha256=report["document_sha256"],
        document_sha256=[token_hash(ids[:length]) for ids in docs],
        query_sha256=[token_hash(ids[length:]) for ids in docs],
        length=length, queries=args.queries, documents=len(docs), seed=args.seed, identity=args.identity,
        model=dict(name=arch.name, n_layer=arch.n_layer, n_head=arch.n_head, head_size=arch.head_size,
                   n_query_groups=arch.n_query_groups, n_embd=arch.n_embd),
        smoke=(length < 524288 or len(docs) < 2 or len(report["layers"]) != 36
               or (arch.n_layer, arch.n_head, arch.n_query_groups, arch.head_size, arch.n_embd) != (36, 32, 8, 128, 4096)),
        pipeline=fig4.pipeline_layout(configs, arch.n_layer, world),
    )
    return report, docs


@contextmanager
def observe_layer(attn, report, doc, stats, measurements):
    """Capture the post-RoPE projections before the production cache consumes the query block."""
    layer = attn.block_idx
    length, queries = report["length"], report["queries"]
    seed = None if report["identity"] else np.random.SeedSequence([report["seed"], doc, layer])
    cache = attn.kv_cache
    if cache.no_log or cache.log_scale != 1.0 or cache.ablation != "none" or cache.second_order:
        raise ValueError("Figure 5 requires first-order P3 attention with unit log-mass correction")
    keys = cache.recent_k.new_empty(cache.n_groups, length + queries, cache.k_dim)
    values = cache.recent_v.new_empty(cache.n_groups, length + queries, cache.v_dim)
    original = attn._log_kv_training_forward
    offset = 0

    def capture(q, k, v, *args, **kwargs):
        nonlocal offset
        end = offset + q.size(2)
        if offset != cache.token_count or attn._log_kv_pending is not None or end > length + queries:
            raise RuntimeError(f"Unexpected cache boundary at layer {layer}, position {offset}")
        keys[:, offset:end].copy_(k[0])
        values[:, offset:end].copy_(v[0])
        if offset == length:
            if end != length + queries:
                raise RuntimeError("Expected the complete held-out query block")
            heads = q[0].unflatten(0, (cache.n_groups, -1))
            for g, (query, group) in enumerate(zip(heads, trace.groups(), strict=True)):
                pair = group_errors(query, keys[g], values[g], *group)
                if report["identity"]:
                    for a, b in zip(*pair, strict=True):
                        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
                stats.add(doc, layer, pair)
            measurements.append(dict(layer=layer, batches=trace.batches, changed=trace.changed, total=trace.total,
                                     raw_kv_bytes=keys.nbytes + values.nbytes))
            # The following production update may evict more rows. It is outside the frozen prefix.
            hooks.close()
        offset = end
        return original(q, k, v, *args, **kwargs)

    with ExitStack() as hooks:
        trace = hooks.enter_context(PairedTrace(cache, length, seed))
        with patch.object(attn, "_log_kv_training_forward", capture):
            yield
        if offset != length + queries:
            raise RuntimeError(f"Incomplete projection capture at layer {layer}")


@torch.inference_mode()
def measure(stage, ids, report, doc, stats, rank, group):
    import eval as ev

    part = report["pipeline"][rank]
    length, device = report["length"], stage._device
    chunk = report["configs"]["LogKV"]["eval_prefill_chunk"]
    tokens = torch.as_tensor(ids, device=device, dtype=torch.long)
    ev._reset_inference_peak_memory(device)
    stage._set_eval_cache()
    layers = []
    start = time.perf_counter()
    with ExitStack() as stack:
        for block in stage.model.transformer.h:
            if block.attn.block_idx in report["layers"]:
                stack.enter_context(observe_layer(block.attn, report, doc, stats, layers))
        for offset in (*range(0, length, chunk), length):
            batch = tokens[offset:min(offset + chunk, length)] if offset < length else tokens[length:]
            hidden = None
            if part["start"]:
                hidden = torch.empty((1, batch.numel(), stage.config.n_embd), device=device, dtype=torch.bfloat16)
                dist.recv(hidden, src=rank - 1, group=group)
            out = stage.forward_chunk(batch, offset, hidden)
            if part["stop"] < stage.config.n_layer:
                dist.send(out.contiguous(), dst=rank + 1, group=group)
            elif offset < length:
                print(f"Document {doc + 1}: {offset + batch.numel()}/{length} prefix tokens", flush=True)
            del hidden, out
        ev._synchronize_inference_device(device)
    return dict(rank=rank, document=doc, layers=layers, elapsed_s=time.perf_counter() - start,
                persistent_cache_bytes=stage.cache_budget["persistent_cache_bytes"], **ev._inference_peak_memory(device))


def collect(report, docs, output, group=None):
    import eval as ev
    from litgpt.log_kv_figure4_stage import Figure4Stage

    world = report["world_size"]
    rank = dist.get_rank() if world > 1 else 0
    part = report["pipeline"][rank]
    device = report["device"]
    ev._reset_inference_peak_memory(device)
    stage = Figure4Stage(report["checkpoint"], report["tokenizer"], report["configs"]["LogKV"],
                         device, part["start"], part["stop"])
    load_peak = ev._inference_peak_memory(device)
    stats = Figure5Stats()
    rows = []
    for doc, ids in enumerate(docs):
        rows.append(measure(stage, ids, report, doc, stats, rank, group))
        print(json.dumps(rows[-1]), flush=True)
    packets = [(stats, rows, load_peak)]
    if world > 1:
        packets = [None] * world if rank == 0 else None
        dist.gather_object((stats, rows, load_peak), packets, dst=0)
        if rank:
            return
        for other, _, _ in packets[1:]:
            stats.merge(other)
    report["model_load"] = [peak for _, _, peak in packets]
    report["measurements"] = [row for _, batch, _ in packets for row in batch]
    for doc in range(len(docs)):
        samples = [x for row in report["measurements"] if row["document"] == doc for x in row["layers"]]
        if sorted(x["layer"] for x in samples) != sorted(report["layers"]):
            raise RuntimeError(f"Incomplete diagnostic layer coverage for document {doc}")
        if not report["identity"] and not any(x["changed"] for x in samples):
            raise RuntimeError(f"No labels changed on document {doc}. Cannot evaluate routing")
    stats.write(output, report["seed"])


def run(args, source, configs, world):
    start = time.perf_counter()
    rank = int(os.getenv("RANK", "0"))
    cuda = args.device == "cuda"
    if cuda and torch.cuda.device_count() < world:
        raise RuntimeError(f"Expected {world} visible CUDA devices. Use --plan to inspect the configuration offline")
    if world > 1:
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        payload = [None]
        if not rank:
            payload[0] = inputs(args, source, configs, world)
            args.output.mkdir(parents=True, exist_ok=True)
        if world > 1:
            dist.broadcast_object_list(payload, src=0)
        report, docs = payload[0]
        group = dist.new_group(backend="nccl", timeout=timedelta(hours=12)) if cuda and world > 1 else None
        collect(report, docs, args.output, group)
        if not rank:
            report["elapsed_s"] = time.perf_counter() - start
            (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Saved Figure 5 statistics in {args.output}")
    finally:
        if world > 1:
            dist.destroy_process_group()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/logkv-figure5"),
                        help="Output directory (overwrites Figure 5 CSVs and run.json)")
    parser.add_argument("--length", choices=("128k", "512k"), default="128k")
    parser.add_argument("--documents", type=int, default=1)
    parser.add_argument("--layers", help="Zero-based indices or all (default 0,17,35 at 128k, all at 512k)")
    parser.add_argument("--queries", type=int, default=32, help="Consecutive tokens after the prefix")
    parser.add_argument("--seed", type=int, default=51429)
    parser.add_argument("--identity", action="store_true", help="Replay unmodified labels and check exact cache equality")
    parser.add_argument("--checkpoint", default=os.getenv("EVAL_CHECKPOINT_DIR"))
    parser.add_argument("--tokenizer")
    parser.add_argument("--books", default=os.getenv("LONG_PPL_BOOKS"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--plan", action="store_true", help="Read the P3 configuration without weights, data or GPU")
    parser.set_defaults(panel="b")
    args = parser.parse_args(argv)
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world < 1 or int(os.getenv("LOCAL_WORLD_SIZE", str(world))) != world:
        parser.error("Use one process or a single-node torchrun launch")
    if args.documents < 1 or not 1 <= args.queries <= MARGIN or args.seed < 0:
        parser.error(f"Need positive --documents, 1 to {MARGIN} queries and a nonnegative seed")
    if not args.plan and args.output.exists() and not args.output.is_dir():
        parser.error(f"{args.output} is not a directory")
    if args.layers is None and args.length == "128k":
        args.layers = "0,17,35"
    elif args.layers == "all":
        args.layers = None
    source, configs = fig4.settings(args.length)
    config = configs["LogKV"]
    if args.plan:
        from litgpt import Config

        if int(os.getenv("RANK", "0")):
            return
        arch = Config.from_name(config["arch_name"])
        layers = fig4.layer_indices(args.layers, arch.n_layer)
        print(json.dumps(dict(length=LENGTHS[args.length], select_at=LENGTHS["512k"], queries=args.queries,
                              documents=args.documents, layers=layers, seed=args.seed, identity=args.identity,
                              pipeline=fig4.pipeline_layout({"LogKV": config}, arch.n_layer, world),
                              checkpoint=args.checkpoint or source["save_path"], books=args.books or source["long_ppl_books"],
                              config=config), indent=2))
        return
    run(args, source, {"LogKV": config}, world)


if __name__ == "__main__":
    main()
