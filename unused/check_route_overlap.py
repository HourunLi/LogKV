"""GPU check for LOGKV_ROUTE_OVERLAP: overlapped route decisions must change nothing.

Runs the default route (attach + Alpha + Beta + Gamma) through the real training path
(LogKVStreamTrainingAttention forward, then backward replay) and through
prefill-style add_recent, once with decisions on the main stream and once on
the side stream. Outputs, gradients, every cache buffer and the host mirrors
must match bit for bit; the JSON line also reports both wall times.
Backward uses strict deterministic algorithms: FlashAttention's default dQ
reduction is not bitwise reproducible, even with overlap disabled. Forward
timings retain the normal execution mode; this setting is only for the check.

The shared-pool mode uses a tiny two-layer GPT to check actual prefill commits
and decode. Its controls are --clusters, --B and --device.

    python unused/check_route_overlap.py --shared-pool --B 695
    python unused/check_route_overlap.py --blocks 16 --groups 8
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Set before CUDA creates a cuBLAS handle; replay may use cuBLAS under the
# strict backward check. Respect an explicit workspace configuration.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from litgpt.alpha_log_kv import CueStream
from litgpt.config import Config
from litgpt.log_kv_cache import LogStructuredKVCache, LogKVStreamTrainingAttention
from litgpt.model import GPT

HOST_STATE = ("_semantic_counts", "_semantic_alive", "_semantic_n_total", "_semantic_p_hi_c",
              "_semantic_level0_phase", "_alpha_spans", "_alpha_positions", "alpha_count")


def make_cache(args, overlap, device, batch):
    n = args.blocks * args.tokens + args.tokens
    cache = LogStructuredKVCache(
        (batch, args.groups, n, args.dim), (batch, args.groups, n, args.dim), B=args.B,
        recent_size=args.tokens, semantic_flush_granularity=args.tokens, semantic_clusters=True,
        cluster_k_max=args.clusters, semantic_anchor_mode="post_rope_mean" if args.group_pool else "mid", semantic_centroid_backend="parallel",
        allocate_second_order=False, semantic_replay_updates=True, alpha_exact_tokens=args.exact,
        alpha_span_max_tokens=args.span, beta_novelty=True, beta_adaptive_merge=True,
        gamma_level0_reinsert=True, gamma_top_merge="lightest", gamma_cue_tokens=args.cue,
        **args.group_options,
        device=device, dtype=torch.bfloat16, cos_cache=torch.ones(n, args.dim, device=device),
        sin_cache=torch.zeros(n, args.dim, device=device), rope_n_elem=args.dim,
    )
    cache._route_overlap = overlap
    if args.cue:
        # Synthetic Zipf token ids so that some opening tokens recur (the default route has cues on).
        ids = np.random.default_rng(7).zipf(1.3, size=(batch, n)) % 50000
        kinds = np.zeros_like(ids)
        kinds[:, args.cue // 2] = 2
        cache.cue_stream = CueStream(args.cue)
        cache.cue_stream.ingest(ids, kinds, [0] * batch)
    return cache


def compare(a, b, label):
    for name, value in a.named_buffers():
        assert_equal(value, b.get_buffer(name), f"{label}: buffer {name}")
    for name in HOST_STATE:
        assert getattr(a, name) == getattr(b, name), f"{label}: host state {name} differs"


def assert_equal(a, b, label):
    # Zero tolerance keeps real stream/replay errors visible, with the mismatch
    # count and greatest absolute/relative differences in the failure report.
    torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda message: f"{label}: {message}")
    if not torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8)):
        raise AssertionError(f"{label}: tensor bytes differ")


def backward_exact(loss):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        # warn_only=True would still run FlashAttention's nondeterministic path.
        torch.use_deterministic_algorithms(True, warn_only=False)
        loss.backward()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@torch.no_grad()
def check_prefill_pipeline(device, *, mode="direct_int8", group_budgets_path=None, clusters=2, width=2):
    """Compare inline commits to overlapping commits in an actual two-layer forward."""
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required to check prefill overlap")
    torch.manual_seed(212)
    block_size, prefill_end = 16, 96
    cfg = Config(block_size=128, n_layer=2, n_embd=256, n_head=2, n_query_groups=2,
                 padded_vocab_size=32, rotary_percentage=1.)
    model = GPT(cfg).to(device=device, dtype=torch.bfloat16).eval()
    model.set_alpha_span_boundary_ids([0, 4, 7], literal_texts=[f" w{i}" for i in range(32)])
    ids = torch.randint(32, (1, prefill_end + 3), device=device)
    starts = list(range(0, prefill_end, block_size)) + [prefill_end, prefill_end + 1, prefill_end + 2]
    ends = starts[1:] + [ids.size(1)]
    runs, report = [], {}
    route = LogStructuredKVCache._route_decision_stream

    for overlap in (False, True):
        model.set_log_kv_cache(batch_size=1, device=device, dtype=torch.bfloat16,
            B=128, B_prime=width, recent_size=block_size, prefill_block=block_size,
            semantic_flush_granularity=block_size, second_order_scale=0, semantic_clusters=True,
            cluster_k_max=clusters, semantic_anchor_mode="post_rope_mean", alpha_exact_tokens=8,
            alpha_span_max_tokens=2, beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
            storage_bits=8, budget_mode=mode, sink_tokens=2, shared_tier=True,
            group_budgets_path=group_budgets_path, gamma_surprisal="word_first")
        caches = [block.attn.kv_cache for block in model.transformer.h]
        for cache in caches:
            cache._route_overlap = overlap
            if not overlap:
                cache.sim_round_ladder = cache.sim_round_pool = None
        side_flushes = prefill_side_flushes = deferred_blocks = 0

        def count_side(cache, *inputs):
            nonlocal side_flushes
            stream = route(cache, *inputs)
            side_flushes += int(stream is not None)
            return stream

        def before_second_layer(_layer, inputs):
            nonlocal deferred_blocks
            if inputs[0].size(1) == block_size:
                deferred_blocks += int(caches[0].token_count == caches[1].token_count)

        hook = model.transformer.h[1].register_forward_pre_hook(before_second_layer)
        try:
            with patch.object(LogStructuredKVCache, "_route_decision_stream", count_side):
                logits = []
                for start, end in zip(starts, ends):
                    logits.append(model(ids[:, start:end], torch.arange(start, end, device=device)))
                    assert all(cache.token_count == end - end % 2 for cache in caches), "cache commit missed chunk boundary"
                    if end == prefill_end:
                        prefill_side_flushes = side_flushes
        finally:
            hook.remove()

        active = overlap and device.type == "cuda"
        expected_deferred = prefill_end // block_size if active else 0
        assert deferred_blocks == expected_deferred, f"deferred {deferred_blocks} blocks, expected {expected_deferred}"
        assert bool(prefill_side_flushes) == active, f"unexpected prefill side-stream flush count: {prefill_side_flushes}"
        report[f"side_flushes_overlap_{overlap}"] = prefill_side_flushes
        report[f"deferred_blocks_overlap_{overlap}"] = deferred_blocks
        runs.append((torch.cat(logits, dim=1), caches))

    (reference, baseline), (actual, fast) = runs
    assert_equal(reference, actual, "prefill and decode logits")
    for layer, (inline, deferred) in enumerate(zip(baseline, fast)):
        if group_budgets_path is None:
            assert inline.alpha_pos.shape == inline.alpha_valid.shape == (1, inline.alpha_exact_tokens)
            assert not hasattr(inline, "pool_offsets")
        compare(inline, deferred, f"prefill layer {layer}")
    return dict(report, bitwise_equal=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in [("blocks", 8), ("tokens", 2048), ("dim", 128), ("groups", 8), ("heads", 16),
                          ("clusters", 12), ("B", 128), ("exact", 256), ("span", 64), ("cue", 64)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--device", default="cuda", help="cpu only dry-runs the harness: no streams, nothing overlaps")
    pool = p.add_mutually_exclusive_group()
    pool.add_argument("--group-pool", action="store_true", help="exercise the v2 group pool, int8 packing and CUDA side stream")
    pool.add_argument("--shared-pool", action="store_true",
                      help="check shared-pool int8 side streams and delayed layer commits with a tiny two-layer model")
    args = p.parse_args()
    if args.shared_pool:
        report = check_prefill_pipeline(args.device, clusters=args.clusters, width=args.B)
        print(json.dumps(dict(report, clusters=args.clusters, B_prime=args.B, device=args.device)), flush=True)
        return
    with TemporaryDirectory() as directory:
        args.group_options = {}
        if args.group_pool:
            quota = [args.exact] * args.groups
            if args.groups > 1:
                quota[0] -= 1
                quota[-1] += 1
            budgets = Path(directory) / "groups.json"
            budgets.write_text(json.dumps([quota]))
            args.group_options = dict(storage_bits=8, shared_tier=True, budget_mode="direct_int8", B_prime=args.B,
                                      gamma_level_slack=0, group_budgets_path=str(budgets))
        check(args)


def check(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is required: the overlap only exists on CUDA streams")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    torch.manual_seed(7)
    total = args.blocks * args.tokens
    protos = torch.randn(args.groups, 24, args.dim, device=device) * 4
    labels = torch.randint(24, (args.groups, total), device=device)
    k = (protos.gather(1, labels[..., None].expand(-1, -1, args.dim))
         + torch.randn(args.groups, total, args.dim, device=device))[None].to(torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(1, args.heads, total, args.dim, device=device, dtype=torch.bfloat16)
    ends = [[(i % 11) == 10 for i in range(total)]]
    report = {}

    # Training path: streamed attention reads the cache between flushes.
    if not args.group_pool:
        results = []
        for overlap in (False, True):
            cache = make_cache(args, overlap, device, 1)
            qi, ki, vi = (x.clone().requires_grad_() for x in (q, k, v))
            sync()
            start = time.perf_counter()
            y = LogKVStreamTrainingAttention.apply(qi, ki, vi, cache, args.dim ** -.5, args.tokens, 0., ki, ends)
            sync()
            forward = time.perf_counter() - start
            backward_exact(y.float().square().mean())
            sync()
            report[f"train_forward_s_overlap_{overlap}"] = forward
            results.append((cache, y.detach(), qi.grad, ki.grad, vi.grad))
        (base, *tensors), (fast, *fast_tensors) = results
        compare(base, fast, "training")
        for name, a, b in zip(("y", "dq", "dk", "dv"), tensors, fast_tensors):
            assert_equal(a, b, f"training: {name} differs with overlap")

    # Prefill path: add_recent with a busy main stream between blocks.
    caches, outputs = [], []
    for overlap in (False, True):
        cache = make_cache(args, overlap, device, 1)
        busy = torch.randn(4096 if device.type == 'cuda' else 64, 4096 if device.type == 'cuda' else 64,
                           device=device, dtype=torch.bfloat16)
        sync()
        start = time.perf_counter()
        output = []
        side_calls = 0
        decide = cache._route_decision_stream

        def count_side(*inputs):
            nonlocal side_calls
            stream = decide(*inputs)
            side_calls += int(stream is not None)
            return stream

        with torch.no_grad(), patch.object(cache, "_route_decision_stream", side_effect=count_side):
            for block in range(args.blocks):
                rows = slice(block * args.tokens, (block + 1) * args.tokens)
                if args.group_pool:
                    from litgpt.log_kv_cache import log_kv_chunk_attention
                    output.append(log_kv_chunk_attention(cache, q[:, :, rows], k[:, :, rows], v[:, :, rows],
                                                         args.dim ** -.5, second_order_scale=0))
                else:
                    cache._semantic_attention_plan()
                busy = busy @ busy / 64  # Stand-in for the attention queued before each flush.
                cache.add_recent(k[:, :, rows], v[:, :, rows], k_raw=k[:, :, rows],
                                 span_ends=[row[rows] for row in ends])
        sync()
        if overlap and args.group_pool and device.type == "cuda" and not side_calls:
            raise AssertionError("no group flush used the side stream; run at least three full blocks")
        report[f"side_flushes_overlap_{overlap}"] = side_calls
        report[f"prefill_s_overlap_{overlap}"] = time.perf_counter() - start
        caches.append(cache)
        outputs.append(output)
    compare(*caches, "prefill")
    for a, b in zip(*outputs):
        assert_equal(a, b, "prefill outputs")
    print(json.dumps({**vars(args), **report, "bitwise_equal": True, "deterministic_backward": not args.group_pool,
                      "torch": torch.__version__,
                      "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}),
          flush=True)


if __name__ == "__main__":
    main()
