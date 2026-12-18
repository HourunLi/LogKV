"""D19 and D23. Fresh, paired 128K four-target generation, sharded by prompt across local GPUs.

P3 and P3 + D18 share one model and the same tokenized prompt, with independent cache
lifetimes. The D13 report contributes only checkpoint/settings and excluded prompt hashes.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from argparse import Namespace
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from unused.niah_d15 import TASKS, report_header
from unused.summarize_k24_alpha_ab import iter_reports, latest_reports, sample_rows

POLICIES = {"P3": "p3", "D18": "p3_joint"}


def fingerprint(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def archive(source):
    path = Path(source)
    if path.is_dir():
        report = latest_reports(path, None).get("ruler")
        if not report:
            raise FileNotFoundError(f"No RULER eval_results_*.json in {path}")
        path = report[0]
    config, _ = report_header(path, "P3")
    hashes, counts = set(), Counter()
    for task, sample in sample_rows(path, counts_only=False):
        if task not in TASKS:
            continue
        h = fingerprint(sample["arguments"][0][0])
        if h != sample["prompt_hash"] or h in hashes or "131072" not in sample:
            raise ValueError(f"{path}: invalid or duplicate 128K prompt for {task}: {h}")
        hashes.add(h)
        counts[task] += 1
    if counts != {task: 100 for task in TASKS}:
        raise ValueError(f"Expected 100 archived prompts per task, got {counts}")
    return path, config, hashes


def d23_inputs(d19, d13, out):
    """Use the D19 checkpoint and exclude all historical prompts, independent of their scores."""
    from unused.niah_d21 import load_d19

    old = load_d19(d19)
    checkpoint = old[0]["checkpoint"]
    previous = {r["prompt_hash"] for r in old}
    # A newer evaluation in the same directory must not hide the original D13 run.
    d13 = Path(d13)
    if d13.is_dir():
        reports = [
            path
            for stage, (path, fields) in iter_reports(d13)
            if stage == "ruler" and set(TASKS).issubset(fields["benchmark"].split(","))
        ]
        if not reports:
            raise FileNotFoundError(f"No D13 RULER eval_results_*.json with both tasks in {d13}")
    else:
        reports = [d13]
    outputs = {p.resolve() for p in (out, out.with_suffix(".partial"), out.with_suffix(".summary.json"))}
    if len(outputs) != 3 or outputs.intersection(p.resolve() for p in [Path(d19), *reports]):
        raise ValueError("D23 output, temporary file and summary must be distinct from the inputs")
    official = set()
    for path in reports:
        _, (original, _, _), hashes = archive(path)
        if Path(original.split("/ckpt-logKV/")[-1]) != Path(checkpoint.split("/ckpt-logKV/")[-1]):
            raise ValueError(f"D13 and D19 checkpoint mismatch: {original} vs {checkpoint}")
        official.update(hashes)
    if official & previous:
        raise ValueError("D13 and D19 contain overlapping prompts")
    sources = dict(
        d19_from=str(d19), d13_reports=list(map(str, reports)), excluded_d13=len(official), excluded_d19=len(previous)
    )
    return checkpoint, official | previous, sources


def fresh_samples(args, tokenizer, excluded, ruler_samples, render_prompt):
    seen = set(excluded)
    samples = []
    for offset, task in enumerate(TASKS):
        seed = args.seed + offset
        spec = Namespace(task=task, samples=args.samples, seed=seed, length=args.length)
        generated = ruler_samples(spec, tokenizer)
        if len(generated) != args.samples:
            raise ValueError(f"{task}: expected {args.samples} samples, got {len(generated)}")
        for index, doc in enumerate(generated):
            prompt = render_prompt(doc)
            h = fingerprint(prompt)
            if h in seen:
                raise ValueError(f"{task} #{index}: repeated prompt {h}. Choose another --seed.")
            seen.add(h)
            refs = list(map(str, doc["outputs"]))
            if len(refs) != 4 or len(set(refs)) != 4 or any(v not in doc["input"] for v in refs):
                raise ValueError(f"{task} #{index}: expected four distinct targets in the context")
            samples.append(
                dict(task=task, index=index, seed=seed, length=args.length, target=refs, prompt=prompt, prompt_hash=h)
            )
    return samples


def select_arm(lm, arm):
    lm._set_eval_cache()
    for block in lm.model.transformer.h:
        block.attn.kv_cache.alpha_swap_policy = POLICIES[arm]


def score_generation(generated, targets):
    hits = [v for v in targets if v in generated]
    numbers = re.findall(r"\d+", generated)
    wrong = [v for v in numbers if v not in targets]
    return dict(
        generated=generated,
        hits=hits,
        score=len(hits) / 4,
        wrong_numbers=len(wrong),
        wrong_7digit=sum(len(v) == 7 for v in wrong),
        repeats=len(numbers) - len(set(numbers)),
    )


@torch.inference_mode()
def paired(lm, sample, max_new, rank, local_index):
    ids = lm.tokenizer.encode(sample["prompt"]).to(lm._device)
    n = len(ids)
    if not 0.9 * sample["length"] <= n <= sample["length"] or n + max_new > lm.model.max_seq_length:
        raise ValueError(f"Unexpected prompt length {n} for {sample['prompt_hash']}, refusing truncation")
    if local_index == 0:
        # Warm the prefill kernels on one outer chunk, outside the timed, empty-cache runs.
        select_arm(lm, "P3")
        chunk = ids[: lm._prefill_chunk()]
        lm._forward(chunk, 0, len(chunk) - 1)
        lm._reset_eval_cache()

    order = list(POLICIES)
    if (local_index + rank) % 2:
        order.reverse()
    row = dict(prompt_hash=sample["prompt_hash"], tokens=n, rank=rank, order=order, max_new=max_new)
    for arm in order:
        select_arm(lm, arm)
        timing = {}
        try:
            out = lm._generate_chunked(
                ids, n + max_new, temperature=0.0, top_k=None, top_p=0.0, timing=timing, time_prefill_forward=True
            )
        finally:
            lm._reset_eval_cache()
        generated = lm.tokenizer.decode(out[n:])
        row[arm] = dict(
            swap_policy=POLICIES[arm],
            **score_generation(generated, sample["target"]),
            generated_tokens=timing["generated_tokens"],
            prefill_time_s=timing["prefill_forward_s"],
            ttft_ms=timing["prefill_time_s"] * 1000,
        )
    a, b = (set(row[arm]["hits"]) for arm in POLICIES)
    row.update(
        rescued=sorted(b - a),
        regressed=sorted(a - b),
        net=len(b) - len(a),
        prefill_delta_s=row["D18"]["prefill_time_s"] - row["P3"]["prefill_time_s"],
    )
    return row


def summarize(rows):
    n = len(rows)
    rescued = sum(len(r["rescued"]) for r in rows)
    regressed = sum(len(r["regressed"]) for r in rows)
    result = dict(
        prompts=n,
        targets=4 * n,
        rescued=rescued,
        regressed=regressed,
        net=rescued - regressed,
        improved=sum(r["net"] > 0 for r in rows),
        worse=sum(r["net"] < 0 for r in rows),
        tied=sum(r["net"] == 0 for r in rows),
        changed_at_tie=sum(r["net"] == 0 and bool(r["rescued"]) for r in rows),
    )
    for arm in POLICIES:
        hits = [len(r[arm]["hits"]) for r in rows]
        times = [r[arm]["prefill_time_s"] for r in rows]
        result[arm] = dict(
            hits=sum(hits),
            recall=sum(hits) / (4 * n),
            hits_0_to_4=[hits.count(i) for i in range(5)],
            at_least_two=sum(k >= 2 for k in hits) / n,
            all_four=hits.count(4) / n,
            mean_prefill_s=statistics.mean(times),
            median_prefill_s=statistics.median(times),
            **{k: sum(r[arm][k] for r in rows) for k in ("wrong_numbers", "wrong_7digit", "repeats")},
        )
    result["median_paired_delta_s"] = statistics.median(r["prefill_delta_s"] for r in rows)
    result["prefill_change"] = result["D18"]["mean_prefill_s"] / result["P3"]["mean_prefill_s"] - 1
    return result


def run(args, rank, world_size, build_lm, ruler_samples, render_prompt):
    out = Path(args.out)
    d23 = getattr(args, "d23_from", None)
    label = "D23" if d23 else "D19"
    if d23:
        from unused import niah_d22b

    setup = [None]
    if rank == 0:
        if d23:
            checkpoint, excluded, sources = d23_inputs(*d23, out)
            setup[0] = (checkpoint, {}, None)
            print(f"D23: excluded D13={sources['excluded_d13']} D19={sources['excluded_d19']}", flush=True)
        else:
            report, setup[0], excluded = archive(args.d19_from)
            if report.resolve() in (out.resolve(), out.with_suffix(".summary.json").resolve()):
                raise ValueError("D19 output must differ from the P3 report")
            sources = dict(report=str(report))
            print(f"D19: excluded {len(excluded)} D13 prompts from {report}", flush=True)
    if world_size > 1:
        dist.broadcast_object_list(setup, src=0)
    args.checkpoint, args.d15_settings, args.d15_tokenizer = setup[0]
    _, lm = build_lm(args)
    settings = dict(
        checkpoint=str(lm.checkpoint_dir),
        cluster_k_max=lm.log_kv_cluster_k_max,
        B_prime=lm.log_kv_B_prime,
        alpha_exact_tokens=lm.log_kv_alpha_exact_tokens,
        alpha_score=lm.log_kv_alpha_score,
        span_max_tokens=lm.log_kv_alpha_span_max_tokens,
        recent_size=lm.log_kv_recent_size,
        flush_size=lm.log_kv_semantic_flush_granularity,
        prefill_chunk=lm._prefill_chunk(),
    )
    if d23:
        settings.update(length=args.length, max_new=args.max_new)
        for key, value in niah_d22b.SETTINGS.items():
            if settings[key] != value:
                raise ValueError(f"D23 requires D22-B {key}={value}, got {settings[key]}")

    shards = None
    if rank == 0:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(lm.tokenizer_dir)
        samples = fresh_samples(args, tokenizer, excluded, ruler_samples, render_prompt)
        shards = [samples[i::world_size] for i in range(world_size)]
        print(f"{label}: {len(samples)} unique fresh prompts, overlap=0. {lm.checkpoint_dir}", flush=True)
    if world_size > 1:
        dest = [None]
        dist.scatter_object_list(dest, shards, src=0)
        local = dest[0]
    else:
        local = samples
    results = []
    for j, sample in enumerate(local):
        if d23:
            results.append(niah_d22b.replay(lm, settings | sample, rank, j, fresh=True))
            continue
        row = paired(lm, sample, args.max_new, rank, j)
        results.append(row)
        print(
            f"D19 rank {rank} {sample['task']} #{sample['index']} "
            f"hits={len(row['P3']['hits'])}->{len(row['D18']['hits'])} "
            f"rescued={len(row['rescued'])} regressed={len(row['regressed'])} "
            f"prefill={row['P3']['prefill_time_s']:.3f}->{row['D18']['prefill_time_s']:.3f}s",
            flush=True,
        )

    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(results, gathered, dst=0)
        if rank:
            return
        results = [r for shard in gathered for r in shard]
    by_hash = {r["prompt_hash"]: r for r in results}
    if len(results) != len(samples) or by_hash.keys() != {s["prompt_hash"] for s in samples}:
        raise ValueError(f"Missing or duplicate {label} pairs")
    rows = [s | settings | by_hash[s["prompt_hash"]] for s in samples]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(out)
    summary = dict(**sources, excluded=len(excluded), overlap=len(by_hash.keys() & excluded), **settings)
    if d23:
        summary.update(seeds={s["task"]: s["seed"] for s in samples}, beam_width=2, length_penalty=1.0)
        summary.update(niah_d22b.summarize(rows, label))
    else:
        summary.update(summarize_tasks(rows))
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"{label} saved {out} and {summary_path}")


def summarize_tasks(rows):
    summary = {}
    for task in (*TASKS, "all"):
        s = summarize([r for r in rows if task == "all" or r["task"] == task])
        summary[task] = s
        print(
            f"\nD19 {task} n={s['prompts']} rescued={s['rescued']} regressed={s['regressed']} "
            f"net={s['net']:+d} improved/tied/worse={s['improved']}/{s['tied']}/{s['worse']}"
        )
        for arm in POLICIES:
            a = s[arm]
            print(
                f"  {arm} hits={a['hits']}/{s['targets']} recall={a['recall']:.2%} "
                f"0–4={a['hits_0_to_4']} >=2={a['at_least_two']:.2%} all4={a['all_four']:.2%} "
                f"wrong7={a['wrong_7digit']} wrong={a['wrong_numbers']} repeats={a['repeats']} "
                f"prefill mean/median={a['mean_prefill_s']:.3f}/{a['median_prefill_s']:.3f}s"
            )
        print(f"  prefill change={s['prefill_change']:+.2%} paired median={s['median_paired_delta_s']:+.3f}s")
    return summary
