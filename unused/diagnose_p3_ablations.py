"""Read existing P3 eval.py reports. No checkpoint, accelerator or model imports.

python -m unused.diagnose_p3_ablations
python -m unused.diagnose_p3_ablations --root /path/to/evaluate --lengths 128k --pairs

Default: print a pasteable summary for 128K through 1M, pairing samples at 128K.
Use --verbose to include paths, individual tasks and raw tier counters.
Use --pairs with no lengths for the fast header-only pass. Counts are per file:
the long-task file also contains requests unrelated to Turns.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from long_eval_plan import LENGTHS, MARGIN, RULER, ruler_tasks
from unused.summarize_k24_alpha_ab import sample_rows


REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "exp/qwen8b-32k"
FULL = CONFIGS / "eval_ulysses_p3_full.yaml"
MODES = dict(Full="none", A1="no_pool", A2="single_cluster", A3="fixed_pairs",
             A4="fixed_top", A5="single_stage", A6="none")
COMMON = tuple(ruler_tasks(LENGTHS["1m"]))
LB2 = tuple(sorted(yaml.safe_load(p.read_text())["task"]
                   for p in (REPO / "eval_tasks/longbench2").glob("[!_]*.yaml")))


def config(path):
    options = yaml.safe_load(path.read_text())
    parent = options.pop("config", None)
    return {**(config(path.with_name(parent)) if parent else {}), **options}


def locations(roots):
    """Resolve both K12 checkpoint locations and the separately pinned A6 output."""
    full = config(FULL)
    paths = [Path(r) for r in roots] if roots else [
        Path(p) / "evaluate" for p in (os.getenv("EVAL_CHECKPOINT_DIR"), full["save_path"],
                                      full["eval_checkpoint_fallback_dir"]) if p
    ]
    paths = list(dict.fromkeys(paths))
    # A1–A6 were measured against the original sink-free P3 runs.
    p3 = "ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3"
    tags = {"Full": [f"{p3}_full", p3]}
    for path in sorted(CONFIGS.glob("eval_ablation_a[1-6]_*.yaml")):
        options = config(path)
        arm = path.stem.split("_")[2].upper()
        tags[arm] = [options["eval_tag"]]
        if arm == "A6" and not roots:
            paths.append(Path(options["output_path"]).parent)
    return {arm: [root / tag for root in paths for tag in names] for arm, names in tags.items()}


def groups(length):
    return {
        "Ret": tuple(RULER[:8]), "VT": ("ruler_vt",), "Agg": ("ruler_cwe", "ruler_fwe"),
        "QA": ("ruler_qa_hotpot",), "Turns": (f"niah_turns_{length}",),
        "R12": COMMON, **({"R13": tuple(RULER)} if LENGTHS[length] <= LENGTHS["128k"] else {}),
        "LB2": LB2,
    }


def read_prefix(path):
    """eval.py writes indent=2. Stop before multi-GB samples, also check for an unfinished write."""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 128))
        if not f.read().rstrip().endswith(b"\n}"):
            raise ValueError("incomplete or not an eval.py report")
        f.seek(0)
        prefix = []
        for line in f:
            if line.startswith(b'    "samples":'):
                return json.loads(b"".join(prefix) + b'"samples":{}}}')
            prefix.append(line)
    return json.loads(b"".join(prefix))


def pressure(top, width, clusters, arm):
    """All counters use the same sum over nonempty resets, layers and KV groups."""
    requests, count, over, inserts, merges = (top[k] for k in
                                              ("requests", "clusters", "over_quota", "insertions", "merges"))
    occupied = inserts - merges
    if (min(requests, count, width, clusters) <= 0 or count % (requests * clusters)
            or not 0 <= over <= count or not 0 <= occupied <= count * width or merges < 0
            or over * (width + 1) > occupied):
        raise ValueError("inconsistent top-tier counters")
    if arm == "A4" and over:
        raise ValueError("A4 fixed_top exceeded per-cluster quota")
    if not math.isclose(top.get("over_quota_ratio", over / count), over / count, abs_tol=1e-6):
        raise ValueError("inconsistent over_quota_ratio")
    return dict(requests=requests, clusters=count, over_quota=over, over_quota_ratio=over / count,
                insertions=inserts, merges=merges, merge_fraction=merges / inserts if inserts else None,
                end_fill=occupied / (count * width), merges_per_layer_group_request=merges * clusters / count)


@dataclass
class Report:
    path: Path
    header: dict
    scores: dict
    counts: dict
    tier: dict | None


def inspect_report(path, arm, length):
    h = read_prefix(path)
    if h.get("log_kv_sink_tokens", 0) != 0:
        raise ValueError("historical P3 ablations require log_kv_sink_tokens=0")
    result = h.pop("results")
    speed = h.pop("inference_metrics", {})
    cache = h["cache_budget"]
    if not isinstance(result, dict) or not isinstance(result.get("results"), dict):
        raise ValueError("missing structured lm-eval results")
    if (h.get("log_kv_ablation", "none") != MODES[arm] or h.get("log_kv_dense_mode")
            or h.get("swa_window_size") is not None):
        raise ValueError("wrong ablation or attention mode")
    if not h.get("checkpoint_dir") or not cache.get("effective_B") or not cache.get("persistent_cache_bytes"):
        raise ValueError("missing checkpoint or cache metadata")
    if h.get("log_kv_alpha_swap_policy") != ("full" if arm == "A1" else "p3"):
        raise ValueError("unexpected Alpha policy")
    if cache["dense_reference_window_tokens"] != LENGTHS[length] + MARGIN:
        raise ValueError("wrong cache window")
    if arm == "A6" and Path(h["checkpoint_dir"]).name != "Qwen3-8B-Base":
        raise ValueError("A6 is not the pinned Base checkpoint")
    scores, counts = {}, {}
    for task in set().union(*groups(length).values()):
        key = str(LENGTHS[length]) if task in RULER else "acc"
        value = result["results"].get(task, {}).get(key + ",none")
        if value is not None and 0 <= value <= 1:
            scores[task] = value
            counts[task] = result.get("n-samples", {}).get(task, {}).get("effective", 0)
    top = speed.get("top_tier")
    tier = pressure(top, cache["effective_B"], h["log_kv_cluster_k_max"], arm) if top else None
    generated = speed.get("generate_until", [])
    lengths = [r["prompt_len"] for r in generated if r.get("prompt_len")]
    if lengths:
        h["prompt_range"] = (min(lengths), max(lengths), sum(bool(r.get("truncated_prompt_tokens")) for r in generated))
    return Report(path, h, scores, counts, tier)


def choose(directories, arm, length, *, emit=print):
    """Prefer full-size task coverage to a newer smoke run. Never average different files."""
    candidates = defaultdict(list)
    for directory in directories:
        for path in sorted((directory / f"long{length}").glob("*.json")):
            try:
                report = inspect_report(path, arm, length)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                emit(f"SKIP {path}: {exc}")
                continue
            for stage, tasks in (("ruler", set(RULER)), ("long", set(LB2) | {f"niah_turns_{length}"})):
                found = tasks.intersection(report.scores)
                if found:
                    rank = (sum(min(100, report.counts[t]) for t in found), len(found),
                            report.header.get("timestamp", ""), str(path))
                    candidates[stage].append((rank, report))
    selected = {}
    for stage, options in candidates.items():
        selected[stage] = max(options, key=lambda pair: pair[0])[1]
        if len(options) > 1:
            emit(f"NOTE {arm} {length}/{stage}: selected 1 of {len(options)} by coverage, then timestamp")
    return selected


def check_pair(full, other, arm):
    left, right = full.header, other.header
    a, b = left["cache_budget"], right["cache_budget"]
    keys = ["eval_prefill_chunk", "log_kv_recent_size", "log_kv_semantic_flush_granularity",
            "log_kv_shared_tier", "log_kv_storage_bits", "log_kv_beta_adaptive_merge"]
    if arm not in ("A1", "A2"):
        keys += ["log_kv_cluster_k_max", "log_kv_alpha_exact_tokens", "log_kv_alpha_span_max_tokens",
                 "log_kv_alpha_score", "log_kv_B_prime"]
    mismatches = [k for k in keys if left.get(k) != right.get(k)]
    if arm != "A6":
        def checkpoint(h):
            return h["checkpoint_dir"].split("/ckpt-logKV/")[-1].rstrip("/")
        if checkpoint(left) != checkpoint(right):
            mismatches.append("checkpoint_dir")
    if arm in ("A1", "A2"):
        if b["persistent_cache_bytes"] > a["persistent_cache_bytes"]:
            mismatches.append("above Full byte budget")
    else:
        for key in ("persistent_cache_bytes", "ladder_and_pool_bytes_per_layer", "effective_B", "levels"):
            if a.get(key) is None or a[key] != b.get(key):
                mismatches.append(key)
    if mismatches:
        raise ValueError("missing or mismatched " + ", ".join(mismatches))


def summarize(report, length):
    values = {}
    for name, tasks in groups(length).items():
        if report.scores.keys() >= set(tasks):
            weights = [report.counts[t] if name == "LB2" else 1 for t in tasks]
            if min(weights) > 0:
                values[name] = np.average([report.scores[t] for t in tasks], weights=weights)
    return values


def show(report, arm, length, stage):
    h, tier = report.header, report.tier
    cache = h["cache_budget"]
    print(f"{length} {arm}/{stage} {report.path}  ckpt={h['checkpoint_dir']} "
          f"git={str(h.get('git_commit'))[:8]} dirty={h.get('git_dirty')}")
    fields = " ".join(f"{name}={v*100:.2f}" for name, v in summarize(report, length).items())
    print(f"  C={cache['persistent_cache_bytes']} B'={cache['effective_B']} levels={cache.get('levels')} {fields}")
    if stage == "ruler":
        print("  " + " ".join(f"{t}={report.scores[t]*100:.2f}" for t in ("ruler_cwe", "ruler_fwe")
                               if t in report.scores))
        if "prompt_range" in h:
            low, high, truncated = h["prompt_range"]
            print(f"  prompt tokens={low}..{high} truncated={truncated}")
        if arm == "A5" and cache.get("levels") and cache["levels"] >= 4:
            # Each two overflow rows from L0 produce one row. The last private page
            # in Full already forwards without merging. Shared capacity is K * B'.
            slots = h["log_kv_cluster_k_max"] * cache["effective_B"]
            private = cache["levels"] - 1
            print(f"  archived unit rows per layer/group: Full L1 merge forced above {3*slots}; "
                  f"A5 top merge forced above {(1+2*private)*slots}")
    expected = ruler_tasks(LENGTHS[length]) if stage == "ruler" else [f"niah_turns_{length}"]
    unusual = {t: report.counts.get(t) for t in expected if report.counts.get(t) != 100}
    if unusual:
        print(f"  WARN missing or non-100 sample counts: {unusual}")
    if set(LB2) & report.counts.keys():
        missing = sorted(set(LB2) - report.counts.keys())
        n = sum(report.counts.get(t, 0) for t in LB2)
        print(f"  LB2 n={n}/503 missing={missing}")
        if n != 503 or missing:
            print("  WARN LB2 counts:", {t: report.counts.get(t) for t in LB2})
    if tier:
        print("  top_tier (whole file)", json.dumps(tier, allow_nan=False))
        if (h.get("ulysses_size") or 1) > 1:
            print("  WARN: group leader shards only")
    elif arm in ("Full", "A4", "A5"):
        print("  top_tier unavailable (not zero)")


def scores_by_doc(report, length):
    """Retain only identifiers and scores. Each Turns row is one four-turn document."""
    by_task = defaultdict(dict)
    for task, row in sample_rows(report.path, counts_only=False):
        if task not in report.scores:
            continue
        metric = str(LENGTHS[length]) if task in RULER else "acc"
        score = row[metric]
        if score == -1 and task in RULER:
            continue
        doc = row["doc_id"]
        hashes = tuple(row.get(key) for key in ("doc_hash", "prompt_hash", "target_hash"))
        if not all(hashes) or not 0 <= score <= 1 or doc in by_task[task] or row.get("filter", "none") != "none":
            raise ValueError(f"invalid or duplicate {task} sample {doc}")
        by_task[task][doc] = hashes, score
    for task, mean in report.scores.items():
        rows = by_task[task]
        if not rows or (report.counts[task] and len(rows) != report.counts[task]):
            raise ValueError(f"{task} n={len(rows)} vs expected {report.counts[task]}")
        if not math.isclose(np.mean([s for _, s in rows.values()]), mean, abs_tol=1e-6):
            raise ValueError(f"{task} sample mean differs from stored score")
    return by_task


def differences(left, right, task):
    if left.keys() != right.keys() or not left:
        raise ValueError(f"{task} different document sets")
    if any(left[doc][0] != right[doc][0] for doc in left):
        raise ValueError(f"{task} mismatched doc, prompt or target hashes")
    return np.array([right[d][1] - left[d][1] for d in sorted(left)]) * 100


def exact_mcnemar(up, down):
    """Two-sided conditional test for discordant binary scores."""
    n = up + down
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(up, down) + 1)) / (1 << n))


def paired_stats(full, other, length, draws, detail=False, *, emit=print):
    """Task-stratified paired bootstrap. Each task retains its metric's original weight."""
    rng = np.random.default_rng(20261224)
    delta, boot = {}, {}
    for task in sorted(full.keys() & other.keys()):
        try:
            d = differences(full[task], other[task], task)
        except ValueError as exc:
            emit(f"  SKIP {exc}")
            continue
        delta[task] = d
        # Sample differences by their frequencies, including fractional credit and ties.
        values, counts = np.unique(d, return_counts=True)
        boot[task] = (rng.multinomial(len(d), counts / len(d), size=draws) * values).sum(1) / len(d)
    metrics = groups(length)
    if detail:
        metrics.update({task: (task,) for task in RULER})
    result = {}
    for name, tasks in metrics.items():
        if not delta.keys() >= set(tasks):
            continue
        weights = [len(delta[t]) if name == "LB2" else 1 for t in tasks]
        point = np.average([delta[t].mean() for t in tasks], weights=weights)
        samples = np.average([boot[t] for t in tasks], weights=weights, axis=0)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        d = np.concatenate([delta[t] for t in tasks])
        result[name] = (point, lo, hi, len(d), int((d > 0).sum()), int((d < 0).sum()))
    return result


def tier_text(report):
    if not report or not report.tier:
        return "NA"
    top = report.tier
    rate = top["merge_fraction"]
    merged = f"{rate:.2%}" if rate is not None else "无插入"
    if top["merges"] and rate < 0.00005:
        merged = "<0.01%"
    return f"{merged}/{top['end_fill']:.1%}/{top['over_quota_ratio']:.1%}"


def brief(length, available, comparisons, paired, problems, qa_p):
    """Only show differences that passed the relevant checks. Never pool the two files."""
    metrics = ("Ret", "VT", "Agg", "QA", "Turns", "R12")
    rows = []
    a5 = comparisons.get("A5", {})
    deltas = [f"{m} {a5[m][0]:+.2f}" for m in metrics if m in a5]
    mode = "配对" if paired else "仅汇总"
    if deltas:
        rows.append(f"{length.upper()} {mode}  " + "  ".join(deltas))
    else:
        rows.append(f"{length.upper()} 无可用的 A5 对照")
    if paired and deltas:
        if all(m in a5 for m in metrics[:5]):
            wins = sum(a5[m][0] > 0 for m in metrics[:5])
            higher = [m for m in metrics[:5] if a5[m][1] > 0]
            lower = [m for m in metrics[:5] if a5[m][2] < 0]
            size = available["A5"]["ruler"].header["cache_budget"]["persistent_cache_bytes"]
            rows.insert(0, f"{length.upper()} 同预算 {size / 2**30:.3f} GiB，A5 有 {wins}/5 项得分更高。"
                        f"配对区间全正 {','.join(higher) or '无'}，全负 {','.join(lower) or '无'}。")
        ci = [f"{m}[{a5[m][1]:+.2f},{a5[m][2]:+.2f}]" for m in metrics if m in a5]
        if "Turns" in a5:
            _, _, _, n, up, down = a5["Turns"]
            ci.append(f"Turns {n}篇 ↑{up} ↓{down}")
        if qa_p is not None:
            ci.append(f"QA McNemar p={qa_p:.3g}")
        rows.append("  95% CI（未校正）" + " ".join(ci))
    if length == "128k" and paired:
        # Secondary contrasts chosen for the ablation questions, regardless of sign.
        focus = (("A1", "Ret"), ("A1", "Turns"), ("A2", "VT"), ("A2", "Ret"),
                 ("A3", "Ret"), ("A4", "Ret"), ("A6", "Ret"), ("A6", "QA"))
        other = []
        for arm, name in focus:
            if name in comparisons[arm]:
                point, lo, hi = comparisons[arm][name][:3]
                other.append(f"{arm}/{name}{point:+.1f}" + ("*" if lo > 0 or hi < 0 else ""))
        if other:
            rows.append("  其他变体−Full（*区间不含0） " + " ".join(other))
    if length == "128k":
        tiers = [f"{arm} {tier_text(available[arm].get('ruler'))}" for arm in ("Full", "A4", "A5")]
        rows.append("  RULER 顶层（合并/插入、末态占用、超额簇） " + "  ".join(tiers))
    else:
        top = available["A5"].get("ruler")
        if top and top.tier:
            rows[0] += "  A5顶层合并/插入 " + tier_text(top).split("/")[0]
    for arm, reports in available.items():
        for stage, report in reports.items():
            expected = ruler_tasks(LENGTHS[length]) if stage == "ruler" else [f"niah_turns_{length}"]
            if any(report.counts.get(t) != 100 for t in expected):
                problems.add(f"{stage}缺项或非100题")
            if stage == "long":
                n = sum(report.counts.get(t, 0) for t in LB2)
                if n != 503 or not report.counts.keys() >= set(LB2):
                    problems.add(f"LB2 {n}/503")
            elif report.header.get("prompt_range", (0, 0, 0))[2]:
                problems.add("RULER有截断")
            if report.tier and (report.header.get("ulysses_size") or 1) > 1:
                problems.add("顶层仅组首分片")
    if problems:
        rows.append("  注意 " + "、".join(sorted(problems)[:6]) + (" 等" if len(problems) > 6 else ""))
    return rows


def run_length(paths, length, draws, paired, verbose):
    problems = set()
    comparisons = defaultdict(dict)
    qa_p = None

    def emit(line):
        if verbose:
            print(line, flush=True)
        if line.strip().startswith("SKIP"):
            problems.add("有文件或样本被跳过")
        if line.startswith("NOTE"):
            problems.add("多份报告按覆盖率和时间选择")

    arms = MODES if length == "128k" else ("Full", "A4", "A5")
    available = {arm: choose(paths[arm], arm, length, emit=emit) for arm in arms}
    if verbose:
        for arm, reports in available.items():
            for stage, report in reports.items():
                show(report, arm, length, stage)
    if not any(available.values()):
        reason = "没有有效报告" if problems else "未找到报告"
        return False, [f"{length.upper()} {reason}"]
    ok = True
    for stage in ("ruler", "long"):
        full = available["Full"].get(stage)
        if not full:
            problems.add(f"缺Full/{stage}")
            emit(f"{length}/{stage}: missing Full, cannot pair")
            ok = False
            continue
        rows = None
        for arm in list(arms)[1:]:
            other = available[arm].get(stage)
            if not other:
                problems.add(f"缺{arm}/{stage}")
                emit(f"{length}/{stage}: missing {arm}")
                ok = False
                continue
            try:
                check_pair(full, other, arm)
                emit(f"{length}/{stage} {arm} vs Full: budget OK")
                if not paired:
                    before, after = summarize(full, length), summarize(other, length)
                    for metric in before.keys() & after.keys():
                        comparisons[arm][metric] = ((after[metric] - before[metric]) * 100,)
                    continue
                if rows is None:
                    rows = scores_by_doc(full, length)
                variant_rows = scores_by_doc(other, length)
                stats = paired_stats(rows, variant_rows, length, draws, detail=arm == "A5", emit=emit)
                comparisons[arm].update(stats)
                for name, (point, lo, hi, n, up, down) in stats.items():
                    extra = ""
                    if name == "QA" and all(s in (0, 1) for data in (rows, variant_rows)
                                            for _, s in data["ruler_qa_hotpot"].values()):
                        p = exact_mcnemar(up, down)
                        if arm == "A5":
                            qa_p = p
                        extra = f" exact_McNemar_p={p:.5g}"
                    emit(f"  {name:18s} {point:+6.2f} [{lo:+6.2f},{hi:+6.2f}] n={n} up={up} down={down}{extra}")
                if not summarize(full, length).keys() <= stats.keys() or not stats:
                    problems.add(f"{arm}/{stage}配对不全")
                    emit("  INCOMPLETE paired metrics")
                    ok = False
            except (ValueError, KeyError, TypeError, OSError) as exc:
                reason = "配置或预算不符" if str(exc).startswith("missing or mismatched") else "样本异常"
                problems.add(f"{arm}/{stage}{reason}")
                emit(f"  SKIP {arm} vs Full {stage}: {exc}")
                ok = False
    return ok, brief(length, available, comparisons, paired, problems, qa_p)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", help="evaluate/ directory, repeatable")
    parser.add_argument("--lengths", nargs="+", choices=LENGTHS, default=["128k", "256k", "512k", "1m"])
    parser.add_argument("--pairs", nargs="*", choices=LENGTHS, default=["128k"], help="lengths to stream for pairing")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--verbose", action="store_true", help="show full diagnostics before the summary")
    args = parser.parse_args(argv)
    if args.draws < 100:
        parser.error("--draws must be >= 100")
    paths = locations(args.root)
    if args.verbose:
        print("Search roots:", *dict.fromkeys(str(d.parent) for dirs in paths.values() for d in dirs))
        print("Variant minus Full, pp [paired 95% bootstrap CI, unadjusted]. up/down = documents with higher/lower scores.")
        print("R12 = 12 common RULER tasks. R13 adds SQuAD. QA = HotpotQA. LB2 = sample-weighted.")
    results = [run_length(paths, name, args.draws, name in args.pairs, args.verbose) for name in args.lengths]
    complete = all(ok for ok, _ in results)
    print("=== P3 消融摘要 | A5 (Flat Merge) − Full，单位 pp，R12 为共同 12 项 ===")
    for _, lines in results:
        print(*lines, sep="\n")
    if not complete:
        print("INCOMPLETE 部分结果缺失或未通过核验，详见 --verbose")
    print("=== 摘要结束 ===")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
