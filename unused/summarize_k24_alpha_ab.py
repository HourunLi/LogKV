"""Count or compare K24 Alpha cache/Hybrid samples saved by eval.sh."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter


LENGTHS = dict(zip(("32k", "64k", "128k", "256k", "512k", "1m"), (2**n for n in range(15, 21))))
ARM_PREFIX = "ulysses_k12_checkpoint_k24_p1024_"
ARMS = ("alpha_cache", "hybrid")
STAGES = ("ruler", "long_tasks")
SETTINGS = ("checkpoint_dir", "metadata", "log_kv_cluster_k_max", "log_kv_alpha_exact_tokens",
            "log_kv_B_prime", "log_kv_copy_pool_tokens", "log_kv_alpha_hybrid")


def iter_reports(directory, run=None):
    pattern = f"{run}_*.json" if run else "eval_results_*.json"
    for path in sorted(directory.glob(pattern)):
        fields = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith('  "results":'):
                    break
                for field in (*SETTINGS, "benchmark"):
                    if line.startswith(f'  "{field}":'):
                        value = line.split(":", 1)[1].strip().rstrip(",")
                        if value == "{":
                            lines = [value]
                            for inner in stream:
                                lines.append(inner)
                                if inner.startswith("  }"):
                                    break
                            value = "".join(lines).rstrip().rstrip(",")
                        fields[field] = json.loads(value)
                        break
        tasks = fields["benchmark"].split(",")
        ruler = all(task.startswith(("ruler_", "niah_")) and not task.startswith("niah_turns_")
                    for task in tasks)
        yield "ruler" if ruler else "long_tasks", (path, fields)


def latest_reports(directory, run):
    return dict(iter_reports(directory, run))


def sample_rows(path, counts_only):
    # eval.py writes indent=2. Stream one sample at a time so million-token
    # prompts from an entire stage do not have to fit in memory together.
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.rstrip() == '    "samples": {':
                break
        else:
            raise ValueError(f"{path}: missing saved samples")
        task = None
        for line in stream:
            if line.startswith("    }"):
                return
            if line.startswith('      "') and line.rstrip().endswith("["):
                task = json.loads(line.strip()[:-1].rstrip().removesuffix(":"))
            if not line.startswith("        {"):
                continue
            if counts_only:
                yield task, None
                continue
            lines = [line]
            for inner in stream:
                lines.append(inner)
                if inner.startswith("        }"):
                    break
            yield task, json.loads("".join(lines).rstrip().rstrip(","))
    raise ValueError(f"{path}: incomplete saved samples")


def paired_rows(path, length):
    tasks = {}
    for task, sample in sample_rows(path, counts_only=False):
        rows = tasks.setdefault(task, {})
        doc_id = sample["doc_id"]
        if doc_id in rows:
            raise ValueError(f"{path}: duplicate {task} doc_id={doc_id}")
        hashes = tuple(sample.get(key) for key in ("doc_hash", "prompt_hash", "target_hash"))
        if not all(hashes):
            payload = json.dumps([sample["arguments"], sample["target"]], sort_keys=True)
            hashes = (hashlib.sha256(payload.encode()).hexdigest(),)
        score = None
        if not task.startswith("long_ppl"):
            for metric in (str(length), "acc", "score", "exact_match"):
                if metric in sample:
                    score = float(sample[metric])
                    break
            if score is None or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{path}: missing or invalid answer score for {task} doc_id={doc_id}")
        rows[doc_id] = hashes, score
    return tasks


def verify_settings(cache, hybrid):
    expected = (24, 1024, 364, 0)
    keys = SETTINGS[2:-1]
    if tuple(cache[key] for key in keys) != expected:
        raise ValueError(f"Expected K24, Alpha P1024, B′364 and zero copy slots, got {cache}")
    if any(cache[key] != hybrid[key] for key in SETTINGS[:-1]):
        raise ValueError("Checkpoint, length metadata or cache settings differ between arms")
    if cache["log_kv_alpha_hybrid"] or not hybrid["log_kv_alpha_hybrid"]:
        raise ValueError("Expected cache first and Hybrid second")


def compare(cache, hybrid, task):
    shared = cache.keys() & hybrid.keys()
    if cache.keys() != hybrid.keys():
        return len(shared), "", "", "", "", "different_doc_ids"
    if any(cache[key][0] != hybrid[key][0] for key in shared):
        return 0, "", "", "", "", "prompt_or_target_mismatch"
    if not shared:
        return 0, "", "", "", "", "no_samples"
    pairs = [(cache[key][1], hybrid[key][1]) for key in shared]
    if task.startswith("long_ppl"):
        return len(pairs), "", "", "", "", "perplexity"
    delta = math.fsum(after - before for before, after in pairs) / len(pairs)
    if task.startswith("infinitebench_longbook_sum_eng"):
        return len(pairs), "", "", "", f"{delta:.6f}", "rouge"
    rescued = sum(before < 1 and after == 1 for before, after in pairs)
    regressed = sum(before == 1 and after < 1 for before, after in pairs)
    return len(pairs), rescued, regressed, rescued - regressed, f"{delta:.6f}", "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluate", type=Path, help="checkpoint's evaluate/ directory")
    parser.add_argument("--run", help="EVAL_RESULT_BASENAME stem, e.g. k24_ab200, without .json")
    parser.add_argument("--counts-only", action="store_true")
    args = parser.parse_args()
    if not args.evaluate.is_dir():
        parser.error(f"Results directory does not exist: {args.evaluate}")
    writer = csv.writer(sys.stdout)
    columns = ["length", "stage", "task", "cache_samples", "hybrid_samples"]
    if not args.counts_only:
        columns += ["paired", "rescued", "regressed", "net", "mean_score_delta", "status"]
    writer.writerow(columns)
    incomplete = False
    for length, tokens in LENGTHS.items():
        cache, hybrid = [latest_reports(args.evaluate / (ARM_PREFIX + arm) / f"long{length}", args.run)
                         for arm in ARMS]
        for stage in STAGES:
            reports = [cache.get(stage), hybrid.get(stage)]
            if args.counts_only or None in reports:
                left, right = [Counter(task for task, _ in sample_rows(report[0], counts_only=True))
                               if report else None for report in reports]
                for task in sorted(set(left or ()) | set(right or ())) or [""]:
                    counts = [side.get(task, 0) if side is not None else "" for side in (left, right)]
                    suffix = [] if args.counts_only else [0, "", "", "", "", "missing_stage"]
                    writer.writerow([length, stage, task, *counts, *suffix])
                incomplete |= None in reports
                continue
            verify_settings(cache[stage][1], hybrid[stage][1])
            left, right = [paired_rows(report[0], tokens) for report in reports]
            for task in sorted(left.keys() | right.keys()):
                a, b = left.get(task, {}), right.get(task, {})
                result = compare(a, b, task)
                incomplete |= result[-1] in {"different_doc_ids", "prompt_or_target_mismatch", "no_samples"}
                writer.writerow([length, stage, task, len(a), len(b), *result])
    if incomplete:
        print("Some tasks or stages are incomplete or could not be paired.", file=sys.stderr)
    return int(incomplete and not args.counts_only)


if __name__ == "__main__":
    raise SystemExit(main())
