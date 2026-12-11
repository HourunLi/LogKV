"""Where does a needle-trace regression start: first admission, or a later eviction? (offline, no GPU)

Reads the JSONL that unused/niah_needle_trace.py writes. Each record has per-layer `flushes`, an
ordered list of the flushes in which the needle span competed, each with `needle_old` (already in
the exact pool) and `needle_kept` (all needle tokens in the pool after this flush's selection). The
exact pool swaps whole spans. The value may cover only a subset of those spans, so this script
measures whole-needle retention. For every layer of every regression sample this
classifies the needle's fate as:

    never_admitted       it competed but `needle_kept` was never true  -> admission-time problem
    admitted_then_evicted true at some flush, then not retained at the end -> pool-update problem
    retained             finally exact (regression came from elsewhere)
    never_competed       no flush (stayed in the recent window / never archived)

Give the predict_key (B) run; optionally the baseline (A) run to pick regressions automatically
(samples correct in A, wrong in B), or name them with --regressions. At an eviction it also reports
the needle's rank under a chosen score and the candidate count, to show the pool pressure.

    python unused/needle_admission_timeline.py predict_key.jsonl --baseline cache.jsonl --score predict_key

Use --layer-gains to screen layers where only predict_key kept the complete answer after prefill:

    python unused/needle_admission_timeline.py predict_key.jsonl --baseline cache.jsonl --layer-gains

An --admission-ab archive can replace predict_key.jsonl in this mode. Without the cache trace,
the archive identifies the gained layers but cannot supply their flush rankings.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter


def load(path, *, strict=False):
    with open(path, encoding="utf-8") as src:
        rows = [json.loads(line) for line in src if line.strip()]
    by_index = {row["index"]: row for row in rows}
    if strict and (not rows or len(by_index) != len(rows)):
        raise ValueError(f"{path}: expected nonempty JSONL with unique sample indices")
    return by_index


def is_correct(record) -> bool:
    return float(record.get("correct", 0)) > 0.5


def final_retained(layer) -> bool:
    """All needle tokens exact after prefill (exact pool or recent window)."""
    return layer.get("exact", 0) + layer.get("recent", 0) >= layer.get("tokens", 1)


def classify(layer):
    """(status, evict_flush) for one layer; evict_flush is the first True->not-retained flush."""
    flushes = layer.get("flushes", [])
    if not flushes:
        return "never_competed", None
    kept = [bool(f["needle_kept"]) for f in flushes]
    if not any(kept):
        return "never_admitted", None
    if final_retained(layer):
        return "retained", None
    # Admitted at least once but lost by the end: the eviction is the first drop after a keep.
    first_kept = kept.index(True)
    drop = next((i for i in range(first_kept + 1, len(kept)) if not kept[i]), None)
    return "admitted_then_evicted", (drop if drop is not None else len(flushes) - 1)


def answer_retention(record):
    layers = {row["layer"]: row for row in record["layers"]}
    if not layers or len(layers) != len(record["layers"]):
        raise ValueError("expected a complete trace with unique layer indices")
    value_tokens = {row["value_tokens"] for row in layers.values()}
    if len(value_tokens) != 1 or min(value_tokens) <= 0:
        raise ValueError("expected the same positive answer token count in every layer")
    return value_tokens.pop(), {i: row["value_exact"] for i, row in layers.items()}


def first_needle_miss(layer):
    # The saved ranks concern spans overlapping the needle, whose non-answer tokens can also be lost.
    return next((flush for flush in layer["flushes"] if not flush["needle_kept"]), {})


def screen_layer_gains(run, baseline):
    archived = "predict_key" in next(iter(run.values()))
    if baseline is None and not archived:
        raise ValueError("--layer-gains needs --baseline CACHE.jsonl when run is a predict_key timeline")
    if baseline is not None and baseline.keys() != run.keys():
        raise ValueError("cache and predict_key inputs must cover the same sample indices")

    rows = []
    for index, pred in sorted(run.items()):
        cache = baseline[index] if baseline is not None else None
        try:
            for record in (cache, pred):
                if record is not None and (record.get("oracle", "none") != "none"
                                           or record.get("alpha_exact_tokens", 1024) != 1024):
                    raise ValueError("expected answers traced at P1024 without oracle selection")
            if cache is not None:
                for field in ("task", "length", "tokens", "prompt_hash", "checkpoint"):
                    if field in cache and field in pred and cache[field] != pred[field]:
                        raise ValueError(f"cache and predict_key disagree on {field}")
            if archived:
                if pred.get("second_arm", "predict_key") != "predict_key" or pred["alpha_exact_tokens"] != 1024:
                    raise ValueError("expected a P1024 cache versus pure predict_key A/B archive")
                gained = sorted(set(pred["predict_key"]["value_full_layers"]) - set(pred["cache"]["value_full_layers"]))
                if cache is not None:
                    exact = pred["cache"]["value_exact_per_layer"]
                    if answer_retention(cache) != (pred["cache"]["value_tokens"], dict(enumerate(exact))):
                        raise ValueError("cache timeline differs from the archived cache answer retention")
                    if (cache["value"] not in pred["target"] or cache["depth"] != pred["cache"]["depth"]
                            or is_correct(cache) != is_correct(pred["cache"])):
                        raise ValueError("cache timeline differs from the archived answer, depth or correctness")
            else:
                if (cache["value"], cache["depth"]) != (pred["value"], pred["depth"]):
                    raise ValueError("cache and predict_key disagree on answer or depth")
                cache_tokens, cache_exact = answer_retention(cache)
                pred_tokens, pred_exact = answer_retention(pred)
                if cache_tokens != pred_tokens or cache_exact.keys() != pred_exact.keys():
                    raise ValueError("cache and predict_key disagree on answer token count or layer indices")
                gained = sorted(i for i in pred_exact if pred_exact[i] == pred_tokens and cache_exact[i] < cache_tokens)

            cache_layers = {row["layer"]: row for row in cache["layers"]} if cache is not None else {}
            for i in gained:
                flush = first_needle_miss(cache_layers[i]) if cache is not None else {}
                ranks, needed = flush.get("ranks", {}), flush.get("tokens_needed", {})
                rows.append((index, i, flush.get("flush_end"), flush.get("candidates"), ranks.get("cache"),
                             ranks.get("predict_key"), needed.get("cache"), needed.get("predict_key")))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"sample {index}: {exc}. Use whole-needle traces for --baseline.") from exc

    if baseline is None:
        print("Cache flush rankings unavailable. Supply the corresponding --baseline cache timeline.")
    elif any("prompt_hash" not in pred or "prompt_hash" not in baseline[i] for i, pred in run.items()):
        print("Legacy timeline without prompt_hash: paired by sample index and checked shared sample fields.")
    print("Ranks/tokens_needed at the first cache flush with needle_kept=false (proxy for answer loss).")
    print("sample\tlayer\tflush_end\tcandidates\tcache_rank\tpredict_key_rank\tcache_tokens_needed"
          "\tpredict_key_tokens_needed\tfits_P1024")
    counts = Counter()
    for row in rows:
        needed = row[-1]
        fit = "unknown" if needed is None else "yes" if needed <= 1024 else "no"
        counts[fit] += 1
        print("\t".join("NA" if cell is None else str(cell) for cell in (*row, fit)))
    print(f"\nSamples={len(run)}; gained full-answer sample-layers={len(rows)}")
    print(f"P1024 ranking estimate: fits={counts['yes']}  exceeds={counts['no']}  unknown={counts['unknown']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the predict_key (B) niah_needle_trace JSONL or an A/B archive with --layer-gains")
    p.add_argument("--baseline", help="the cache (A) whole-needle timeline")
    p.add_argument("--regressions", help="comma-separated sample indices, if no baseline is given")
    p.add_argument("--score", default="predict_key", help="score whose needle rank to show at an eviction")
    p.add_argument("--per-layer", action="store_true", help="also print every regression sample-layer")
    p.add_argument("--layer-gains", action="store_true", help="screen predict_key-only full-answer layers at P1024")
    args = p.parse_args()

    if args.layer_gains:
        if args.regressions:
            p.error("--layer-gains compares all samples and cannot be combined with --regressions")
        try:
            screen_layer_gains(load(args.run, strict=True),
                               load(args.baseline, strict=True) if args.baseline else None)
        except (OSError, ValueError, KeyError) as exc:
            p.error(str(exc))
        return

    b = load(args.run)
    if b and "layers" not in next(iter(b.values())):
        p.error("this analyzer expects whole-needle traces from --admission-score. For an A/B file, "
                "use niah_needle_trace.py --replay-ab to trace lost answer tokens by prompt hash.")
    if args.regressions:
        regressions = [int(x) for x in args.regressions.split(",")]
    elif args.baseline:
        a = load(args.baseline)
        regressions = sorted(i for i in b if i in a and is_correct(a[i]) and not is_correct(b[i]))
    else:
        p.error("give --baseline or --regressions")
    if not regressions:
        print("no regressions found")
        return

    print(f"regressions: {regressions}")
    totals = Counter()
    evict_flush_frac, evict_rank, evict_cands = [], [], []
    for idx in regressions:
        rec = b[idx]
        per = Counter()
        for layer in rec["layers"]:
            status, drop = classify(layer)
            per[status] += 1
            totals[status] += 1
            if status == "admitted_then_evicted":
                flushes = layer["flushes"]
                evict_flush_frac.append((drop + 1) / len(flushes))  # 0..1 through the span's flushes
                f = flushes[drop]
                if args.score in f.get("ranks", {}):
                    evict_rank.append(f["ranks"][args.score])
                evict_cands.append(f.get("candidates"))
                if args.per_layer:
                    print(f"  sample {idx} layer {layer['layer']:>2}: evicted at flush {drop}/"
                          f"{len(flushes) - 1} rank[{args.score}]={f.get('ranks', {}).get(args.score)} "
                          f"candidates={f.get('candidates')}")
            elif args.per_layer and status in ("never_admitted", "never_competed"):
                print(f"  sample {idx} layer {layer['layer']:>2}: {status}")
        print(f"  sample {idx}: " + " ".join(f"{k}={v}" for k, v in per.items())
              + f"  value_exact_layers={sum(l.get('value_exact', 0) == l.get('value_tokens', 1) for l in rec['layers'])}"
              + f"/{len(rec['layers'])}")

    print("\nacross all regression sample-layers:")
    for k in ("never_admitted", "admitted_then_evicted", "retained", "never_competed"):
        print(f"  {k:22s} {totals[k]}")
    adm, ev = totals["never_admitted"], totals["admitted_then_evicted"]
    if adm or ev:
        print(f"\nreversal starts at admission in {adm}, at a later eviction in {ev} "
              f"({adm / (adm + ev):.0%} admission / {ev / (adm + ev):.0%} eviction)")
    if evict_flush_frac:
        print(f"evictions land at median {st.median(evict_flush_frac):.0%} through the needle's flushes "
              f"({sum(x <= 0.5 for x in evict_flush_frac)} early, {sum(x > 0.5 for x in evict_flush_frac)} late)")
    if evict_rank:
        print(f"needle rank[{args.score}] at eviction: median {int(st.median(evict_rank))} "
              f"of median {int(st.median([c for c in evict_cands if c is not None]))} candidates")


if __name__ == "__main__":
    main()
