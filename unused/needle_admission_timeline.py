"""Where does a needle-trace regression start: first admission, or a later eviction? (offline, no GPU)

Reads the JSONL that unused/niah_needle_trace.py writes. Each record has per-layer `flushes`, an
ordered list of the flushes in which the needle span competed, each with `needle_old` (already in
the exact pool) and `needle_kept` (all needle tokens in the pool after this flush's selection). The
exact pool swaps whole spans, so `needle_kept` is the admission/eviction signal for the value too
(the value tokens are a subset of the needle span). For every layer of every regression sample this
classifies the needle's fate as:

    never_admitted       it competed but `needle_kept` was never true  -> admission-time problem
    admitted_then_evicted true at some flush, then not retained at the end -> pool-update problem
    retained             finally exact (regression came from elsewhere)
    never_competed       no flush (stayed in the recent window / never archived)

Give the predict_key (B) run; optionally the baseline (A) run to pick regressions automatically
(samples correct in A, wrong in B), or name them with --regressions. At an eviction it also reports
the needle's rank under a chosen score and the candidate count, to show the pool pressure.

    python unused/needle_admission_timeline.py predict_key.jsonl --baseline cache.jsonl --score predict_key
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter


def load(path):
    with open(path) as f:
        return {r["index"]: r for r in (json.loads(line) for line in f if line.strip())}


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="the predict_key (B) niah_needle_trace JSONL")
    p.add_argument("--baseline", help="the cache (A) JSONL; regressions = correct in A, wrong in B")
    p.add_argument("--regressions", help="comma-separated sample indices, if no baseline is given")
    p.add_argument("--score", default="predict_key", help="score whose needle rank to show at an eviction")
    p.add_argument("--per-layer", action="store_true", help="also print every regression sample-layer")
    args = p.parse_args()

    b = load(args.run)
    if b and "layers" not in next(iter(b.values())):
        p.error("this run has no per-flush timeline (looks like an --admission-ab file). Re-run the trace "
                "with --admission-score predict_key, and once with cache for --baseline.")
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
