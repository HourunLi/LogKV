"""Phase 2.7. Read-only membership and reconstruction audit of Phase 2 Pair 1 logs."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import NamedTuple

from logkv_phase2 import ARMS, FLUSH, ORDERS, arm_configs, bg, load_metrics, p1, require


class Use(NamedTuple):
    first: int
    later: int
    fed: int
    direct: int
    last: int


def uses(window, ids):
    """Include the pinned seed at birth, but exclude it from every reuse statistic."""
    for c in ids:
        tail = [x["counts"][c] for x in window[1:]]
        yield Use(window[0]["counts"][c], sum(tail), sum(n > 0 for n in tail),
                  sum(x["direct"][c] for x in window[1:]), tail[-1])


def describe(rows):
    if not rows:
        return "n=0"
    first, later, fed, direct, last = zip(*rows)
    n = len(rows)
    q = "/".join(f"{p1.quartile(first, t):g}" for t in (.25, .5, .75))
    return (f"{n:5d} {q:>16} {100*first.count(1)/n:5.1f} {100*sum(x<=4 for x in first)/n:5.1f} "
            f"{median(later):7g} {median(fed):4g} {100*later.count(0)/n:5.1f} "
            f"{100*direct.count(0)/n:5.1f} {median(last):6g}")


def load(root):
    meta = p1.read(root / "boundaries.json")
    require(meta.get("phase") == 2, "expected Phase 2 B/E directory")
    configs = meta["configs"]
    require(configs == arm_configs(configs["B"], configs["B"]["log_kv_semantic_s_h_path"]),
            "unexpected Phase 2 configuration")
    seqs = meta["sequences"]
    require(len(seqs) == 8 and all(s["arm"] == ARMS[i//4] and s["sha256"] == seqs[i%4]["sha256"]
                                  for i, s in enumerate(seqs)), "unmatched B/E prompts")
    events, ladder = bg.load(root, phase2=True)
    load_metrics(events)  # Phase 2 checks for ID reuse, live sets, counts, direct and orphan mass.
    lanes = {}
    for layer, batches in events.items():
        for s in range(8):
            for g in range(8):
                k = s, layer, g
                trace = [e["loads"][g] for e in batches[15*s:15*(s+1)]]
                for x in trace:
                    require(len(set(x["opened"])) == len(x["opened"])
                            and all(x["counts"][c] > 0 and x["direct"][c] == 0 for c in x["opened"]),
                            f"invalid seed ownership {k}")
                if s % 2:
                    ref = lanes[s-1, layer, g]
                    require(all(a[t] == b[t] for a, b in zip(trace[:8], ref[:8])
                                for t in ("opened", "counts", "direct")), f"prefix load mismatch {k}")
                lanes[k] = trace
    return lanes, {(r["seq"], r["layer"], r["g"], r["flush"]): r for r in ladder}


def boundary(trace):
    """Fixed cohorts. Do not add clusters opened at d=1..6 to either population."""
    new = trace[8]["opened"]
    old = [c for x in trace[:8] for c in x["opened"]]
    return new, old


def cold_rows(lanes, arm):
    # The two continuations have the same first eight flushes. Count each prefix once.
    out = defaultdict(list)
    for (s, _, _), trace in lanes.items():
        if s // 4 != arm or s % 2:
            continue
        ids = trace[0]["opened"]
        require(ids == list(range(len(ids))), "unexpected cold FPS slot order")
        for c, row in zip(ids, uses(trace[:8], ids)):
            out["all"].append(row)
            out["1-20" if c < 20 else "21-24"].append(row)
            if row.first <= 4:
                out["tiny"].append(row)
    return out


def switch_rows(lanes, s):
    new, old, wins = [], [], []
    for (seq, _, _), trace in lanes.items():
        if seq != s:
            continue
        born, prior = boundary(trace)
        if not born:
            continue
        a, b = [list(uses(trace[8:], ids)) for ids in (born, prior)]
        new.extend(a)
        old.extend(b)
        # Equal weight per lane. Compare per-cluster inflow, including idle old clusters.
        wins.append([sum(x[i] for x in a)*len(b) > sum(x[i] for x in b)*len(a) for i in (0, 1, 4)])
    return new, old, wins


def err_per_member(row, ids, counts, q):
    n = sum(counts[c] for c in ids)
    if not n:
        return None
    return sum(row["suffix_"+q+"_by_cluster"][c] for c in ids) / n


def rank_corr(x, y):
    """Spearman within one layer (at most eight groups). Average ties, omit constant series."""
    def ranks(values):
        return [sum((v < t) - (v > t) for v in values) for t in values]  # twice the centered rank

    a, b = ranks(x), ranks(y)
    norm = math.sqrt(sum(t*t for t in a) * sum(t*t for t in b))
    if len(a) < 3 or not norm:
        return None
    return sum(u*v for u, v in zip(a, b)) / norm


def reconstruction(lanes, ladder, s, f, layers):
    """Compare d0 cohorts at the same snapshot. E-B is a whole-lane contrast only."""
    ratios, deltas = [[], []], [[], []]
    by_layer = {}
    for layer in layers:
        sizes = []
        start = len(deltas[0])
        for g in range(8):
            trace = lanes[s, layer, g]
            born, prior = boundary(trace)
            if not born:
                continue
            e, b = [ladder[i, layer, g, f] for i in (s, s-4)]
            counts = [sum(v) for v in zip(*(x["counts"] for x in trace[8:f+1]))]
            require(sum(counts) == e["suffix_mass"] == b["suffix_mass"], "suffix mass mismatch")
            sizes.append(sum(counts[c] for c in born) / len(born))
            for i, q in enumerate("kv"):
                key = "suffix_" + q
                values = e[key+"_by_cluster"]
                require(len(values) == len(counts)
                        and all(math.isfinite(v) and v >= 0 and (n > 0 or v == 0) for n, v in zip(counts, values))
                        and math.isclose(sum(values), e[key], abs_tol=1e-8), "invalid cluster SSE")
                new = err_per_member(e, born, counts, q)
                old = err_per_member(e, prior, counts, q)
                if old:
                    ratios[i].append(new / old)
                require(all(r[key+"_energy"] > 0 for r in (b, e)), "invalid energy")
                deltas[i].append(1e6*(e[key]/e[key+"_energy"] - b[key]/b[key+"_energy"]))
        by_layer[layer] = len(sizes), [rank_corr(sizes, d[start:]) for d in deltas]
    return ratios, deltas, by_layer


def report(root):
    lanes, ladder = load(root)
    print("Phase 2.7 | B/E Pair 1 | 36 layers x 8 groups | counts include seeds")
    print("Cold: two unique prefixes, f0 then f1..7. E boundary: d0 then d1..6, old in opening lanes only.")
    print("cohort         n    first p25/50/75   =1%  <=4%   later  fed idle% noDir%   last")
    for arm, label in enumerate(ARMS):
        cold = cold_rows(lanes, arm)
        for group in ("all", "1-20", "21-24", "tiny"):
            print(f"{label+' '+group:<11} {describe(cold[group])}")
    for i, doc in enumerate(ORDERS):
        new, old, wins = switch_rows(lanes, i+4)
        print(f"E {doc} new    {describe(new)}")
        if new:
            print(f"E {doc} tiny   {describe([x for x in new if x.first <= 4])}")
            print(f"E {doc} old    {describe(old)}")
            share = [100*sum(x[j] for x in new)/(36*8*FLUSH*m) for j, m in ((0, 1), (1, 6), (4, 1))]
            print(f"  new mass % d0/later/d6 {'/'.join(f'{v:.2f}' for v in share)} | "
                  f"new > old mean/cluster: {'/'.join(str(sum(w)) for w in zip(*wins))} of {len(wins)} lanes")
    print("Opening lanes only | median new/old suffix SSE per member (valid n) | median lane E-B suffix NMSE x1e6 (better/n)")
    for s in (5, 7):
        correlations = []
        for layers in (p1.LAYERS[1:], [0]):
            for f in (8, 14):
                ratios, deltas, stats = reconstruction(lanes, ladder, s, f, layers)
                if f == 14:
                    for layer, (n, pair) in stats.items():
                        rho = "/".join("NA" if v is None else f"{v:+.2f}" for v in pair)
                        correlations.append(f"L{layer}[{n}]={rho}")
                r = " ".join(f"{median(x):.3g}({len(x)})" if x else "NA" for x in ratios)
                d = " ".join(f"{median(x):+.1f}({sum(v < 0 for v in x)}/{len(x)})" if x else "NA" for x in deltas)
                print(f"{ORDERS[s-4]} {'L0' if layers == [0] else 'L8-32'} d{f-8} K/V {r} | {d}")
        print(f"{ORDERS[s-4]} d6 mean new size vs E-B suffix NMSE, rho K/V " + " ".join(correlations))
    print("Descriptive only. Different members and histories; E-B does not isolate seed effects.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Phase 2 directory, e.g. out/gate_be32k_pair1_8gpu")
    report(parser.parse_args().root)
