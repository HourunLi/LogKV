"""Audit reservation costs and adaptation on matched Phase 3 logs. Standard library only."""
import argparse
import math
from bisect import bisect_left
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import logkv_phase3 as phase3
from logkv_phase2 import FLUSH, ORDERS, gate, p1, require
from phase27 import rank_corr

GROUPS = range(8)
PAIRS = tuple(combinations(GROUPS, 2))
SCOPES = {
    "ALL5": p1.LAYERS, "EXCL0": p1.LAYERS[1:], "EXCL32": p1.LAYERS[:-1], "MID3": p1.LAYERS[1:-1],
}
EPS = 1e-12  # NMSE roundoff only, not an effect-size threshold.


def select(cold):
    """The only policy input is the first B flush, including the pinned seed."""
    require(len(cold) == 8 and all(isinstance(n, int) and 0 < n <= FLUSH for n in cold), "bad B cold counts")
    order = sorted(GROUPS, key=lambda g: (cold[g], g))
    return tuple(sorted(order[:2])), cold[order[1]] == cold[order[2]]


def cold_counts(events, s, layer):
    def first(seq):
        loads = events[layer][15 * seq]["loads"]
        require(len(loads) == 8 and all(len(x["counts"]) == 24 for x in loads), "bad B cold shape")
        return [x["counts"][23] for x in loads]

    cold = first(s)
    # Sequences are AA/AB and BB/BA. Their first batches must match within each pair.
    require(cold == first(s ^ 1), f"matched B cold counts differ seq={s} L{layer}")
    return cold


def combine(b, g, selected, baseline):
    """Use one fixed input energy per layer. Return each group's contribution to the layer delta."""
    result, contributions = {}, {}
    for name in phase3.METRICS:
        if "B_" + name not in baseline:
            continue
        parts = ("prefix_" + name[-1], "suffix_" + name[-1]) if name.startswith("total") else (name,)
        energy = baseline["B_" + name + "_energy"]
        require(math.isfinite(energy) and energy > 0, f"invalid {name} energy")
        delta = [sum(y[k] - x[k] for k in parts) / energy for x, y in zip(b, g)]
        contributions[name] = delta
        full = sum(delta)
        require(math.isclose(full, baseline["delta_" + name], abs_tol=1e-9, rel_tol=1e-9),
                f"Phase 3 G-B mismatch {name}")
        selected_delta = sum(delta[i] for i in selected)
        # Each group occurs in 7/28 equally likely two-group choices.
        result.update({"B_" + name: baseline["B_" + name], "G_" + name: baseline["G_" + name],
                       "S_" + name: baseline["B_" + name] + selected_delta,
                       "G-B_" + name: full, "S-B_" + name: selected_delta,
                       "R-B_" + name: full / 4, "S-R_" + name: selected_delta - full / 4})
    return result, contributions


def frontier(menus):
    """Keep only non-dominated (delta K, delta V, bitmask) sums. K rises as V falls."""
    states = [(0., 0., 0)]
    for menu in menus:
        sums = sorted((k + x, v + y, mask | bit) for k, v, mask in states for x, y, bit in menu)
        states = []
        for point in sums:
            if not states or point[1] < states[-1][1]:
                states.append(point)
    return states


def joint_choice(effects, fixed_two=False):
    """Minimize the worse of two signed NMSE deltas with a single mask across all supplied layers."""
    if fixed_two:
        require(len(effects) % 8 == 0, "expected eight groups per layer")
        menus = []
        for offset in range(0, len(effects), 8):
            menus.append([(effects[offset+i][0] + effects[offset+j][0],
                           effects[offset+i][1] + effects[offset+j][1], (1 << i | 1 << j) << offset)
                          for i, j in PAIRS])
    else:
        menus = [[(0., 0., 0), (k, v, 1 << i)] for i, (k, v) in enumerate(effects)]
    # Split up to 40 binary choices. On the right frontier the minimum of max(K,V)
    # is at one of the two points bracketing K=V after adding the left point.
    mid = len(menus) // 2
    right = frontier(menus[mid:])
    slopes = [k - v for k, v, _ in right]
    best = (math.inf, math.inf, 0)
    for k, v, mask in frontier(menus[:mid]):
        j = bisect_left(slopes, v - k)
        for x, y, bits in right[max(0, j-1):j+1]:
            best = min(best, (max(k+x, v+y), k+x+v+y, mask | bits))
    if not fixed_two and best[0] >= -EPS:
        return ()
    return tuple(i for i in range(len(effects)) if best[2] & (1 << i))


def decompose(pre, control, switch):
    """Cost at f7 and the d-specific continuation contrast are different observables."""
    return dict(P=pre, C=control, W=switch, A=control-switch, N=-switch,
                A_over_C=(control-switch)/control if control > EPS else None)


def storage(base, b, g):
    """Snapshot distortion and cumulative operations, without counting any snapshot twice."""
    data = {"members": (base["flush"] + 1) * FLUSH * 8}
    for name in ("l0", "l1", "shared", "beta", "tier", "beta_prefix", "tier_prefix"):
        data["delta_" + name] = base["G_" + name] - base["B_" + name]
    data["B_shared"] = base["B_shared"]
    for q in "kv":
        for row in b + g:
            ideal, surplus = row[q+"_ideal"], row[q+"_surplus"]
            require(ideal >= 0 and surplus >= 0 and math.isclose(
                ideal + surplus, row[q+"_realized"], rel_tol=1e-9, abs_tol=1e-8), "invalid ladder decomposition")
        energy = base["B_total_" + q + "_energy"]
        data["sse_" + q] = base["G_total_" + q + "_sse"] - base["B_total_" + q + "_sse"]
        for component in ("ideal", "surplus"):
            key = q + "_" + component
            data[component + "_" + q] = sum(y[key] - x[key] for x, y in zip(b, g)) / energy
    return data


def lane_effect(b, g, q):
    parts = ("prefix_" + q, "suffix_" + q)
    energy = sum(b[name+"_energy"] for name in parts)
    require(math.isfinite(energy) and energy > 0, "invalid group energy")
    return sum(g[name] - b[name] for name in parts) / energy


def matched_lanes(prod, delayed, s, layer, cold, selected, contributions):
    """One row per unique prefix, layer and group. Use AA for AB and BB for BA."""
    rows = []
    for i in GROUPS:
        def arms(seq, f):
            key = seq, layer, i, f
            return prod[key], delayed[key]

        pre, control, switch = arms(s-1, 7), arms(s-1, 14), arms(s, 14)
        suffix = sum(delayed[s, layer, i, f]["counts"][23] for f in range(8, 15))
        row = dict(pair=1+s//4, order=ORDERS[s % 4], layer=layer, g=i, selected=int(i in selected),
                   cold24=cold[i], G_suffix24=suffix, G_d6_24=switch[1]["counts"][23])
        for label, seq, data in (("pre", s-1, pre), ("control", s-1, control), ("switch", s, switch)):
            b, g = data
            period = range(8) if label == "pre" else range(8, 15)
            for op in ("beta", "tier"):
                row[label+"_"+op] = sum(sum(y["merges"][op]) - sum(x["merges"][op])
                                        for x, y in (arms(seq, f) for f in period))
            row[label+"_shared"] = g["shared"] - b["shared"]
            row[label+"_shared_pct"] = 100 * (g["shared"] / b["shared"] - 1) if b["shared"] else None
        for q in "kv":
            effects = decompose(*(lane_effect(*data, q) for data in (pre, control, switch)))
            row.update({key+"_"+q: value for key, value in effects.items()})
            # Local NMSE is used for ranks. Contributions use the full layer denominator.
            for key, seq, f in (("P", s-1, 7), ("C", s-1, 14), ("W", s, 14)):
                row["contrib_"+key+"_"+q] = contributions[seq, layer, f]["total_"+q][i]
        row["joint"] = int(max(row["W_k"], row["W_v"]) < -EPS)
        rows.append(row)
    return rows


def lane_stats(rows, tie):
    selected = [r["g"] for r in rows if r["selected"]]
    stats = dict(chosen=",".join(map(str, selected)), cutoff_tie=int(tie),
                 joint=sum(r["joint"] for r in rows), selected_joint=sum(rows[i]["joint"] for i in selected))
    for x, targets in (("cold24", "PCAN"), ("G_suffix24", "AN"),
                       ("pre_shared", "P"), ("pre_shared_pct", "P"), ("pre_beta", "P"), ("pre_tier", "P"),
                       ("switch_shared", "W"), ("switch_beta", "W"), ("switch_tier", "W")):
        valid = [r for r in rows if r[x] is not None]
        stats["n_" + x] = len(valid)
        for y in targets:
            for q in "kv":
                name = y + "_" + q
                stats["rho_" + x + "_" + name] = rank_corr([r[x] for r in valid], [r[name] for r in valid])
    stats["joint_pairs"] = sum(all(sum(rows[i]["contrib_W_"+q] for i in ids) < -EPS for q in "kv")
                               for ids in PAIRS)
    return stats


def oracle(rows, fixed_two):
    """Optimize d6 switch only, then charge the identical mask on the matched continuation and prefix."""
    n = len(rows) // 8
    choices = joint_choice([(r["contrib_W_k"]/n, r["contrib_W_v"]/n) for r in rows], fixed_two)
    result = dict(quota="two" if fixed_two else "free", count=len(choices),
                  mask=" ".join(f"{rows[i]['layer']}.{rows[i]['g']}" for i in choices))
    for q in "kv":
        effects = decompose(*(sum(rows[i]["contrib_"+key+"_"+q] for i in choices) / n for key in "PCW"))
        result.update({key+"_"+q: value for key, value in effects.items()})
    result["joint"] = int(max(result["W_k"], result["W_v"]) < -EPS)
    return result


def aggregate(rows):
    totals = {}
    for key in rows[0]:
        # Phase 3 gives layers equal weight. Raw SSE and storage counts remain additive.
        op = sum if key.startswith(("delta_", "sse_")) or key in ("members", "B_shared") else mean
        totals[key] = op(r[key] for r in rows)
    return totals


def analyze(root):
    events, prod, delayed = phase3.validate(root)
    tables = {key: [] for key in ("paired", "costs", "lanes", "layers", "oracle")}
    scopes = {**{layer: [layer] for layer in p1.LAYERS}, **SCOPES}
    at, contributions = {}, {}
    for s in range(8):
        doc = dict(pair=1+s//4, order=ORDERS[s % 4])
        grouped = {}
        for layer in p1.LAYERS:
            cold = cold_counts(events, s, layer)
            selected, tie = select(cold)
            for base in phase3.trajectory(events, prod, delayed, s, layer):
                f = base["flush"]
                b = [prod[s, layer, i, f] for i in GROUPS]
                g = [delayed[s, layer, i, f] for i in GROUPS]
                metrics, delta = combine(b, g, selected, base)
                metrics.update(storage(base, b, g))
                at[s, layer, f] = metrics
                if f in (7, 14):
                    contributions[s, layer, f] = delta
            if s % 2:
                rows = matched_lanes(prod, delayed, s, layer, cold, selected, contributions)
                grouped[layer] = rows
                tables["lanes"].extend(rows)
                tables["layers"].append(dict(doc, layer=layer, **lane_stats(rows, tie)))
        for scope, ids in scopes.items():
            for f in range(15):
                if scope in SCOPES:
                    at[s, scope, f] = aggregate([at[s, layer, f] for layer in ids])
                r = at[s, scope, f]
                snapshot = dict(doc, layer=scope, flush=f, d=f-8, **r)
                for q in "kv":
                    snapshot["per_member_"+q] = r["sse_"+q] / r["members"]
                snapshot["shared_pct"] = 100 * r["delta_shared"] / r["B_shared"] if r["B_shared"] else None
                tables["paired"].append(snapshot)
                if s % 2 and f >= 8:
                    for arm in ("G", "S", "R"):
                        line = dict(doc, layer=scope, d=f-8, arm=arm)
                        for q in "kv":
                            metric = arm + "-B_total_" + q
                            effects = decompose(at[s, scope, 7][metric], at[s-1, scope, f][metric], r[metric])
                            line.update({key+"_"+q: value for key, value in effects.items()})
                        tables["costs"].append(line)
            if s % 2:
                rows = [r for layer in ids for r in grouped[layer]]
                for fixed in (False, True):
                    tables["oracle"].append(dict(doc, layer=scope, **oracle(rows, fixed)))
    return tables


def summary(tables):
    """Compact pasteable results. All four prefix histories have equal weight."""
    def kv(k, v):
        return f"{k*1e6:+.1f}/{v*1e6:+.1f}"

    def average(rows, name):
        return mean(r[name] for r in rows)

    def pair(rows, name):
        return kv(average(rows, name+"k"), average(rows, name+"v"))

    def rho(rows, name):
        values = [r[name] for r in rows if r[name] is not None]
        return f"{median(values):+.2f}" if values else "NA"

    lines = ["Phase 3.1 | matched B/G on B inputs | K/V NMSE x1e6, deltas vs B (negative better)",
             "Before release, ALL5 mean of 4 prefixes | f  G-B   raw SSE diff   diff/member   ideal  surplus  shared Beta tier"]
    prefix = [r for r in tables["paired"] if r["layer"] == "ALL5" and r["order"] in ("AA", "BB") and r["d"] < 0]
    for f in range(8):
        rows = [r for r in prefix if r["flush"] == f]
        raw = ["%+.4g/%+.4g" % (average(rows, key+"k"), average(rows, key+"v")) for key in ("sse_", "per_member_")]
        pressure = " ".join(f"{average(rows, 'delta_'+key):+.1f}" for key in ("shared", "beta", "tier"))
        lines.append(f"{f} {pair(rows, 'G-B_total_')}  {'  '.join(raw)}  {pair(rows, 'ideal_')}  "
                     f"{pair(rows, 'surplus_')}  {pressure}")
    lines.append("G-B by prefix (f0..7)")
    for p in (1, 2):
        for order in ("AA", "BB"):
            history = [kv(r["G-B_total_k"], r["G-B_total_v"]) for r in prefix if r["pair"] == p and r["order"] == order]
            lines.append(f"{p}{order[0]} " + " ".join(history))

    lines.append("pair scope d | G: C(control) A(C-W) W(switch) | S: W C | R: W | S-R switch")
    for p in (1, 2):
        for scope in SCOPES:
            for d in ((0, 6) if scope == "ALL5" else (6,)):
                rows = [r for r in tables["costs"] if (r["pair"], r["layer"], r["d"]) == (p, scope, d)]
                g, s, random = ([r for r in rows if r["arm"] == arm] for arm in ("G", "S", "R"))
                gain = [average(s, "W_"+q) - average(random, "W_"+q) for q in "kv"]
                lines.append(f"{p} {scope} {d} | {pair(g, 'C_')} {pair(g, 'A_')} {pair(g, 'W_')} | "
                             f"{pair(s, 'W_')} {pair(s, 'C_')} | {pair(random, 'W_')} | {kv(*gain)}")
    lines.append("ALL5 by direction | S: P(f7) W(d6) C(d6) | hindsight quota: count W C (same K/V mask)")
    for r in tables["costs"]:
        if r["layer"] != "ALL5" or r["arm"] != "S" or r["d"] != 6:
            continue
        key = r["pair"], r["order"], r["layer"]
        masks = [a for a in tables["oracle"] if (a["pair"], a["order"], a["layer"]) == key]
        details = [f"{a['quota']} {a['count']} {pair([a], 'W_')} {pair([a], 'C_')}" for a in masks]
        lines.append(f"{r['pair']} {r['order']} | {pair([r], 'P_')} {pair([r], 'W_')} {pair([r], 'C_')} | "
                     + " | ".join(details))

    lines.append("ALL5 d6 switch G-B | ideal surplus | shared entries, cumulative Beta/tier, post-release prefix Beta/tier")
    for r in tables["paired"]:
        if r["layer"] == "ALL5" and r["d"] == 6 and r["order"] in ("AB", "BA"):
            counts = " ".join(f"{r['delta_' + op]:+d}" for op in ("shared", "beta", "tier", "beta_prefix", "tier_prefix"))
            lines.append(f"{r['pair']} {r['order']} {kv(r['ideal_k'], r['ideal_v'])} "
                         f"{kv(r['surplus_k'], r['surplus_v'])} | {counts}")

    lines.append("d6 joint wins (all/selected), median within-layer rho across prefixes")
    lines.append("L joint/32 sel/8 | cold24 vs P C A N | suffix24 vs A | pressure vs P (shared, shared %, Beta)")
    for layer in p1.LAYERS:
        rows = [r for r in tables["layers"] if r["layer"] == layer]
        ranks = ["/".join(rho(rows, "rho_"+x+"_"+q) for q in "kv")
                 for x in ("cold24_P", "cold24_C", "cold24_A", "cold24_N", "G_suffix24_A", "pre_shared_P", "pre_shared_pct_P", "pre_beta_P")]
        lines.append(f"{layer:2} {sum(r['joint'] for r in rows):2} {sum(r['selected_joint'] for r in rows)} | "
                     f"{' '.join(ranks[:4])} | {ranks[4]} | {' '.join(ranks[5:])}")
    ties = sum(r["cutoff_tie"] for r in tables["layers"])
    lines.append(f"S: two smallest cold loads, ties {ties}/20. R: random two expectation. N=-W. Hindsight uses future data.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="merged Phase 3 directory")
    parser.add_argument("--out", type=Path, help="new directory for report and CSVs (default: stdout only)")
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),
                "choose a new output directory outside the Phase 3 input")
    tables = analyze(args.root)
    report = summary(tables)
    if args.out:
        args.out.mkdir(parents=True)
        for name, rows in tables.items():
            gate.save(args.out, f"phase31_{name}.csv", rows)
        (args.out / "phase31_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
