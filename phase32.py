"""Phase 3.2. Test first-flush reservation rules on the other document pair, offline."""
import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import median

import logkv_phase3 as phase3
from logkv_phase2 import FLUSH, ORDERS, gate, p1, require
from phase27 import rank_corr
from phase31 import EPS, GROUPS, SCOPES, combine, lane_effect

DIRECTIONS = ("AB", "BA")
PRIMARY = "cost"
SIGNALS = (PRIMARY, "dk", "dv", "beta", "private_loss", "top1", "cold24")


def check_sources(meta):
    docs = meta["sources"]
    require(set(docs) == {"1A", "1B", "2A", "2B"}
            and len({d["source"] for d in docs.values()}) == 4
            and all(len(d["hashes"]) == 2 for d in docs.values())
            and len({h for d in docs.values() for h in d["hashes"]}) == 8,
            "need four distinct documents and eight distinct spans")
    for s in meta["sequences"]:
        require([d["id"] for d in s["documents"]] == [str(s["pair"]) + c for c in s["order"]],
                "document IDs do not match the pair and order")


def first_flush(b, g, counts):
    """Only f=0 may be observed at decision time. Lower scores favor reservation."""
    dk, dv = (lane_effect(b, g, q) for q in "kv")
    scores = dict(cost=max(dk, dv), dk=dk, dv=dv,
                  beta=sum(g["merges"]["beta"]) - sum(b["merges"]["beta"]),
                  private_loss=b["private"] - g["private"],
                  top1=(max(g["counts"]) - max(counts)) / FLUSH, cold24=counts[23])
    require(all(map(math.isfinite, scores.values())), "nonfinite first-flush signal")
    return scores


def layer_data(events, prod, delayed, seq, layer):
    loads = events[layer][15*seq]["loads"]
    cold = [first_flush(prod[seq, layer, i, 0], delayed[seq, layer, i, 0], loads[i]["counts"])
            for i in GROUPS]
    delta = {}
    for base in phase3.trajectory(events, prod, delayed, seq, layer):
        f = base["flush"]
        if f >= 7:
            b = [prod[seq, layer, i, f] for i in GROUPS]
            g = [delayed[seq, layer, i, f] for i in GROUPS]
            _, delta[f] = combine(b, g, (), base)
    return cold, delta


def load(root):
    check_sources(p1.read(root / "boundaries.json"))
    events, prod, delayed = phase3.validate(root)
    cold, local = {1: {}, 2: {}}, {1: {}, 2: {}}
    effects = {pair: {d: {} for d in range(7)} for pair in (1, 2)}
    for s in (1, 3, 5, 7):
        pair = 1 + s//4
        for layer in p1.LAYERS:
            x, control = layer_data(events, prod, delayed, s-1, layer)
            y, switch = layer_data(events, prod, delayed, s, layer)
            require(x == y, f"unmatched cold signals seq={s} L{layer}")
            for i in GROUPS:
                # The switch and its continuation share one key and one decision.
                key = ORDERS[s % 4], layer, i
                cold[pair][key] = x[i]
                local[pair][key] = {}
                # Local NMSE for ranks only. Policies use the full layer denominator.
                for tag, seq, f in (("P", s-1, 7), ("C", s-1, 14), ("W", s, 14)):
                    k = seq, layer, i, f
                    for q in "kv":
                        local[pair][key][tag+"_"+q] = lane_effect(prod[k], delayed[k], q)
                for d in range(7):
                    snapshots = {"P": control[7], "C": control[8+d], "W": switch[8+d]}
                    effects[pair][d][key] = {tag+"_"+q: row["total_"+q][i]
                                             for tag, row in snapshots.items() for q in "kv"}
    return cold, effects, local


def evaluate(weights, effects, layers=p1.LAYERS, orders=DIRECTIONS):
    """Sparse 0/1 mask, or inclusion probabilities for the exact random expectation."""
    active = [(key, w) for key, w in weights.items() if key[1] in layers and key[0] in orders]
    row = dict(count=sum(w for _, w in active))
    for q in "kv":
        for tag in "PWC":
            name = tag + "_" + q
            row[name] = math.fsum(w * effects[k][name] for k, w in active) / (len(layers)*len(orders))
        row["M_"+q] = (row["W_"+q] + row["C_"+q]) / 2
        row["A_"+q] = row["C_"+q] - row["W_"+q]
    row["joint"] = max(row["W_k"], row["W_v"]) < -EPS
    row["mixed_ok"] = max(row["M_k"], row["M_v"]) <= EPS
    ok = row["joint"] and row["mixed_ok"]
    row["status"] = "OFF" if not row["count"] else "PASS" if ok else "FAIL"
    return row


def choose(signal, cutoff, cold):
    """Apply the frozen rule. No outcomes are available here, even for tie breaking."""
    if cutoff is None:
        return {}
    if signal == "layers":
        return {k: 1 for k in cold if k[1] in cutoff}
    return {k: 1 for k, x in cold.items() if x[signal] <= cutoff}


def fit(signal, cold, effects):
    """One global cutoff on one training pair. An empty choice is always available."""
    if signal == "layers":
        candidates = [tuple(l for i, l in enumerate(p1.LAYERS) if bits & (1 << i))
                      for bits in range(1, 1 << len(p1.LAYERS))]
    else:
        candidates = sorted({x[signal] for x in cold.values()})
    best, cutoff = None, None
    joint = eligible = 0
    for t in candidates:
        row = evaluate(choose(signal, t, cold), effects)
        joint += row["joint"]
        if row["status"] == "PASS":
            eligible += 1
            objective = max(row["W_k"], row["W_v"]), max(row["M_k"], row["M_v"]), row["count"]
            if best is None or objective < best:
                best, cutoff = objective, t
    score = evaluate(choose(signal, cutoff, cold), effects)
    return dict(rule=signal, cutoff=cutoff, candidates=len(candidates), joint_count=joint,
                eligible=eligible, **score)


def static_groups(effects):
    """Use the same layer/group IDs on every document. Both training prefixes vote as a mean."""
    mask = {}
    for layer in p1.LAYERS:
        for i in GROUPS:
            block = {(order, layer, i): 1 for order in DIRECTIONS}
            if evaluate(block, effects, [layer])["status"] == "PASS":
                mask.update(block)
    return mask


def random_matched(cold, mask):
    counts = Counter(k[:2] for k in mask)
    return {k: counts[k[:2]] / len(GROUPS) for k in cold if counts[k[:2]]}


def smallest_two(cold, signal):
    mask = {}
    for order in DIRECTIONS:
        for layer in p1.LAYERS:
            ids = sorted(GROUPS, key=lambda i: (cold[order, layer, i][signal], i))[:2]
            mask.update({(order, layer, i): 1 for i in ids})
    return mask


def ranks(cold, local):
    for order in DIRECTIONS:
        for layer in p1.LAYERS:
            keys = [(order, layer, i) for i in GROUPS]
            for signal in SIGNALS:
                x = [cold[k][signal] for k in keys]
                row = dict(order=order, layer=layer, signal=signal)
                for q in "kv":
                    for tag in "PWC":
                        name = tag + "_" + q
                        row[name] = rank_corr(x, [local[k][name] for k in keys])
                    row["A_"+q] = rank_corr(x, [local[k]["C_"+q] - local[k]["W_"+q] for k in keys])
                yield row


def fold(train_cold, train_effects, test_cold):
    """Freeze every mask before opening the held-out outcomes."""
    fits, masks = [], {}
    for rule in (*SIGNALS, "layers"):
        result = fit(rule, train_cold, train_effects)
        fits.append(result)
        masks[rule] = choose(rule, result["cutoff"], test_cold)
    masks["static"] = static_groups(train_effects)
    masks["matched"] = random_matched(test_cold, masks[PRIMARY])
    masks["S"] = smallest_two(test_cold, "cold24")
    masks["cost2"] = smallest_two(test_cold, PRIMARY)
    masks["R2"] = dict.fromkeys(test_cold, 0.25)
    masks["G"] = dict.fromkeys(test_cold, 1)
    masks["B"] = {}
    return fits, masks


def analyze(root):
    cold, effects, local = load(root)
    tables = {key: [] for key in ("train", "test", "lanes", "ranks")}
    for train, test in ((1, 2), (2, 1)):
        split = dict(train=train, test=test)
        fits, masks = fold(cold[train], effects[train][6], cold[test])
        tables["train"].extend(dict(split, **r) for r in fits)
        for key, scores in cold[test].items():
            order, layer, i = key
            row = dict(split, order=order, layer=layer, g=i, **scores, **local[test][key])
            row.update({"contrib_"+k: v for k, v in effects[test][6][key].items()})
            row.update({"use_"+rule: mask.get(key, 0) for rule, mask in masks.items()})
            tables["lanes"].append(row)
        tables["ranks"].extend(dict(split, **r) for r in ranks(cold[test], local[test]))
        for rule, mask in masks.items():
            for d, snapshot in effects[test].items():
                if rule != PRIMARY and d != 6:
                    continue
                for scope, layers in SCOPES.items():
                    if scope != "ALL5" and (d != 6 or rule not in (PRIMARY, "matched")):
                        continue
                    for orders in (DIRECTIONS, ("AB",), ("BA",)):
                        row = evaluate(mask, snapshot, layers, orders)
                        tables["test"].append(dict(split, rule=rule, d=d, scope=scope,
                                                   order="mean" if orders == DIRECTIONS else orders[0], **row))
    return tables


def summary(tables):
    def result(row):
        pairs = ["/".join(f"{row[tag+'_'+q]*1e6:+.1f}" for q in "kv") for tag in "PWCM"]
        return f"{row['count']:2g} " + " ".join(pairs) + " " + row["status"]

    lines = ["Phase 3.2 | fixed B inputs, known f8 release | K/V total NMSE delta x1e6 vs B",
             "d6 | n P(f7) W(switch) C(control) M((W+C)/2) | PASS if both W<0 and both M<=0",
             "Primary cost=max(dk,dv) at f0. OFF means no reservation. Other rules are diagnostic."]
    passes = 0
    for train, test in ((1, 2), (2, 1)):
        fits = {r["rule"]: r for r in tables["train"] if r["train"] == train}
        rows = {(r["rule"], r["scope"], r["order"]): r for r in tables["test"]
                if r["test"] == test and r["d"] == 6}
        primary = rows[PRIMARY, "ALL5", "mean"]
        passes += primary["status"] == "PASS"
        lines.append(f"Train {train} -> test {test} | cost train {result(fits[PRIMARY])}")
        off = []
        for rule in (PRIMARY, "matched", "layers", "static", "S", "cost2", "R2", "G", *SIGNALS[1:]):
            cutoff = ""
            if rule in fits:
                r = fits[rule]
                t = r["cutoff"]
                if t is None and rule in SIGNALS[1:]:
                    off.append(rule)
                    continue
                cutoff = " train=OFF" if t is None else " cutoff=" + (str(t) if rule == "layers" else f"{t:.6g}")
                if rule == PRIMARY:
                    cutoff += f" train candidates/joint/eligible={r['candidates']}/{r['joint_count']}/{r['eligible']}"
            lines.append(f"{rule:12} {result(rows[rule, 'ALL5', 'mean'])}{cutoff}")
        if off:
            lines.append("Other thresholds OFF in training | " + " ".join(off))
        for scope, order in (("ALL5", "AB"), ("ALL5", "BA"), ("EXCL0", "mean"),
                             ("EXCL32", "mean"), ("MID3", "mean")):
            lines.append(f"cost {order if scope == 'ALL5' else scope:7} {result(rows[PRIMARY, scope, order])}")
    lines.append(f"Primary held-out pair means passed {passes}/2. Two pairs only.")
    lines.append("Median within-layer Spearman vs local P W C A=C-W | K/V (valid of 20)")
    for signal in SIGNALS:
        cells = []
        for tag in "PWCA":
            pair = []
            for q in "kv":
                name = tag + "_" + q
                valid = [r[name] for r in tables["ranks"] if r["signal"] == signal and r[name] is not None]
                pair.append(f"{median(valid):+.2f}({len(valid)})" if valid else "NA")
            cells.append("/".join(pair))
        lines.append(f"{signal:12} " + " ".join(cells))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="merged Phase 3 directory")
    parser.add_argument("--out", type=Path, help="new directory for report and CSVs (default stdout only)")
    args = parser.parse_args()
    if args.out:
        require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),
                "choose a new output directory outside the Phase 3 input")
    tables = analyze(args.root)
    report = summary(tables)
    if args.out:
        args.out.mkdir(parents=True)
        for name, rows in tables.items():
            gate.save(args.out, f"phase32_{name}.csv", rows)
        (args.out / "phase32_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
