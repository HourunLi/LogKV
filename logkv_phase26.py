"""Pair 1, production B vs a persistent load-balanced ladder on B's inputs."""
import argparse
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from logkv_phase2 import CUT, FLUSH, LENGTH, ORDERS, SOURCES, arm_configs, bg, gate, p1, pair_inputs, require

METRICS = (*SOURCES, "total_k", "total_v")
WIDTH = 356


def worker(seq, root, prompts, model_args):
    os.environ.update(LOGKV_P1_PHASE2="1", LOGKV_P1_PHASE26="1")
    bg.worker(seq, root, prompts, model_args)


def reference_trace(ref, meta):
    """Copy just the B checks needed to rerun the report without the original directory."""
    seqs = meta["sequences"]
    require(meta["phase"] == 2 and meta["flush_tokens"] == FLUSH and len(seqs) == 8
            and all(s["arm"] == "B" for s in seqs[:4]) and meta["eval_prefill_chunk"] == LENGTH,
            "expected Phase 2 Pair 1 B/E reference")
    require(p1.records(ref, "prompts") == [dict(tokens=LENGTH, sha256=s["sha256"]) for s in seqs],
            "reference prompt mismatch")
    by_layer = defaultdict(list)
    for event in p1.records(ref, "dispatch"):
        by_layer[event["layer"]].append(event)
    require(set(by_layer) == set(range(36)) and all(len(v) == 120 for v in by_layer.values()),
            "incomplete Phase 2 dispatch")
    trace = []
    for layer in range(36):
        events = by_layer[layer][:60]
        for i, event in enumerate(events):
            f = i % 15
            require(event["start"] == f * FLUSH and event["active_after"] == [[24]*8]
                    and event["valid"] == FLUSH * 8, "invalid B reference")
        trace.append(dict(hashes=[e["assignment_sha256"] for e in events],
                          boundary=[events[i]["loads"] for i in range(8, 60, 15)]))
    return trace


def collect(args):
    import torch
    import eval as ev

    ref, root = args.reference.resolve(), args.out.resolve()
    require(not root.exists(), f"{root} exists, use report or choose a new directory")
    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need four visible GPUs")
    old = p1.read(ref / "boundaries.json")
    checks = reference_trace(ref, old)
    common = {k: old[k] for k in ("checkpoint_dir", "tokenizer_dir", "arch_name", "config_overrides",
                                  "eval_prefill_chunk")}
    require((Path(common["checkpoint_dir"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    table = p1.read(ref / "winner.json")
    p1.validate(table["s_h"])
    cfg = arm_configs(old["configs"]["B"], root / "winner.json")["B"]
    require(cfg["log_kv_B_prime"] == 370 and not cfg.get("log_kv_alpha_exact_tokens")
            and cfg.get("log_kv_seg_gap_max") is None and common["config_overrides"]["block_size"] == 33792,
            "expected unsegmented Phase 2 K24/P1024")
    prompts, sequences = pair_inputs(old, ev.Tokenizer(common["tokenizer_dir"]))
    bg.clear_diagnostics()
    root.mkdir(parents=True)
    p1.write(root / "winner.json", table)
    p1.write(root / "reference.json", checks)
    p1.write(root / "boundaries.json", dict(phase=2.6, reference=str(ref), gpus=args.gpus, config=cfg,
             flush_tokens=FLUSH, sequences=sequences[:4], sources=old["sources"], **common))
    print(f"Pair 1 hashes verified | {common['checkpoint_dir']} | B + LB | {' '.join(ORDERS)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(root, prompts[:4], dict(common, **cfg)), nprocs=args.gpus)
    bg.merge_workers(root, phase26=True)


def same_load(a, b):
    return (all(a[k] == b[k] for k in ("counts", "direct", "orphan", "shadow_counts", "moved"))
            and math.isclose(a["extra"], b["extra"], rel_tol=1e-6, abs_tol=1e-7))


def validate(root):
    events, ladder = bg.load(root, phase26=True)
    checks = p1.read(root / "reference.json")
    for layer in range(36):
        for i, e in enumerate(events[layer]):
            s, f = divmod(i, 15)
            require(e["assignment_sha256"] == checks[layer]["hashes"][i],
                    f"production B differs from Phase 2 L{layer} {ORDERS[s]} flush={f}")
            if f == 8:
                old = checks[layer]["boundary"][s]
                require(len(e["loads"]) == len(old) == 8 and all(map(same_load, e["loads"], old)),
                        f"Phase 2 d0 load mismatch L{layer} {ORDERS[s]}")
    prod = {(r["seq"], r["layer"], r["g"], r["flush"]): r for r in ladder}
    lb, sizes = {}, {}
    for r in p1.records(root, "lb"):
        s, layer, g, f = k = tuple(r[x] for x in ("seq", "layer", "g", "flush"))
        require(k in prod and k not in lb and f >= 8, f"unexpected LB lane {k}")
        b = prod[k]
        bg.storage(r)
        require(0 < sizes.setdefault(layer, b["cache_bytes"]) == b["cache_bytes"]
                and all(r[n] == b[n] for n in ("prefix_mass", "suffix_mass", "mass", "cache_bytes"))
                and all(math.isclose(r[n+"_energy"], b[n+"_energy"], rel_tol=1e-10) for n in SOURCES),
                f"LB budget, population or input energy mismatch {k}")
        x = r["load"]
        require(len(x["counts"]) == len(x["shadow_counts"]) == len(x["direct"]) == len(x["orphan"]) == 24
                and sum(x["counts"]) == sum(x["shadow_counts"]) == FLUSH and not x["opened"]
                and all(n == a + o and 0 <= a <= m and o >= 0 for n, a, o, m in
                        zip(x["counts"], x["direct"], x["orphan"], x["shadow_counts"]))
                and 0 <= x["moved"] <= sum(x["orphan"]) and 0 <= r["changed"] <= FLUSH, f"invalid LB load {k}")
        if f == 8:
            e = events[layer][15*s+f]
            require(r["provisional_sha256"] == e["assignment_sha256"] and same_load(x, e["loads"][g])
                    and r["changed"] == x["moved"], f"initial LB replay mismatch {k}")
        lb[k] = r
    require(len(lb) == 4 * len(p1.LAYERS) * 8 * 7, "incomplete seven-flush LB trajectory")
    return events, prod, lb


def occupancy(n):
    """Unsegmented two-private-level ladder. Output counts include singleton parents."""
    parents = max(0, (n - WIDTH + 1) // 2)
    return n - 2*parents, min(WIDTH, parents), max(0, parents - WIDTH)


def role(before, after):
    if before == after:
        return "unchanged"
    if before > after:
        return "donor"
    return "receiver" if before else "reactivated"


def trajectory(events, prod, lb, s, layer):
    """Keep d0 cohorts fixed. At later d, differences include all intervening decisions."""
    h = [[sum(events[layer][15*s+f]["loads"][g]["counts"][c] for f in range(8))
          for c in range(24)] for g in range(8)]
    cohorts = []
    for g in range(8):
        x = lb[s, layer, g, 8]["load"]
        cohorts.append(list(map(role, x["counts"], x["shadow_counts"])))
    loads = {arm: [[0]*24 for _ in range(8)] for arm in ("B", "LB")}
    cumulative = Counter()
    for f in range(8, 15):
        labels = dict(order=ORDERS[s], d=f-8, layer=layer)
        totals = Counter()
        populations = defaultdict(Counter)
        for g in range(8):
            k = s, layer, g, f
            b, alt = prod[k], lb[k]
            x = alt["load"]
            totals.update(tokens=FLUSH, orphan=sum(x["orphan"]), moved=x["moved"], extra=x["extra"],
                          changed=alt["changed"])
            for arm, row, incoming in (("B", b, events[layer][15*s+f]["loads"][g]["counts"]),
                                       ("LB", alt, x["shadow_counts"])):
                prefix = arm + "_"
                mass = loads[arm][g]
                for c, n in enumerate(incoming):
                    mass[c] += n
                occ = [occupancy(a+n) for a, n in zip(h[g], mass)]
                l0, l1, spill = map(sum, zip(*occ))
                require(row["width"] == WIDTH and row["levels"] == [l0, l1] and row["private"] == l0+l1
                        and row["shared"] == min(24*WIDTH, spill), f"tier replay mismatch {arm} {k}")
                totals.update({prefix+"l0": l0, prefix+"l1": l1, prefix+"shared": row["shared"],
                               prefix+"copies": row["copies"]})
                if g == 0:
                    totals[prefix+"cache_bytes"] = row["cache_bytes"]
                for name in SOURCES:
                    totals[prefix+name+"_sse"] += row[name]
                    totals[prefix+name+"_energy"] += row[name+"_energy"]
                    require(math.isclose(sum(row[name+"_by_cluster"]), row[name], abs_tol=1e-8),
                            f"cluster SSE mismatch {arm} {k}")
                for q in "kv":
                    totals[prefix+"total_"+q+"_ideal"] += row[q+"_ideal"]
                for name, counts in row["merges"].items():
                    cumulative[prefix+name] += sum(counts)
                for c, group in enumerate(cohorts[g]):
                    pop = populations[group]
                    if arm == "B":
                        pop.update(clusters=1, historical=h[g][c])
                    pop[prefix+"incoming"] += mass[c]
                    # Cumulative child rows consumed by private compaction, oldest first.
                    old_l0, _, old_spill = occupancy(h[g][c])
                    exposed = old_l0 + mass[c] - occ[c][0]
                    hist = min(old_l0, exposed)
                    pop[prefix+"historical_inputs"] += hist
                    pop[prefix+"new_inputs"] += exposed - hist
                    pop[prefix+"tier_inserts"] += occ[c][2] - old_spill
                    for name in SOURCES:
                        pop[prefix+name+"_sse"] += row[name+"_by_cluster"][c]
        totals.update(cumulative)
        for arm in ("B_", "LB_"):
            for q in "kv":
                for unit in ("sse", "energy"):
                    totals[arm+"total_"+q+"_"+unit] = sum(totals[arm+part+"_"+q+"_"+unit]
                                                         for part in ("prefix", "suffix"))
            for n in METRICS:
                totals[arm+n] = totals[arm+n+"_sse"] / totals[arm+n+"_energy"]
        for n in METRICS:
            totals["delta_"+n] = totals["LB_"+n] - totals["B_"+n]
            for pop in populations.values():
                parts = ("prefix_"+n[-1], "suffix_"+n[-1]) if n.startswith("total") else (n,)
                pop["delta_"+n] = sum(pop["LB_"+v+"_sse"] - pop["B_"+v+"_sse"] for v in parts) / totals["B_"+n+"_energy"]
        yield dict(labels, **totals), [dict(labels, cohort=name, **r) for name, r in populations.items()]


def compare_plugin(prod, lb, s, q):
    """Match Phase 2.5's d0 estimand: mean of lane contributions, excluding lexical L0."""
    name = "prefix_" + q
    effects, waking = [], []
    for layer in p1.LAYERS[1:]:
        for g in range(8):
            k = s, layer, g, 8
            x = lb[k]["load"]
            scale = 1e6 / prod[s, layer, g, 7][name+"_energy"]
            delta = [(a-b)*scale for a, b in zip(lb[k][name+"_by_cluster"], prod[k][name+"_by_cluster"])]
            effects.append(sum(delta))
            waking.append(sum(d for d, n, m in zip(delta, x["counts"], x["shadow_counts"]) if n == 0 and m))
    return f"{mean(effects):+.1f}/{mean(waking):+.1f}/{sum(d < 0 for d in effects)}"


def report(root):
    events, prod, lb = validate(root)
    paired, populations = [], []
    summary = {}
    for s, order in enumerate(ORDERS):
        by_d = defaultdict(list)
        for layer in p1.LAYERS:
            for row, groups in trajectory(events, prod, lb, s, layer):
                paired.append(row)
                populations.extend(groups)
                by_d[row["d"]].append(row)
        for d, rows in by_d.items():
            all5 = dict(order=order, d=d, layer="ALL5")
            for key in rows[0]:
                if key not in all5:
                    op = mean if key.split("_", 1)[-1] in METRICS else sum
                    all5[key] = op(r[key] for r in rows)
            paired.append(all5)
            summary[order, d] = all5
    for r in paired:
        r["extra_per_token"] = r["extra"] / r["tokens"]
        r["extra_per_move"] = r["extra"] / r["moved"] if r["moved"] else None
    gate.save(root, "phase26_paired.csv", paired)
    gate.save(root, "phase26_cohorts.csv", populations)
    lines = ["Pair 1 | B matched Phase 2 (36 layers), LB d0 verified | fixed B inputs, 5 layers",
             "LB-B cumulative NMSE x1e6 (negative favors LB) | current flush % of all assignments",
             "doc d  preK preV  sufK sufV  totalK totalV | orphan moved changed vs B extra/token"]
    for (order, d), r in sorted(summary.items(), key=lambda item: (item[0][1], ORDERS.index(item[0][0]))):
        metrics = " ".join(f"{r['delta_'+n]*1e6:+8.1f}" for n in METRICS)
        rates = " ".join(f"{100*r[n]/r['tokens']:5.2f}" for n in ("orphan", "moved", "changed"))
        lines.append(f"{order} {d} {metrics} | {rates} {r['extra_per_token']:.4f}")
    lines.append("B->LB entries: private0 private1 shared copies | cumulative prefix Beta tier | equal buffer bytes")
    for d in (0, 6):
        for order in ORDERS:
            r = summary[order, d]
            def pair(key):
                return f"{r['B_'+key]}->{r['LB_'+key]}"
            lines.append(f"{order} {d} {pair('l0')} {pair('l1')} {pair('shared')} {pair('copies')} | "
                         f"{pair('beta_prefix')} {pair('tier_prefix')} | {r['B_cache_bytes']}")
    lines.append("Phase 2.5 d0 prefix x1e6, 32 lanes excl L0 | mean/wake/better")
    for s in (1, 3):
        lines.append(f"{ORDERS[s]} K {compare_plugin(prod, lb, s, 'k')} V {compare_plugin(prod, lb, s, 'v')}")
    text = "\n".join(lines) + "\n"
    (root / "phase26_report.txt").write_text(text)
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpus", type=int, choices=[4], default=4)
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
