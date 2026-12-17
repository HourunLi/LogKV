"""32K crossed B vs an independent 23+1 ladder on the same B inputs."""
import argparse
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from logkv_phase2 import FLUSH, LENGTH, ORDERS, SOURCES, arm_configs, bg, gate, p1, require, source_tokens
from logkv_phase26 import METRICS, WIDTH, occupancy


def worker(seq, root, prompts, model_args):
    os.environ.update(LOGKV_P1_PHASE2="1", LOGKV_P1_PHASE3="1")
    bg.worker(seq, root, prompts, model_args)


def reference_inputs(ref, old, tokenizer):
    require(old["flush_tokens"] == FLUSH, "unexpected reference flush size")
    docs = [old["sources"][name] for name in ("1A", "1B", "2A", "2B")]
    prompts, meta = bg.crossed_inputs([(d["source"], source_tokens(d, tokenizer)) for d in docs])
    require(all(old[k] == v for k, v in meta.items())
            and p1.records(ref, "prompts") == [dict(tokens=LENGTH, sha256=s["sha256"]) for s in meta["sequences"]],
            "original span, boundary or prompt mismatch")
    hashes = [[] for _ in range(36)]
    for e in p1.records(ref, "dispatch"):
        layer = e["layer"]
        require(layer in range(36) and e["start"] == len(hashes[layer]) % 15 * FLUSH
                and e["valid"] == 8 * FLUSH and e["active_after"] == [[24]*8], "invalid B reference dispatch")
        hashes[layer].append(e["assignment_sha256"])
    require(all(len(h) == 8*15 for h in hashes), "incomplete B reference")
    return prompts, meta, hashes


def collect(args):
    import torch
    import eval as ev

    ref, root = args.reference.resolve(), args.out.resolve()
    require(not root.exists(), f"{root} exists, use report or choose a new directory")
    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need eight visible GPUs")
    old = p1.read(ref / "boundaries.json")
    require(not old.get("phase"), "use the original B-only gate, not Phase 2 B/E")
    require((Path(old["checkpoint"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    table = p1.read(ref / "winner.json")
    p1.validate(table["s_h"])
    config = arm_configs(old["config"], root / "winner.json")["B"]
    cfg = ev._coerce_yaml_sci_floats(ev.expand_env_vars(ev._load_yaml_config(str(bg.BASE), "")))
    common = dict(checkpoint_dir=old["checkpoint"], tokenizer_dir=old["tokenizer"], arch_name=cfg["arch_name"],
                  config_overrides=cfg["config_overrides"], eval_prefill_chunk=LENGTH)
    require(config["log_kv_B_prime"] == 370 and not config.get("log_kv_alpha_exact_tokens")
            and config.get("log_kv_seg_gap_max") is None and common["config_overrides"]["block_size"] == 33792,
            "expected unsegmented B K24/P1024")
    prompts, meta, hashes = reference_inputs(ref, old, ev.Tokenizer(old["tokenizer"]))
    bg.clear_diagnostics()
    root.mkdir(parents=True)
    p1.write(root / "winner.json", table)
    p1.write(root / "reference.json", hashes)
    p1.write(root / "boundaries.json", dict(meta, phase=3, reference=str(ref), config=config, gpus=args.gpus, **common))
    print(f"Eight prompts verified | {old['checkpoint']} | B + 23+1 | two pairs x {' '.join(ORDERS)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(root, prompts, dict(common, **config)), nprocs=args.gpus)
    bg.merge_workers(root, phase3=True)


def validate_b(root, *, phase33=False, phase34b=False, phase35=False, bplus_pair=None):
    """Load the production B trajectory independently of any policy replica."""
    events, ladder = bg.load(root, phase3=True, phase33=phase33, phase34b=phase34b, phase35=phase35,
                             bplus_pair=bplus_pair)
    hashes = p1.read(root / "reference.json")
    require(len(hashes) == 36 and all(len(hashes[l]) == len(events[l]) for l in range(36)),
            "incomplete Phase 3 B reference")
    for layer in range(36):
        for i, e in enumerate(events[layer]):
            require(e["assignment_sha256"] == hashes[layer][i],
                    f"B differs from reference L{layer} seq={i//15} flush={i%15}")
    prod = {(r["seq"], r["layer"], r["g"], r["flush"]): r for r in ladder}
    return events, prod


def validate(root, *, phase33=False, phase34b=False, phase35=False, bplus_pair=None):
    events, prod = validate_b(root, phase33=phase33, phase34b=phase34b, phase35=phase35, bplus_pair=bplus_pair)
    return events, prod, policy_rows(root, prod, "delayed")


def policy_rows(root, prod, name):
    policy, sizes = {}, {}
    for r in p1.records(root, name):
        s, layer, g, f = key = tuple(r[n] for n in ("seq", "layer", "g", "flush"))
        require(key in prod and key not in policy, f"unexpected {name} row {key}")
        b = prod[key]
        bg.storage(r)
        require(0 < sizes.setdefault(layer, b["cache_bytes"]) == b["cache_bytes"]
                and all(r[n] == b[n] for n in ("cache_bytes", "prefix_mass", "suffix_mass", "mass"))
                and all(math.isclose(r[n+"_energy"], b[n+"_energy"], rel_tol=1e-10) for n in SOURCES),
                f"budget, mass or input energy mismatch {key}")
        if name == "bplus":
            require(r["changed"] == 0, f"B+ changed production assignments {key}")
        else:
            require(0 <= r["changed"] <= FLUSH and all(r["prefix_"+q+"_by_cluster"][23] == 0 for q in "kv"),
                    f"invalid assignments or historical mass in {name} slot {key}")
        policy[key] = r
    require(len(policy) == len(prod), f"incomplete {name} trajectory")
    for (s, layer, g, f), r in policy.items():
        if s % 2 and f < 8:
            other = policy[s-1, layer, g, f]
            require(all(r[n] == other[n] for n in r if n != "seq"), f"{name} prefix mismatch {(s, layer, g, f)}")
    return policy


def trajectory(events, prod, delayed, s, layer, *, held=False):
    policy = "H" if held else "G"
    mass = {arm: [[0]*24 for _ in range(8)] for arm in ("B", policy)}
    cumulative = Counter()
    for f in range(15):
        totals = Counter()
        loads = events[layer][s*15+f]["loads"]
        for g in range(8):
            key = s, layer, g, f
            alt = delayed[key]
            totals.update(lanes=1, changed=alt["changed"], tokens=FLUSH)
            for arm, r, counts in (("B", prod[key], loads[g]["counts"]), (policy, alt, alt["counts"])):
                hist = mass[arm][g]
                require(len(counts) == 24 and sum(counts) == FLUSH and min(counts) >= 0, f"bad load {arm} {key}")
                opened = [c for c, n in enumerate(counts) if n and not hist[c]]
                hist[:] = [m+n for m, n in zip(hist, counts)]
                active = sum(m > 0 for m in hist)
                if arm == policy:
                    require(opened == r["opened"] and active == r["active"] and all(hist[:23])
                            and (hist[23] == 0 or (not held and f >= 8)), f"invalid 23-cluster schedule {arm} {key}")
                else:
                    require(active == 24, f"B not saturated {key}")
                l0, l1, spill = map(sum, zip(*map(occupancy, hist)))
                require(r["width"] == WIDTH and r["levels"] == [l0, l1] and r["private"] == l0+l1
                        and r["shared"] == min(24*WIDTH, spill), f"tier replay mismatch {arm} {key}")
                p = arm + "_"
                totals.update({p+"l0": l0, p+"l1": l1, p+"shared": r["shared"], p+"copies": r["copies"],
                               p+"active24": int(active == 24), p+"opened24": int(23 in opened),
                               p+"fed24": int(counts[23] > 0), p+"load24": counts[23]})
                if g == 0:
                    totals[p+"cache_bytes"] = r["cache_bytes"]
                for name in SOURCES:
                    require(math.isclose(sum(r[name+"_by_cluster"]), r[name], abs_tol=1e-8),
                            f"cluster SSE mismatch {arm} {key}")
                    totals[p+name+"_sse"] += r[name]
                    totals[p+name+"_energy"] += r[name+"_energy"]
                for name, values in r["merges"].items():
                    cumulative[p+name] += sum(values)
        totals.update(cumulative)
        for p in ("B_", policy+"_"):
            for q in "kv":
                for unit in ("sse", "energy"):
                    totals[p+"total_"+q+"_"+unit] = sum(totals[p+part+"_"+q+"_"+unit] for part in ("prefix", "suffix"))
            for name in METRICS:
                if f >= 8 or not name.startswith("suffix"):
                    totals[p+name] = totals[p+name+"_sse"] / totals[p+name+"_energy"]
        for name in METRICS:
            if "B_"+name in totals:
                totals["delta_"+name] = totals[policy+"_"+name] - totals["B_"+name]
        yield dict(pair=1+s//4, order=ORDERS[s%4], flush=f, d=f-8, layer=layer, **totals)


def report(root):
    events, prod, delayed = validate(root)
    paired, summary = [], {}
    for s in range(8):
        layers = [trajectory(events, prod, delayed, s, layer) for layer in p1.LAYERS]
        for rows in zip(*layers):
            paired.extend(rows)
            first = rows[0]
            all5 = {k: first[k] for k in ("pair", "order", "flush", "d")}
            all5["layer"] = "ALL5"
            for k in first:
                if k not in all5:
                    op = mean if k.split("_", 1)[-1] in METRICS else sum
                    all5[k] = op(r[k] for r in rows)
            paired.append(all5)
            summary[s, first["d"]] = all5
    gate.save(root, "phase3_paired.csv", paired)
    lines = ["Phase 3 | B hashes matched 36 layers | 23+1 on B inputs | equal buffer bytes",
             "G-B cumulative NMSE x1e6, 5 layers (negative favors G) | G slot 24 lanes and current load %",
             "pair doc  d    preK    preV    sufK    sufV  totalK  totalV | active/40 fed load%"]
    for pair in (1, 2):
        start = 4*(pair-1)
        for d in (-1, 0, 6):
            for s in range(start, start+4):
                r = summary[s, d]
                vals = " ".join(f"{r['delta_'+n]*1e6:+7.1f}" if "delta_"+n in r else "     NA" for n in METRICS)
                lines.append(f"{pair} {r['order']} {d:2} {vals} | {r['G_active24']}/40 {r['G_fed24']:2} "
                             f"{100*r['G_load24']/r['tokens']:.2f}")
        switch, control = [], []
        for n in METRICS:
            aa, ab, bb, ba = [summary[start+i, 6]["delta_"+n]*1e6 for i in range(4)]
            switch.append((ab+ba)/2)
            control.append((aa+bb)/2)
        interaction = [x-y for x, y in zip(switch, control)]
        for name, vals in (("switch", switch), ("control", control), ("interaction", interaction)):
            lines.append(f"{pair} d6 {name} " + " ".join(f"{v:+.1f}" for v in vals))
    lines.append("B->G shared entries at d=-1,6 | cumulative post-boundary prefix Beta/tier merges at d=6")
    for s in range(8):
        pre, end = summary[s, -1], summary[s, 6]
        lines.append(f"{end['pair']} {end['order']} {pre['B_shared']}->{pre['G_shared']} "
                     f"{end['B_shared']}->{end['G_shared']} | {end['B_beta_prefix']}->{end['G_beta_prefix']} "
                     f"{end['B_tier_prefix']}->{end['G_tier_prefix']}")
    text = "\n".join(lines) + "\n"
    (root / "phase3_report.txt").write_text(text)
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpus", type=int, choices=[8], default=8)
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
