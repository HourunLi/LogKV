"""Pair 1, 32K, B/E crossed prefill. The report subcommand only needs Python."""

import argparse
import math
import os
from collections import defaultdict
from itertools import islice
from pathlib import Path
from statistics import mean

import logkv_boundary_gate as bg
from logkv_boundary_gate import CUT, FLUSH, LENGTH, ORDERS, gate, p1, require

ARMS = ("B", "E")
SOURCES = ("prefix_k", "prefix_v", "suffix_k", "suffix_v")


def source_tokens(doc, tokenizer):
    path, sep, index = doc["source"].rpartition("#text=")
    if sep:
        from eval_tasks.long_ppl.long_ppl_utils import _texts

        text = next(islice(_texts(Path(path)), int(index) - 1, int(index)), None)
        require(text is not None, f"missing {doc['source']}")
    else:
        text = Path(doc["source"]).read_text(encoding="utf-8")
    return tokenizer.encode(text, bos=False, eos=False, max_length=LENGTH).tolist()


def pair_prompts(reference, tokenizer, pair):
    """Resolve only the two originally selected documents, never repeat selection."""
    halves = {}
    for name in (f"{pair}A", f"{pair}B"):
        doc = reference["sources"][name]
        ids = source_tokens(doc, tokenizer)
        halves[name] = ids[:CUT], ids[CUT:]
        require(len(ids) == LENGTH and list(map(bg.digest, halves[name])) == doc["hashes"],
                f"source span hash mismatch {name}")
    prompts = []
    for i, order in enumerate(ORDERS, start=4*(pair-1)):
        s = reference["sequences"][i]
        a, b = (f"{pair}{x}" for x in order)
        ids = halves[a][0] + halves[b][1]
        require((s["seq"], s["pair"], s["order"], s["boundaries"], s["sha256"])
                == (i, pair, order, [CUT], bg.digest(ids))
                and s["documents"] == [{"id": a, "start": 0}, {"id": b, "start": CUT}],
                f"reference prompt mismatch {order}")
        prompts.append(ids)
    return prompts


def pair_inputs(reference, tokenizer):
    prompts = pair_prompts(reference, tokenizer, 1)
    seqs = []
    for arm in ARMS:
        for i, order in enumerate(ORDERS):
            s = reference["sequences"][i]
            seqs.append(dict(s, seq=len(seqs), arm=arm, label=f"pair1_{arm}_{order}"))
    return prompts * len(ARMS), seqs


def arm_configs(config, table):
    require(config["log_kv_semantic_seed_mode"] == "legacy" and not config["log_kv_semantic_seed_stop"]
            and config["log_kv_semantic_lambda_attach"] == config["log_kv_cluster_lambda_rel"] == 1
            and not config["log_kv_semantic_novelty_dispatch"]
            and config["log_kv_budget_mode"] == "direct_int8" and config["log_kv_shared_tier"]
            and config["log_kv_copy_pool_tokens"] == 1024 and config["log_kv_copy_pool_policy"] == "per_token"
            and config["log_kv_cluster_k_max"] == 24, "expected original B K24/P1024 reference")
    b = dict(config, log_kv_semantic_s_h_path=str(table))
    e = dict(b, log_kv_semantic_seed_mode="historical_aware", log_kv_semantic_seed_stop=True,
             log_kv_semantic_lambda_seed=3., log_kv_semantic_lambda_seed_warm=None)
    return {"B": b, "E": e}


def worker(seq, root, prompts, common, configs):
    os.environ["LOGKV_P1_PHASE2"] = "1"
    bg.worker(seq, root, prompts, dict(common, **configs[ARMS[seq // 4]]))


def collect(args):
    import torch
    import eval as ev

    ref, root = args.reference.resolve(), args.out.resolve()
    require(not root.exists(), f"{root} exists, use report or choose a new directory")
    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need eight visible GPUs")
    old = p1.read(ref / "boundaries.json")
    require(old["flush_tokens"] == FLUSH and not old.get("phase"), "expected B-only reference")
    require((Path(old["checkpoint"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    table = p1.read(ref / "winner.json")
    p1.validate(table["s_h"])
    configs = arm_configs(old["config"], root / "winner.json")
    prompts, sequences = pair_inputs(old, ev.Tokenizer(old["tokenizer"]))
    cfg = ev._coerce_yaml_sci_floats(ev.expand_env_vars(ev._load_yaml_config(str(bg.BASE), "")))
    common = dict(checkpoint_dir=old["checkpoint"], tokenizer_dir=old["tokenizer"],
                  arch_name=cfg["arch_name"], config_overrides=cfg["config_overrides"], eval_prefill_chunk=LENGTH)
    bg.clear_diagnostics()
    root.mkdir(parents=True)
    p1.write(root / "winner.json", table)
    p1.write(root / "boundaries.json", dict(phase=2, reference=str(ref), gpus=args.gpus, configs=configs,
             flush_tokens=FLUSH, sequences=sequences, sources={n: old["sources"][n] for n in ("1A", "1B")}, **common))
    print(f"Pair 1 hashes verified | {old['checkpoint']} | B/E x {' '.join(ORDERS)}", flush=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    torch.multiprocessing.spawn(worker, args=(root, prompts, common, configs), nprocs=args.gpus)
    bg.merge_workers(root)


def identity(seq, f, layer):
    return dict(arm=ARMS[seq // 4], order=ORDERS[seq % 4], flush=f, d=f - 8, layer=layer)


def average(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return mean(values) if values else None


def load_metrics(events):
    """Track identities through the switch. A cluster opened at d=0 may be unused later."""
    rows = {}
    for seq in range(8):
        active = defaultdict(set)
        at_switch = defaultdict(set)
        unfed = defaultdict(set)
        for f in range(15):
            groups = defaultdict(list)
            for layer in range(36):
                e = events[layer][seq * 15 + f]
                require(len(e["loads"]) == 8 and sum(len(x["opened"]) for x in e["loads"]) == e["opened"],
                        "incomplete load trace")
                for g, x in enumerate(e["loads"]):
                    key = layer, g
                    live = active[key]
                    opened = set(x["opened"])
                    before = len(live)
                    require(not opened.intersection(live) and opened.issubset(range(24)), "slot reuse")
                    if f == 8:
                        at_switch[key] = opened
                        unfed[key] = live.copy()
                    live.update(opened)
                    counts, direct, orphan, shadow = (x[k] for k in ("counts", "direct", "orphan", "shadow_counts"))
                    require(len(live) == e["active_after"][0][g]
                            and all(len(v) == 24 for v in (counts, direct, orphan, shadow))
                            and sum(counts) == sum(shadow) == FLUSH
                            and all(n == a + o and min(a, o, h - a) >= 0 and (c in live or n == h == 0)
                                    for c, (n, a, o, h) in enumerate(zip(counts, direct, orphan, shadow)))
                            and x["new_mass"] == sum(counts[c] for c in opened)
                            and x["movable"] == sum(orphan) - len(opened)
                            and 0 <= x["moved"] <= x["lower"] <= x["movable"], "invalid load accounting")
                    if f >= 8:
                        unfed[key].difference_update(c for c, n in enumerate(counts) if n)
                    lane = dict(prefix_unfed=len(unfed[key]) if f >= 8 else 0, free_before=24 - before, opened=len(opened), new_mass=x["new_mass"],
                                d0_mass=sum(counts[c] for c in at_switch[key]), orphan=sum(orphan),
                                **{k: x[k] for k in ("movable", "lower", "moved", "extra", "next_gap", "lower_gap")})
                    for pop in ("all_load", "orphan_load", "shadow_load"):
                        lane.update({pop + "_" + k: v for k, v in x[pop].items()})
                    groups[layer].append(lane)
                    groups["ALL36"].append(lane)
            for layer, lanes in groups.items():
                r = identity(seq, f, layer)
                for key in lanes[0]:
                    r[key] = (average(lanes, key) if "_load_" in key or key.endswith("_gap")
                              else sum(x[key] for x in lanes))
                r["tokens"] = len(lanes) * FLUSH
                r["extra_per_move"] = r["extra"] / r["moved"] if r["moved"] else None
                rows[seq, f, layer] = r
    return rows


def ladder_metrics(ladder):
    by_layer = defaultdict(list)
    sizes = {}
    for r in ladder:
        layer = r["layer"]
        require(0 < sizes.setdefault(layer, r["cache_bytes"]) == r["cache_bytes"], "cache budget mismatch")
        by_layer[r["seq"], r["flush"], layer].append(r)
    results = {}
    for seq in range(8):
        for f in range(15):
            layers = []
            for layer in p1.LAYERS:
                lanes = by_layer[seq, f, layer]
                row = identity(seq, f, layer)
                row["cache_bytes"] = sizes[layer]
                for name in SOURCES:
                    energy = sum(x[name + "_energy"] for x in lanes)
                    sse = sum(x[name] for x in lanes)
                    valid = f >= 8 or name.startswith("prefix")
                    require(math.isfinite(sse) and sse >= 0 and math.isfinite(energy)
                            and (energy > 0 if valid else energy == sse == 0), f"invalid {name} energy or SSE")
                    row[name + "_energy"] = energy
                    row[name + "_sse"] = sse
                    row[name + "_nmse"] = sse / energy if valid else None
                for key in ("k", "v"):
                    name = "prefix_" + key + "_sse"
                    row["total_" + key + "_sse"] = row[name] + row["suffix_" + key + "_sse"]
                    row["prefix_" + key + "_change"] = row[name] - results[seq, 7, layer][name] if f >= 8 else None
                for key in ("private", "shared", "copies"):
                    row[key] = sum(x[key] for x in lanes)
                for key in ("beta", "tier", "beta_prefix", "tier_prefix"):
                    row[key] = sum(sum(x["merges"][key]) for x in lanes)
                for key in ("beta_prefix", "tier_prefix"):
                    cumulative = key + "_cumulative"
                    row[cumulative] = row[key] + (results[seq, f - 1, layer][cumulative] if f > 8 else 0)
                results[seq, f, layer] = row
                layers.append(row)
            combined = identity(seq, f, "ALL5")
            for key in layers[0]:
                if key not in combined:
                    combined[key] = (None if layers[0][key] is None else
                                     mean(x[key] for x in layers) if key.endswith("_nmse") else
                                     sum(x[key] for x in layers))
            results[seq, f, "ALL5"] = combined
    return results


def contrasts(metrics):
    """Paired arm differences, then the interaction. Match suffix and prefix separately by direction."""
    for f in range(7, 15):
        for layer in [*p1.LAYERS, "ALL5"]:
            for name in SOURCES:
                if f == 7 and name.startswith("suffix"):
                    continue
                values = [metrics[i, f, layer][name + "_nmse"] for i in range(8)]
                delta = [e - b for b, e in zip(values[:4], values[4:])]
                controls = (2, 0) if name.startswith("suffix") else (0, 2)
                ab, ba = (delta[i] - delta[j] for i, j in zip((1, 3), controls))
                yield dict(layer=layer, d=f - 8, metric=name, **dict(zip(ORDERS, delta)),
                           switch=mean(delta[1::2]), control=mean(delta[::2]),
                           AB_interaction=ab, BA_interaction=ba, interaction=(ab + ba) / 2)


def report(root):
    meta = p1.read(root / "boundaries.json")
    seqs = meta["sequences"]
    require(all(s["arm"] == ARMS[i // 4] and s["sha256"] == seqs[i % 4]["sha256"]
                for i, s in enumerate(seqs)), "B/E inputs differ")
    configs = meta["configs"]
    require(configs == arm_configs(configs["B"], configs["B"]["log_kv_semantic_s_h_path"]), "arm config mismatch")
    events, ladder = bg.load(root, phase2=True)
    loads, metrics = load_metrics(events), ladder_metrics(ladder)
    deltas = list(contrasts(metrics))
    gate.save(root, "load.csv", list(loads.values()))
    gate.save(root, "ladder.csv", list(metrics.values()))
    gate.save(root, "paired.csv", deltas)
    lines = ["Pair 1 B/E | matched prompts, prefixes, budgets and PROD shadows | cumulative NMSE, 5 layers",
             "E-B x 1e6 (negative favors E) | AA AB BB BA | switched control interaction"]
    for r in deltas:
        if r["layer"] == "ALL5" and r["d"] in (-1, 0, 6):
            vals = " ".join(f"{r[k]*1e6:+9.2f}" for k in (*ORDERS, "switch", "control", "interaction"))
            lines.append(f"{r['d']:2} {r['metric']} {vals}")
    lines.append("36 layers | free opened new% d0mass% unfed orphan% eff->shadow top1%->shadow moved% cost/move"
                 " | 5 layers cumulative prefix merges Beta/tier")
    for f in (8, 14):
        for seq in range(8):
            x = loads[seq, f, "ALL36"]
            m = metrics[seq, f, "ALL5"]
            pct = 100 / x["tokens"]
            lines.append(f"{x['arm']} {x['order']} {f-8} {x['free_before']:4} {x['opened']:4} "
                         f"{x['new_mass']*pct:5.2f} {x['d0_mass']*pct:5.2f} {x['prefix_unfed']:4} {x['orphan']*pct:5.1f} "
                         f"{x['all_load_effective']:.2f}->{x['shadow_load_effective']:.2f} "
                         f"{100*x['all_load_top1']:.1f}->{100*x['shadow_load_top1']:.1f} "
                         f"{x['moved']*pct:.2f} {gate.fmt(x['extra_per_move'], 4)} "
                         f"| {m['beta_prefix_cumulative']}/{m['tier_prefix_cumulative']}")
    text = "\n".join(lines) + "\n"
    (root / "phase2_report.txt").write_text(text, encoding="utf-8")
    print(text, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--gpus", type=int, choices=(8,), default=8)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.cmd == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
