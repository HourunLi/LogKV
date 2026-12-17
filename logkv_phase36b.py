"""B+ storage shadow on B assignments, with the saved J reference for the same pair."""
import argparse
import math
import os
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

import logkv_phase3 as phase3
import logkv_phase33 as phase33
import logkv_phase34b as shadow
import phase34a
import phase36a
from logkv_phase2 import ORDERS, SOURCES, arm_configs, bg, gate, p1, require
from logkv_phase26 import METRICS, WIDTH, occupancy

J_PHASE = {1: "3.4b", 2: 3.5}


def check_replay(folder, tables):
    for name, rows in zip(("lanes", "paired"), tables):
        shadow.check_csv(folder / f"phase36a_{name}.csv", rows, f"Phase 3.6a {name}")


def j_baseline(folder, data, pair, held=None):
    """Rebuild the old J results on the verified Phase 3 B/G records. No model or new J run."""
    full = (*data, held)
    split = phase3.policy_rows(folder, data[1], "split")
    lanes, _ = phase34a.replay_all(full)
    replay = {(ORDERS.index(r["order"]), r["layer"], r["g"], r["flush"]): r for r in lanes}
    for s in range(4):
        layers = [shadow.paired(full, split, replay, s, layer) for layer in p1.LAYERS]
        for rows in zip(*layers):
            for row in (*rows, phase33.aggregate(rows)):
                row["pair"] = pair
                yield row


def prepare(ref, j, replay, root, tokenizer, *, pair=2):
    require(not root.exists() and not any(root.is_relative_to(p) for p in (ref, j, replay)),
            "choose a new directory outside all inputs")
    all_data = phase3.validate(ref)
    prompts, model_args, meta, data = phase33.read_pair(ref, root, tokenizer, pair=pair, data=all_data)
    tables = phase36a.replay_all(*all_data[:2])
    check_replay(replay, tables)
    old = p1.read(j / "boundaries.json")
    origin = J_PHASE[pair]
    require(old.get("phase") == origin
            and all(old[k] == v for k, v in meta.items() if k not in ("config", "reference"))
            and arm_configs(old["config"], root / "winner.json")["B"] == meta["config"]
            and p1.read(j / "winner.json") == p1.read(ref / "winner.json")
            and p1.read(j / "reference.json") == [[e["assignment_sha256"] for e in data[0][l]] for l in range(36)],
            f"Phase {origin} Pair {pair} inputs differ from Phase 3")
    phase33.check_reference(j, data[1], data[2])
    # Pair 1's original paired table includes H. Verify it in full before dropping H from the B+ report.
    held = None
    if pair == 1:
        require(sha256((j / "held.jsonl").read_bytes()).hexdigest() == old["held_sha256"],
                "changed Phase 3.4b H reference")
        held = phase33.held_rows(j, data[1], data[2])
    paired_csv = "phase34b_paired.csv" if pair == 1 else "phase35_paired.csv"
    # The original 3.4b writer put G_changed after the H columns. Compare every value by name.
    shadow.check_csv(j / paired_csv, list(j_baseline(j, data, pair, held)), f"Phase {origin} paired",
                     allow_reordered=pair == 1)
    digest = sha256((j / "split.jsonl").read_bytes()).hexdigest()
    phase33.save_pair(root, dict(meta, phase=bg.BPLUS_PHASE[pair], j=str(j), replay=str(replay), j_sha256=digest), data)
    shutil.copyfile(j / "split.jsonl", root / "split.jsonl")
    for name, rows in zip(("lanes", "paired"), tables):
        gate.save(root, f"phase36a_{name}.csv", [r for r in rows if r["pair"] == pair])
    print(f"Pair {pair} | Phase 3 B/G, Phase {origin} J and both Phase 3.6a CSVs verified | B and B+ | "
          + " ".join(ORDERS), flush=True)
    return prompts, model_args


def worker(seq, root, prompts, model_args, pair):
    os.environ.update(LOGKV_P1_PHASE2="1", LOGKV_P1_PHASE36B="1", LOGKV_P1_BP_PAIR=str(pair))
    bg.worker(seq, root, prompts, model_args)


def collect(args, pair):
    import torch
    import eval as ev

    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need four visible GPUs")
    ref, root = args.reference.resolve(), args.out.resolve()
    old = p1.read(ref / "boundaries.json")
    require(old.get("phase") == 3, "expected the merged eight-sequence Phase 3 directory")
    require((Path(old["checkpoint_dir"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    bg.clear_diagnostics()
    prompts, model_args = prepare(ref, args.j.resolve(), args.replay.resolve(), root,
                                  ev.Tokenizer(old["tokenizer_dir"]), pair=pair)
    torch.multiprocessing.spawn(worker, args=(root, prompts, model_args, pair), nprocs=args.gpus)
    bg.merge_workers(root, phase36b=True)


def check_group(events, prod, bp, replay, s, layer, g):
    hist = [0]*24
    beta = incoming = tier = touches = 0
    for f, event in enumerate(events[layer][15*s:15*(s+1)]):
        key = s, layer, g, f
        b, r, ref = prod[key], bp[key], replay[key]
        x = r["cohort"]
        require(r["assignment_sha256"] == event["assignment_sha256"]
                and r["counts"] == event["loads"][g]["counts"], f"B+ routing mismatch {key}")
        hist = [a+n for a, n in zip(hist, r["counts"])]
        physical = hist.copy()
        physical[ref["owner"]] -= ref["sent"]
        beta += x["beta_rows"]
        incoming += x["tier_in"]
        tier += sum(r["merges"]["tier"])
        touches += x["early_merges"]
        require(all(x[k] == ref[k] for k in ("owner", "direct", "sent"))
                and r["width"] == WIDTH and r["physical"] == [list(occupancy(n)[:2]) for n in physical]
                and r["levels"] == [ref["BP_l0"], ref["BP_l1"]] and r["private"] == ref["BP_private"]
                and r["shared"] == ref["BP_shared"] and beta == ref["BP_beta_rows"]
                and incoming == ref["BP_tier_in"] and tier == ref["BP_tier_merges"]
                and r["private"]+r["shared"]-b["private"]-b["shared"] == ref["gain"],
                f"B+ differs from Phase 3.6a {key}")
        require(0 <= x["early_merges"] <= sum(r["merges"]["tier"])
                and 0 <= x["B_single"] <= x["sent"] and 0 <= x["BP_single"] <= x["sent"]
                and x["sent"]-x["BP_single"] <= 2*touches
                and (touches == 0) == (x["sent"] == x["BP_single"]), f"invalid direct cohort {key}")
        for name in SOURCES:
            require(math.isclose(sum(r[name+"_by_cluster"]), r[name], abs_tol=1e-8),
                    f"B+ member SSE mismatch {key} {name}")
        for q in "kv":
            require(0 <= x["early_"+q+"_energy"] <= r["prefix_"+q+"_energy"]+r["suffix_"+q+"_energy"]+1e-8
                    and 0 <= x[f"B_early_{q}_sse"] <= b[q+"_realized"]+1e-8
                    and 0 <= x[f"BP_merged_{q}_sse"] <= x[f"BP_early_{q}_sse"] <= r[q+"_realized"]+1e-8
                    and (touches or x[f"BP_merged_{q}_sse"] == 0), f"invalid early {q} SSE {key}")


def paired(data, bp, replay, baseline):
    events, prod, _ = data
    for s in range(4):
        for layer in p1.LAYERS:
            for g in range(8):
                check_group(events, prod, bp, replay, s, layer, g)
    cumulative = {}
    layers = []
    for base in baseline:
        layer, f = base["layer"], base["flush"]
        if layer == "ALL5":
            avg = phase33.aggregate(layers)
            for q in "kv":
                name = "BP-B_early_"+q+"_contribution"
                avg[name] = mean(r[name] for r in layers)
            layers = []
            yield avg
            continue
        s = ORDERS.index(base["order"])
        rows = [bp[s, layer, g, f] for g in range(8)]
        row = {k: v for k, v in base.items() if not k.startswith(("G_", "G-B_", "J-G_")) and k != "gain"}
        counts = cumulative.setdefault((s, layer), Counter())
        for r in rows:
            x = r["cohort"]
            for k in ("beta_rows", "tier_in", "early_merges"):
                counts["BP_"+k] += x[k]
            for k, values in r["merges"].items():
                counts["BP_"+k] += sum(values)
        row.update(counts)
        for k in rows[0]["cohort"]:
            if k not in ("owner", "direct", "beta_rows", "tier_in", "early_merges"):
                row[k] = sum(r["cohort"][k] for r in rows)
        row.update(BP_cache_bytes=rows[0]["cache_bytes"], BP_l0=sum(r["levels"][0] for r in rows),
                   BP_l1=sum(r["levels"][1] for r in rows), BP_shared=sum(r["shared"] for r in rows),
                   BP_copies=sum(r["copies"] for r in rows),
                   BP_gain=sum(replay[s, layer, g, f]["gain"] for g in range(8)))
        for name in METRICS:
            if "B_"+name not in row:
                continue
            parts = ("prefix_"+name[-1], "suffix_"+name[-1]) if name.startswith("total") else (name,)
            sse = sum(r[k] for r in rows for k in parts)
            row["BP_"+name+"_sse"] = sse
            row["BP_"+name] = sse / row["B_"+name+"_energy"]
            for arm in ("B", "J"):
                row["BP-"+arm+"_"+name] = row["BP_"+name] - row[arm+"_"+name]
        for q in "kv":
            # Same denominator as total NMSE, so the remaining contribution is additive.
            row["BP-B_early_"+q+"_contribution"] = (
                row[f"BP_early_{q}_sse"]-row[f"B_early_{q}_sse"]) / row[f"B_total_{q}_energy"]
        layers.append(row)
        yield row


def passes(row):
    return all(row["W_BP-B_total_"+q] < 0 and row["M_BP-B_total_"+q] <= 0 for q in "kv")


def summary(by_key, means, pair):
    def kv(r, prefix, suffix=""):
        return "/".join(f"{r[prefix+q+suffix]*1e6:+.1f}" for q in "kv")

    lines = [f"Phase {bg.BPLUS_PHASE[pair]} | Pair {pair} | B matched 36 layers | "
             f"B+ matched 3.6a, J from {J_PHASE[pair]} | equal buffer bytes",
             "Cumulative NMSE delta x1e6 K/V on B inputs, 5 layers, negative favors B+",
             "f7 prefix B+-B B+-J | " + " | ".join(
                 doc+" "+" ".join(kv(by_key[order, "ALL5", -1], arm+"_total_") for arm in ("BP-B", "BP-J"))
                 for doc, order in (("A", "AA"), ("B", "BB"))),
             "d | B+-B switch prefix suffix total | control total | mixed total"]
    for r in means:
        w = " ".join(kv(r, "W_BP-B_"+part+"_") for part in ("prefix", "suffix", "total"))
        lines.append(f"{r['d']} | {w} | {kv(r, 'C_BP-B_total_')} | {kv(r, 'M_BP-B_total_')}")
    lines.append("d6 | J-B B+-B B+-J total | B+-B prefix suffix | gain rows | prefix Beta/tier B->B+ | bytes/arm")
    for doc in ORDERS:
        r = by_key[doc, "ALL5", 6]
        net = " ".join(kv(r, arm+"_total_") for arm in ("J-B", "BP-B", "BP-J"))
        merges = "->".join(f"{r[a+'_beta_prefix']}/{r[a+'_tier_prefix']}" for a in ("B", "BP"))
        lines.append(f"{doc} | {net} | {kv(r, 'BP-B_prefix_')} {kv(r, 'BP-B_suffix_')} | "
                     f"{r['BP_gain']:+d} | {merges} | {r['BP_cache_bytes']}")
    for key, label in (("W", "switch"), ("C", "control"), ("M", "mixed")):
        lines.append(label+" | "+" ".join(kv(means[-1], key+"_"+arm+"_total_") for arm in ("J-B", "BP-B", "BP-J")))
    lines.append("d6 | first members sent | singleton B->B+ (%) | B+ tier merges touching them | "
                 "B+-B contribution to total NMSE x1e6: early / rest")
    for doc in ORDERS:
        r = by_key[doc, "ALL5", 6]
        single = "->".join(f"{r[a+'_single']}({100*r[a+'_single']/r['sent']:.1f}%)" for a in ("B", "BP"))
        rest = "/".join(f"{(r['BP-B_total_'+q]-r['BP-B_early_'+q+'_contribution'])*1e6:+.1f}" for q in "kv")
        lines.append(f"{doc} | {r['sent']} | {single} | {r['BP_early_merges']} | "
                     f"{kv(r, 'BP-B_early_', '_contribution')} {rest}")
    verdict = "PASS" if passes(means[-1]) else "FAIL"
    lines.append(f"Pair {pair} d6 B+-B, both switch < 0 and both mixed <= 0 | {verdict}")
    return "\n".join(lines)+"\n"


def report(root, *, pair=2):
    data = phase3.validate(root, bplus_pair=pair)
    phase33.check_reference(root, data[1], data[2])
    require(sha256((root / "split.jsonl").read_bytes()).hexdigest() == p1.read(root / "boundaries.json")["j_sha256"],
            f"changed Phase {J_PHASE[pair]} J reference")
    tables = phase36a.replay_all(*data[:2], local_pair=pair)
    check_replay(root, tables)
    replay = {(ORDERS.index(r["order"]), r["layer"], r["g"], r["flush"]): r for r in tables[0]}
    bp = phase3.policy_rows(root, data[1], "bplus")
    by_key = {(r["order"], r["layer"], r["d"]): r for r in paired(data, bp, replay, j_baseline(root, data, pair))}
    contrasts = []
    for layer in (*p1.LAYERS, "ALL5"):
        for d in range(7):
            rows = [by_key[doc, layer, d] for doc in ORDERS]
            contrasts.extend(phase33.contrasts(rows, ("J-B", "BP-B", "BP-J")))
    text = summary(by_key, [r for r in contrasts if r["layer"] == "ALL5" and r["order"] == "mean"], pair)
    prefix = "phase37" if pair == 1 else "phase36b"
    gate.save(root, f"{prefix}_paired.csv", list(by_key.values()))
    gate.save(root, f"{prefix}_contrasts.csv", contrasts)
    (root / f"{prefix}_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def main(*, pair=2):
    parser = argparse.ArgumentParser(description=f"Phase {bg.BPLUS_PHASE[pair]} | Pair {pair} | {__doc__}")
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpus", type=int, choices=[4], default=4)
    run.add_argument("--reference", type=Path, required=True, help="Phase 3 merged logs")
    run.add_argument("--j", type=Path, required=True, help=f"Phase {J_PHASE[pair]} Pair {pair} directory")
    run.add_argument("--replay", type=Path, required=True, help="Phase 3.6a CSV directory")
    run.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args, pair)
    report(args.out, pair=pair)


if __name__ == "__main__":
    main()
