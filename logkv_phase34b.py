"""Pair 1. Measure the split J ladder on fixed B inputs against recorded B/G/H and Phase 3.4a."""
import argparse
import csv
import math
import os
import shutil
from hashlib import sha256
from pathlib import Path

import logkv_phase3 as phase3
import logkv_phase33 as phase33
import phase34a
from logkv_phase2 import ORDERS, SOURCES, arm_configs, bg, gate, p1, pair_prompts, require
from logkv_phase26 import METRICS, WIDTH, occupancy


def check_csv(path, rows, label, *, allow_reordered=False):
    """Verify all rows, including fields left blank before the boundary."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open(encoding="utf-8-sig", newline="") as fp:
        actual = csv.DictReader(fp)
        header = actual.fieldnames or []
        require(header == fields or (allow_reordered and sorted(header) == sorted(fields)),
                f"{label} column mismatch")
        for i, row in enumerate(rows):
            expected = {k: "" if row.get(k) is None else str(row[k]) for k in fields}
            require(expected == next(actual, None), f"{label} mismatch at row {i+2}")
        require(next(actual, None) is None, f"extra rows in {label}")


def check_replay(folder, data, prefix="phase34a"):
    """Require both supplied CSVs to match the complete replay, including all layer sums."""
    lanes, totals = phase34a.replay_all(data)
    for name, rows in (("lanes", lanes), ("paired", totals)):
        check_csv(folder / f"{prefix}_{name}.csv", rows, f"Phase 3.4a {name}")
    return {(ORDERS.index(r["order"]), r["layer"], r["g"], r["flush"]): r for r in lanes}


def prepare(ref, replay, root, tokenizer):
    require(not root.exists() and not any(root.is_relative_to(p) for p in (ref, replay)),
            "choose a new output directory outside the inputs")
    data = phase34a.reference(ref)
    check_replay(replay, data)
    old = p1.read(ref / "boundaries.json")
    prompts = pair_prompts(old, tokenizer, 1)
    cfg = arm_configs(old["config"], root / "winner.json")["B"]
    common = {k: old[k] for k in ("checkpoint_dir", "tokenizer_dir", "arch_name", "config_overrides",
                                  "eval_prefill_chunk")}
    root.mkdir(parents=True)
    for name in ("winner.json", "reference.json", "phase3_checks.json", "held.jsonl", "delayed.jsonl"):
        shutil.copyfile(ref / name, root / name)
    for name in ("phase34a_lanes.csv", "phase34a_paired.csv"):
        shutil.copyfile(replay / name, root / name)
    # Phase 3 checks cover B/G. Pin the additional H reference for offline report regeneration.
    p1.write(root / "boundaries.json", dict(old, phase="3.4b", config=cfg, reference=str(ref),
             replay=str(replay), held_sha256=sha256((ref / "held.jsonl").read_bytes()).hexdigest()))
    return prompts, dict(common, **cfg)


def worker(seq, root, prompts, model_args):
    os.environ.update(LOGKV_P1_PHASE2="1", LOGKV_P1_PHASE34B="1")
    bg.worker(seq, root, prompts, model_args)


def collect(args):
    import torch
    import eval as ev

    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need four visible GPUs")
    ref, replay, root = args.reference.resolve(), args.replay.resolve(), args.out.resolve()
    old = p1.read(ref / "boundaries.json")
    require(old.get("phase") == 3.3, "expected Phase 3.3 Pair 1 logs")
    require((Path(old["checkpoint_dir"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    bg.clear_diagnostics()
    prompts, model_args = prepare(ref, replay, root, ev.Tokenizer(old["tokenizer_dir"]))
    print(f"Phase 3.3 + both 3.4a CSVs verified | B + J | {' '.join(ORDERS)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(root, prompts, model_args), nprocs=args.gpus)
    bg.merge_workers(root, phase34b=True)


def check_group(delayed, split, replay, s, layer, group):
    hist = [0]*24
    moved = beta_rows = tier_in = tier_merges = 0
    for f in range(15):
        key = s, layer, group, f
        g, j, ref = delayed[key], split[key], replay[key]
        require(all(j[k] == g[k] for k in ("assignment_sha256", "counts", "opened", "active", "changed")),
                f"J routing differs from G {key}")
        step = j["split"]
        release = ref["release_f"]
        require(step["owner"] == (ref["owner"] if release is None or release == f else -1)
                and step["margin"] == (ref["move_margin"] if release == f else None)
                and step["moved"] == (ref["sealed"] if release == f else 0), f"J transfer mismatch {key}")
        moved += step["moved"]
        beta_rows += step["beta_rows"]
        tier_in += step["tier_in"]
        tier_merges += sum(j["merges"]["tier"])
        hist = [a+b for a, b in zip(hist, j["counts"])]
        physical = hist.copy()
        physical[ref["owner"]] -= ref["sealed"]
        if release is None:
            physical[-1] = ref["sealed"]
        require(j["width"] == WIDTH and j["physical"] == [list(occupancy(n)[:2]) for n in physical]
                and j["levels"] == [ref["J_l0"], ref["J_l1"]] and j["private"] == ref["J_private"]
                and j["shared"] == ref["J_shared"] and moved == ref["moved"]
                and beta_rows == ref["J_beta_rows"] and tier_in == ref["J_tier_in"]
                and tier_merges == ref["J_tier_merges"]
                and j["private"]+j["shared"]-g["private"]-g["shared"] == ref["gain"],
                f"J differs from Phase 3.4a {key}")
        for name in SOURCES:
            require(math.isclose(sum(j[name+"_by_cluster"]), j[name], abs_tol=1e-8),
                    f"J member SSE mismatch {key} {name}")


def paired(data, split, replay, s, layer):
    for g in range(8):
        check_group(data[2], split, replay, s, layer, g)
    cumulative = dict(moved=0, beta_rows=0, tier_in=0, beta=0, tier=0, beta_prefix=0, tier_prefix=0)
    for f, base in enumerate(phase33.paired(*data, s, layer)):
        rows = [split[s, layer, g, f] for g in range(8)]
        for row in rows:
            for k in cumulative:
                cumulative[k] += row["split"][k] if k in row["split"] else sum(row["merges"][k])
        base.update({"J_"+k: v for k, v in cumulative.items()})
        base.update(J_cache_bytes=rows[0]["cache_bytes"], J_l0=sum(r["levels"][0] for r in rows),
                    J_l1=sum(r["levels"][1] for r in rows), J_shared=sum(r["shared"] for r in rows),
                    J_copies=sum(r["copies"] for r in rows), gain=sum(replay[s, layer, g, f]["gain"] for g in range(8)))
        for name in METRICS:
            if "B_"+name not in base:
                continue
            parts = ("prefix_"+name[-1], "suffix_"+name[-1]) if name.startswith("total") else (name,)
            sse = sum(r[k] for r in rows for k in parts)
            base["J_"+name+"_sse"] = sse
            base["J_"+name] = sse / base["B_"+name+"_energy"]
            for arm in ("G", "B"):
                base["J-"+arm+"_"+name] = base["J_"+name] - base[arm+"_"+name]
        yield base


def passes(row):
    return all(row["W_J-B_total_"+q] < 0 and row["M_J-B_total_"+q] <= 0 for q in "kv")


def summary(by_key, means, pair=1):
    def kv(r, prefix):
        return "/".join(f"{r[prefix+q]*1e6:+.1f}" for q in "kv")

    phase = "3.4b" if pair == 1 else "3.5"
    lines = [f"Phase {phase} | Pair {pair} | B matched 36 layers | J matched G routing and 3.4a counts on 5 layers",
             "Cumulative NMSE delta x1e6 K/V on B inputs, negative favors J",
             "f7 prefix J-G J-B | " + " | ".join(
                 f"{doc} " + " ".join(kv(by_key[s, 'ALL5', -1], a+"_total_") for a in ("J-G", "J-B"))
                 for s, doc in ((0, "A"), (2, "B"))),
             "d | J-G switch prefix suffix total | J-B switch control mixed total"]
    for r in means:
        switch = " ".join(kv(r, "W_J-G_"+part+"_") for part in ("prefix", "suffix", "total"))
        net = " ".join(kv(r, p+"_J-B_total_") for p in ("W", "C", "M"))
        lines.append(f"{r['d']} | {switch} | {net}")
    lines.append("d6 | G-B J-G J-B total | J-G prefix suffix | gain rows | prefix Beta/tier G->J | bytes/arm")
    for s, doc in enumerate(ORDERS):
        r = by_key[s, "ALL5", 6]
        deltas = " ".join(kv(r, key+"_total_") for key in ("G-B", "J-G", "J-B"))
        merges = "->".join(f"{r[a+'_beta_prefix']}/{r[a+'_tier_prefix']}" for a in ("G", "J"))
        lines.append(f"{doc} | {deltas} | {kv(r, 'J-G_prefix_')} {kv(r, 'J-G_suffix_')} | "
                     f"{r['gain']:+d} | {merges} | {r['J_cache_bytes']}")
    if pair == 2:
        lines.append("d6 K/V | G-B J-G J-B total")
        for key, label in (("W", "switch"), ("C", "control"), ("M", "mixed")):
            lines.append(label + " | " + " ".join(kv(means[-1], key+"_"+arm+"_total_")
                                                  for arm in ("G-B", "J-G", "J-B")))
    verdict = "PASS" if passes(means[-1]) else "FAIL"
    lines.append(f"Pair {pair} d6 J-B, both switch < 0 and both mixed <= 0 | {verdict}")
    return "\n".join(lines)+"\n"


def report(root):
    meta = p1.read(root / "boundaries.json")
    require(meta.get("phase") == "3.4b" and sha256((root / "held.jsonl").read_bytes()).hexdigest()
            == meta["held_sha256"], "wrong phase or changed H reference")
    data = phase33.validate(root, phase34b=True)
    replay = check_replay(root, data)
    write_report(root, data, replay, pair=1)


def write_report(root, data, replay, pair):
    prefix = "phase34b" if pair == 1 else "phase35"
    deltas = ("G-B", "J-G", "J-B")
    if data[3] is not None:
        deltas = ("H-B", "G-H", *deltas)
    split = phase3.policy_rows(root, data[1], "split")
    by_key, contrasts = {}, []
    for s in range(4):
        layers = [paired(data, split, replay, s, layer) for layer in p1.LAYERS]
        for rows in zip(*layers):
            for row in (*rows, phase33.aggregate(rows)):
                row["pair"] = pair
                by_key[s, row["layer"], row["d"]] = row
    for layer in (*p1.LAYERS, "ALL5"):
        for d in range(7):
            rows = [by_key[s, layer, d] for s in range(4)]
            contrasts.extend(phase33.contrasts(rows, deltas))
    text = summary(by_key, [r for r in contrasts if r["layer"] == "ALL5" and r["order"] == "mean"], pair)
    gate.save(root, f"{prefix}_paired.csv", list(by_key.values()))
    gate.save(root, f"{prefix}_contrasts.csv", contrasts)
    (root / f"{prefix}_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gpus", type=int, choices=[4], default=4)
    run.add_argument("--reference", type=Path, required=True, help="Phase 3.3 merged logs")
    run.add_argument("--replay", type=Path, required=True, help="Phase 3.4a CSV directory")
    run.add_argument("--out", type=Path, required=True)
    sub.add_parser("report").add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        collect(args)
    report(args.out)


if __name__ == "__main__":
    main()
