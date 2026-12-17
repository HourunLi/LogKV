"""Pair 1. Hold the last K24 slot closed on B inputs and compare with Phase 3 B and G."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import mean

import logkv_phase3 as phase3
from logkv_phase2 import FLUSH, LENGTH, ORDERS, SOURCES, arm_configs, bg, gate, p1, pair_inputs, require
from logkv_phase26 import METRICS


def worker(seq, root, prompts, model_args):
    os.environ.update(LOGKV_P1_PHASE2="1", LOGKV_P1_PHASE33="1")
    bg.worker(seq, root, prompts, model_args)


def fingerprint(row):
    return sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare(ref, root, tokenizer):
    """Validate the source before spawning. Keep just Pair 1 so report works offline."""
    require(not root.exists() and not root.is_relative_to(ref), "choose a new directory outside the Phase 3 input")
    old = p1.read(ref / "boundaries.json")
    require(old.get("phase") == 3 and old["eval_prefill_chunk"] == LENGTH, "expected Phase 3 32K reference")
    common = {k: old[k] for k in ("checkpoint_dir", "tokenizer_dir", "arch_name", "config_overrides",
                                  "eval_prefill_chunk")}
    cfg = arm_configs(old["config"], root / "winner.json")["B"]
    require(cfg["log_kv_B_prime"] == 370 and not cfg.get("log_kv_alpha_exact_tokens")
            and cfg.get("log_kv_seg_gap_max") is None and common["config_overrides"]["block_size"] == 33792,
            "expected unsegmented Phase 3 K24/P1024")
    prompts, _ = pair_inputs(old, tokenizer)
    events, prod, delayed = phase3.validate(ref)
    for s in range(4):
        for layer in p1.LAYERS:
            # Check both schedules and per-tier occupancy before paying for another forward.
            list(phase3.trajectory(events, prod, delayed, s, layer))
    hashes = [[e["assignment_sha256"] for e in events[l][:60]] for l in range(36)]
    root.mkdir(parents=True)
    p1.write(root / "winner.json", p1.read(ref / "winner.json"))
    p1.write(root / "reference.json", hashes)
    p1.write(root / "boundaries.json", dict(phase=3.3, reference=str(ref), gpus=4, config=cfg,
             flush_tokens=FLUSH, sequences=old["sequences"][:4],
             sources={k: old["sources"][k] for k in ("1A", "1B")}, **common))
    # B is replayed by the model. G is reused directly, with no extra G replica.
    checks = []
    with (root / "delayed.jsonl").open("x") as out:
        for key in sorted(prod):
            if key[0] < 4:
                print(json.dumps(delayed[key], allow_nan=False), file=out)
                checks.append([fingerprint(prod[key]), fingerprint(delayed[key])])
    p1.write(root / "phase3_checks.json", checks)
    return prompts[:4], dict(common, **cfg)


def collect(args):
    import torch
    import eval as ev

    ref, root = args.reference.resolve(), args.out.resolve()
    require(int(os.getenv("WORLD_SIZE", "1")) == 1 and int(os.getenv("RANK", "0")) == 0,
            "launch once without torchrun")
    require(torch.cuda.device_count() >= args.gpus, "need four visible GPUs")
    old = p1.read(ref / "boundaries.json")
    require(old.get("phase") == 3, "use the merged Phase 3 directory")
    require((Path(old["checkpoint_dir"]) / "lit_model.pth").is_file(), "original checkpoint unavailable")
    bg.clear_diagnostics()
    prompts, model_args = prepare(ref, root, ev.Tokenizer(old["tokenizer_dir"]))
    print(f"Pair 1 verified | {old['checkpoint_dir']} | B + held 23 | {' '.join(ORDERS)}", flush=True)
    torch.multiprocessing.spawn(worker, args=(root, prompts, model_args), nprocs=args.gpus)
    bg.merge_workers(root, phase33=True)


def validate(root, *, phase34b=False):
    events, prod, delayed = phase3.validate(root, phase33=not phase34b, phase34b=phase34b)
    held = phase3.policy_rows(root, prod, "held")
    checks = p1.read(root / "phase3_checks.json")
    require(len(checks) == len(prod), "incomplete Phase 3 checks")
    for key, (b, g) in zip(sorted(prod), checks):
        require(fingerprint(prod[key]) == b, f"B ladder differs from Phase 3 {key}")
        require(fingerprint(delayed[key]) == g, f"saved G differs from Phase 3 {key}")
        h = held[key]
        if key[3] < 8:
            require(h == delayed[key], f"H/G prefix mismatch {key}")
        require(h["active"] == 23 and h["counts"][23] == 0
                and all(h[n+"_by_cluster"][23] == 0 for n in SOURCES), f"H used slot 24 {key}")
    return events, prod, delayed, held


def paired(events, prod, delayed, held, seq, layer):
    g_rows = phase3.trajectory(events, prod, delayed, seq, layer)
    h_rows = phase3.trajectory(events, prod, held, seq, layer, held=True)
    for g, h in zip(g_rows, h_rows):
        row = {k: v for k, v in g.items() if not k.startswith("delta_") and k != "changed"}
        row.update({k: v for k, v in h.items() if k.startswith("H_")})
        row.update(G_changed=g["changed"], H_changed=h["changed"])
        for name in METRICS:
            if "B_"+name in row:
                for a, b in ("HB", "GH", "GB"):
                    row[a+"-"+b+"_"+name] = row[a+"_"+name] - row[b+"_"+name]
        yield row


def aggregate(rows):
    """Give each observed layer equal NMSE weight. Sum physical counts and raw SSE."""
    result = dict(layer="ALL5")
    for k in rows[0]:
        if k in ("pair", "order", "flush", "d"):
            result[k] = rows[0][k]
        elif k != "layer":
            op = mean if k.split("_", 1)[-1] in METRICS else sum
            result[k] = op(r[k] for r in rows)
    return result


def contrasts(rows, deltas=("H-B", "G-H", "G-B")):
    """AA/AB/BB/BA at one layer and snapshot. Positive gain means release helped."""
    aa, ab, bb, ba = rows
    for label, switches, controls in (("AB", [ab], [aa]), ("BA", [ba], [bb]),
                                      ("mean", [ab, ba], [aa, bb])):
        result = dict(layer=aa["layer"], d=aa["d"], order=label)
        for name in METRICS:
            for delta in deltas:
                key = delta+"_"+name
                w = mean(r[key] for r in switches)
                c = mean(r[key] for r in controls)
                result["W_"+key], result["C_"+key], result["M_"+key] = w, c, (w+c)/2
                if delta == "G-H":
                    result["switch_gain_"+name] = c-w
        yield result


def summary(by_key, means):
    def kv(row, key):
        return "/".join(f"{row[key+q]*1e6:+.1f}" for q in "kv")

    lines = ["Phase 3.3 | Pair 1 | B matched 36 layers, H=23 throughout, H/G prefix matched, equal buffer bytes",
             "Cumulative NMSE x1e6, K/V, 5 layers | G-H < 0 favors release | gain = (H-G)switch - (H-G)control",
             "f7 H-B = G-B | " + " ".join(f"{doc} {kv(by_key[s, 'ALL5', -1], 'H-B_total_')}"
                                         for s, doc in ((0, "A"), (2, "B"))),
             "d | G-H switch prefix suffix total | G-H control prefix suffix total | switch-specific total gain"]
    for r in means:
        parts = [" ".join(kv(r, p+"_G-H_"+unit+"_") for unit in ("prefix", "suffix", "total")) for p in ("W", "C")]
        lines.append(f"{r['d']} | {parts[0]} | {parts[1]} | {kv(r, 'switch_gain_total_')}")
    lines.append("d6 total K/V | H-B G-H G-B | G-H prefix suffix | G slot24 active/40 fed load%")
    for s, doc in enumerate(ORDERS):
        r = by_key[s, "ALL5", 6]
        deltas = " ".join(kv(r, key+"_total_") for key in ("H-B", "G-H", "G-B"))
        lines.append(f"{doc} {deltas} | {kv(r, 'G-H_prefix_')} {kv(r, 'G-H_suffix_')} | "
                     f"{r['G_active24']}/40 {r['G_fed24']} {100*r['G_load24']/r['tokens']:.2f}")
    for p, label in (("W", "switch"), ("C", "control"), ("M", "mixed")):
        lines.append(label + " " + " ".join(kv(means[-1], p+"_"+k+"_total_") for k in ("H-B", "G-H", "G-B")))
    lines.append("d6 H->G private, shared, cumulative prefix Beta, tier | bytes per arm")
    for s, doc in enumerate(ORDERS):
        r = by_key[s, "ALL5", 6]
        lines.append(f"{doc} {r['H_l0']+r['H_l1']}->{r['G_l0']+r['G_l1']} "
                     f"{r['H_shared']}->{r['G_shared']} {r['H_beta_prefix']}->{r['G_beta_prefix']} "
                     f"{r['H_tier_prefix']}->{r['G_tier_prefix']} | {r['B_cache_bytes']}")
    return "\n".join(lines) + "\n"


def report(root):
    data = validate(root)
    snapshots, by_key = [], {}
    for s in range(4):
        layers = [paired(*data, s, layer) for layer in p1.LAYERS]
        for rows in zip(*layers):
            for row in (*rows, aggregate(rows)):
                snapshots.append(row)
                by_key[s, row["layer"], row["d"]] = row
    comparisons = []
    for layer in (*p1.LAYERS, "ALL5"):
        for d in range(7):
            comparisons.extend(contrasts([by_key[s, layer, d] for s in range(4)]))
    means = [r for r in comparisons if r["layer"] == "ALL5" and r["order"] == "mean"]
    text = summary(by_key, means)
    gate.save(root, "phase33_paired.csv", snapshots)
    gate.save(root, "phase33_contrasts.csv", comparisons)
    (root / "phase33_report.txt").write_text(text, encoding="utf-8")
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
