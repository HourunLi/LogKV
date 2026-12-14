"""K24 P1 controlled GPU experiments. Run from the Ulysses root.

python logkv_p1.py calibrate                 # reuse the original OFF smoke (exploratory)
python logkv_p1.py run --plan
python logkv_p1.py run --fresh --with-timing  # hashed calibration, A/B/C/D, PROD and separate timing
python logkv_p1.py run --table PATH --timing-only   # separate prefill pass without probes
python logkv_p1.py report RUN_DIR
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median, mean
import struct
import tempfile

import logkv_8k_smoke as smoke
from logkv_8k_smoke import require

LAYERS = [0, 8, 16, 24, 32]
OUT = Path("out/logkv_p1")
DEFAULT = OUT / "winner.json"


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def records(folder, name):
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines() if line.strip()]


def fp32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def validate(scales, layers=36, groups=8):
    require(len(scales) == layers and all(len(row) == groups for row in scales), "wrong s_h shape")
    require(all(0 < fp32(v) < math.inf for row in scales for v in row), "invalid FP32 scale")


def quartile(xs, q):
    data = sorted(xs)
    i, frac = divmod((len(data) - 1) * q, 1)
    return (1 - frac) * data[int(i)] + frac * data[math.ceil((len(data) - 1) * q)]


def estimate(rows, flushes, layers=36, groups=8):
    """Equal weight per warm flush. Never pool cold distances or substitute NN."""
    require(len(flushes) == 2 and min(flushes) >= 2, "need two complete warm sequences")
    grid = {
        (l, g, s, f)
        for l in range(layers)
        for g in range(groups)
        for s, n in enumerate(flushes)
        for f in range(n)
    }
    require(set(rows) == grid, "incomplete calibration grid")
    scales = [[0.0] * groups for _ in range(layers)]
    warm, cold, stats = defaultdict(list), [], []
    for (l, g, s, f), r in sorted(rows.items()):
        require(
            r["K_max"] == 24
            and r["n_tokens"] > 0
            and r["cold_start"] == (f == 0)
            and (r["active_before"] == 0) == (f == 0),
            "inconsistent lane",
        )
        if f == 0:
            cover = r["seed_cover"]
            require(
                len(cover) + 1 == r["seeds_opened"] == min(24, r["n_tokens"])
                and all(math.isfinite(x) and x >= 0 for x in cover),
                "bad cold FPS trajectory",
            )
            cold.append((l, g, cover))
        else:
            require(math.isfinite(r["s_winner_p50"]) and r["s_winner_p50"] >= 0, "bad winner median")
            warm[l, g].append(r)
    for (l, g), group in warm.items():
        xs = [r["s_winner_p50"] for r in group]
        scales[l][g] = fp32(median(xs))
        within = [r["s_winner_p75"] - r["s_winner_p25"] for r in group if "s_winner_p75" in r]
        stats.append(
            dict(
                layer=l,
                g=g,
                warm=len(xs),
                median=median(xs),
                across_iqr=quartile(xs, 0.75) - quartile(xs, 0.25),
                median_within_iqr=median(within) if len(within) == len(xs) else None,
            )
        )
    validate(scales, layers, groups)
    sweep = {}
    for lam in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        opened = [1 + sum(x > fp32(scales[l][g] * lam) for x in trace) for l, g, trace in cold]
        sweep[str(lam)] = dict(mean_opened=mean(opened), full_frac=opened.count(24) / len(opened))
    return dict(s_h=scales, spread=stats, first_flush_only=sweep)


def calibrate(folder, dest):
    info = read(folder / "summary.json")
    require(
        info["status"] == "PASS" and info["mode"] == "gpu" and not info["seed_stop"],
        "expected passing baseline GPU smoke without seed-stop",
    )
    rows = smoke.table(folder / "stage1", "routing_diag")
    require(all(not r["seed_stop"] and r["r2"] == 1.0 for r in rows.values()), "expected unit baseline")
    result = estimate(rows, info["flushes"])
    hashes = fingerprints(folder) if (folder / "prompts.jsonl").exists() else []
    result.update(source=str(folder.resolve()), calibration_hashes=hashes, exploratory=not hashes)
    write(dest, result)
    print("Calibration", dest, "exploratory =", not hashes, "cold only", result["first_flush_only"])
    return result


def fingerprints(folder):
    rows = records(folder, "prompts")
    require(
        len(rows) == 2 and all(len(r["sha256"]) == 64 and r["tokens"] > 0 for r in rows),
        "expected two token hashes",
    )
    return [r["sha256"] for r in rows]


def ladder(folder, grid):
    final, seen = {}, set()
    for r in records(folder, "shadow"):
        k = tuple(r[f] for f in ("layer", "g", "seq", "flush"))
        require(
            k in grid and k not in seen and r["match"] and r["mass"] == grid[k],
            f"bad shadow coverage or mass at {k}",
        )
        seen.add(k)
        if k[:-1] not in final or r["flush"] > final[k[:-1]]["flush"]:
            final[k[:-1]] = r
    require(seen == set(grid), "missing shadow rows")
    pooled = {}
    for label, cond in [("all", lambda l: True), ("L0", lambda l: l == 0), ("ex_L0", lambda l: l != 0)]:
        subset = [r for r in final.values() if cond(r["layer"])]
        pooled[label] = {
            name: sum(r[name] for r in subset)
            for name in ("mass", "k_ideal", "k_realized", "k_surplus", "v_ideal", "v_realized", "v_surplus")
        }
    return dict(exact_flush_lanes=len(seen), pooled_final=pooled)


def arm_report(folder, arm, cfg):
    timing = records(folder, "timing")
    require(len(timing) == 2 and all(t["prefill_s"] > 0 for t in timing), "incomplete prefill times")
    result = dict(prefill_s=[t["prefill_s"] for t in timing])
    if cfg["timing_only"]:
        return result, []
    summary = read(folder / "summary.json")
    require(summary["status"] == "PASS" and summary["mirror_disagreements"] == 0, "nonexact routing")
    rows = smoke.table(folder / "stage1", "routing_diag")
    dual = smoke.table(folder / "stage2a", "dual_route", dual=True)
    dispatch = records(folder, "dispatch")
    batches = defaultdict(list)
    for event in dispatch:
        batches[event["layer"]].append(event)
    order = [(s, f) for s, n in enumerate(summary["flushes"]) for f in range(n)]
    require(
        set(batches) == set(range(36)) and all(len(v) == len(order) for v in batches.values()),
        "incomplete dispatch records",
    )
    growth, grid, hashes = defaultdict(list), {}, []
    direct, total = 0.0, 0
    context, utilization = defaultdict(list), defaultdict(list)
    for l in range(36):
        accumulated = Counter()
        for (s, f), e in zip(order, batches[l]):
            hashes.append((l, s, f, e["start"], e["valid"], e["assignment_sha256"]))
            require(e["valid"] > 0 and e["device"].startswith("cuda") and not e["interpreter"], "need CUDA")
            for g in range(8):
                k = l, g, s, f
                base = rows[k]
                require(
                    base["active_after"] == e["active_after"][0][g] and base["min_pos"] == e["start"],
                    f"commit vs diagnostic mismatch {k}",
                )
                require(base["historical"] == (arm in "CD"), "unexpected planner")
                scale = cfg["scales"][l][g] if arm != "A" else 1.0
                for key, mult in [("r2", cfg["attach"]), ("seed_r2", cfg["seed"])]:
                    require(
                        math.isclose(base[key], scale * (1 if arm == "A" else mult), rel_tol=1e-5),
                        f"wrong {key} at {k}",
                    )
                growth[f].append(base["active_after"])
                context[f].append(base["max_pos"] + 1)
                if l in LAYERS:
                    prod = dual[k + ("PROD",)]
                    require(prod["active"] == base["active_after"] > 0, f"mirror occupancy mismatch {k}")
                    utilization[f].append(prod["eff_clusters"] / prod["active"])
                if f:
                    total += base["n_tokens"]
                    direct += base["admission_rate"] * base["n_tokens"]
                accumulated[s, g] += base["n_tokens"]
                if l in LAYERS:
                    grid[k] = accumulated[s, g]
    fast = [e for e in dispatch if e["path"] == "novelty_fused"]
    require(all(e["free"] and not e["opened"] for e in fast), "invalid zero-open proof")
    result.update(
        growth=[
            dict(
                flush=f + 1,
                archived_through=median(context[f]),
                mean=mean(v),
                full=v.count(24) / len(v),
                observed_effective_fraction=mean(utilization[f]),
            )
            for f, v in sorted(growth.items())
        ],
        warm_direct=direct / total,
        paths=dict(Counter(e["path"] for e in dispatch)),
        free_fraction=sum(e["free"] for e in dispatch) / sum(e["lanes"] for e in dispatch),
        opened=sum(e["opened"] for e in dispatch),
        zero_with_free=sum(e["zero_with_free"] for e in dispatch),
        median_decision_ms=median(e["decision_ms"] for e in dispatch),
        median_ms_by_path={
            path: median(e["decision_ms"] for e in dispatch if e["path"] == path)
            for path in sorted({e["path"] for e in dispatch})
        },
        observed_zero_open=sum(e["layer"] in LAYERS for e in fast),
        observed_mixed=sum(e["layer"] in LAYERS and e["mixed"] for e in fast),
    )
    if cfg["shadow"]:
        result["prod"] = ladder(folder, grid)
    return result, hashes


def report(root):
    cfg = read(root / "run.json")
    prompts, assignments, reports, review = None, {}, {}, []
    for arm in cfg["arms"]:
        folder = root / arm
        current = fingerprints(folder)
        require(prompts is None or prompts == current, "prompt identity mismatch")
        require(not set(current).intersection(cfg["calibration_hashes"]), "calibration prompt reused")
        prompts = current
        reports[arm], assignments[arm] = arm_report(folder, arm, cfg)
    if not cfg["timing_only"] and "D" in reports:
        if "C" in reports:
            require(assignments["C"] == assignments["D"], "C/D assignment mismatch")
            require(reports["C"].get("prod") == reports["D"].get("prod"), "C/D ladder totals differ")
        else:
            review.append("C reference absent")
        if not reports["D"]["observed_zero_open"]:
            review.append("no partial-capacity CUDA fast path on observed layers")
        if not reports["D"]["observed_mixed"]:
            review.append("mixed-capacity zero-open dispatch not observed on probed layers")
    if not cfg["timing_only"] and not cfg["shadow"]:
        review.append("PROD ladder audit disabled")
    if not cfg["calibration_hashes"]:
        review.append("old calibration prompt hashes unavailable")
    out = dict(
        status="REVIEW" if review else "TIMING" if cfg["timing_only"] else "PASS",
        review=review,
        instrumented=not cfg["timing_only"],
        prompts=prompts,
        arms=reports,
    )
    if not cfg["timing_only"] and (root / "timing" / "report.json").exists():
        measured = read(root / "timing" / "report.json")
        require(measured["prompts"] == prompts, "timing prompt mismatch")
        out["prefill_s_without_probes"] = {arm: v["prefill_s"] for arm, v in measured["arms"].items()}
    write(root / "report.json", out)
    print(json.dumps(out, indent=2), "\nResults", root)
    return 2 if review else 0


def launch(folder, arm, args, table, task, shadow, timing):
    folder.mkdir()
    stop = arm in "CD"
    opts = dict(
        niah_benchmark=task,
        log_kv_semantic_seed_mode="historical_aware" if stop else "legacy",
        log_kv_semantic_novelty_dispatch=arm == "D",
        log_kv_cluster_lambda_rel=1.0,
    )
    if arm != "A":
        opts.update(
            log_kv_semantic_s_h_path=str(table.resolve()),
            log_kv_semantic_lambda_attach=args.attach,
            log_kv_semantic_lambda_seed=args.seed,
        )
    env = dict(
        LOGKV_P1_DIR=str(folder),
        LOGKV_P1_SHADOW_LAYERS=",".join(map(str, LAYERS)) if shadow else "",
        LOGKV_SMOKE_ATTACH_PROOF="",
        LOGKV_P1_TIMING_ONLY="1" if timing else "0",
    )
    smoke.gpu(folder, stop, LAYERS, args.plan, experiment=dict(config=opts, env=env, timing_only=timing))
    if not args.plan and not timing:
        info = smoke.check(folder, LAYERS, 8, stop, False)
        write(folder / "summary.json", dict(info, mode="gpu", seed_stop=stop))
        require(info["status"] == "PASS" and info["mirror_disagreements"] == 0, f"nonexact {folder}")


def run(args):
    require(0 < args.attach <= args.seed < math.inf, "need 0 < attach <= seed")
    require(len(set(args.arms)) == len(args.arms), "repeated arm")
    for key in list(os.environ):
        if any(key.startswith("LOGKV_" + p + "_") for p in smoke.PROBES):
            os.environ.pop(key)
    require(args.plan or os.getenv("TRITON_INTERPRET") != "1", "GPU run requires real Triton")
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="matrix_", dir=str(OUT.resolve())))
    print("Run directory", root, flush=True)
    table = root / "winner.json"
    shadow = not args.timing_only and not args.no_shadow
    if args.fresh:
        require(args.task != "niah_multikey_1", "use a separate evaluation task")
        launch(root / "calibration", "A", args, table, "niah_multikey_1", False, False)
        if not args.plan:
            calibrate(root / "calibration", table)
    elif not args.plan:
        write(table, read(args.table))
    if not args.plan:
        data = read(table)
        validate(data["s_h"])
        cfg = dict(
            arms=args.arms,
            task=args.task,
            scales=data["s_h"],
            attach=args.attach,
            seed=args.seed,
            timing_only=args.timing_only,
            shadow=shadow,
            calibration_hashes=data["calibration_hashes"],
        )
        write(root / "run.json", cfg)
    for arm in args.arms:
        launch(root / arm, arm, args, table, args.task, shadow, args.timing_only)
        if not args.plan:
            current = fingerprints(root / arm)
            require(not set(current).intersection(cfg["calibration_hashes"]), "calibration overlap")
            require(current == fingerprints(root / args.arms[0]), "A-D token hashes differ")
    if args.with_timing:
        timing = root / "timing"
        timing.mkdir()
        if not args.plan:
            write(timing / "run.json", dict(cfg, timing_only=True, shadow=False))
        for arm in args.arms:
            launch(timing / arm, arm, args, table, args.task, False, True)
            if not args.plan:
                require(fingerprints(timing / arm) == fingerprints(root / arm), "timing prompt mismatch")
        if not args.plan:
            report(timing)
    if not args.plan:
        return report(root)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("source", type=Path, nargs="?", default=Path("out/routing_smoke/k24_qcylfjhe"))
    c.add_argument("--out", type=Path, default=DEFAULT)
    r = sub.add_parser("run")
    r.add_argument("--arms", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    src = r.add_mutually_exclusive_group()
    src.add_argument(
        "--fresh", action="store_true", help="generate new hash-checked 8K baseline for calibration"
    )
    src.add_argument("--table", type=Path, default=DEFAULT)
    r.add_argument("--task", default="niah_single_2")
    r.add_argument("--attach", type=float, default=1.0)
    r.add_argument("--seed", type=float, default=3.5)
    r.add_argument("--plan", action="store_true")
    r.add_argument("--no-shadow", action="store_true")
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--timing-only", action="store_true")
    mode.add_argument(
        "--with-timing", action="store_true", help="rerun arms with all routing probes and shadow disabled"
    )
    sub.add_parser("report").add_argument("root", type=Path)
    args = p.parse_args()
    if args.mode == "calibrate":
        calibrate(args.source, args.out)
    elif args.mode == "report":
        return report(args.root)
    else:
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
