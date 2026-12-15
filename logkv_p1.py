"""K24 P1 controlled GPU experiments. Run from the Ulysses root.

python logkv_p1.py calibrate                 # reuse the original OFF smoke (exploratory)
python logkv_p1.py run --plan
python logkv_p1.py run --fresh --with-timing  # hashed calibration, A/B/C/D, PROD and separate timing
python logkv_p1.py run --table PATH --timing-only   # separate prefill pass without probes
python logkv_p1.py resume RUN_DIR --with-timing [--plan]
python logkv_p1.py resume RUN_DIR --redo-d --with-timing  # reuse A/B/C in a sibling matrix
python logkv_p1.py resume E_DIR --warm-seed 1.75  # paired C/D and per-flush comparison in a sibling
python logkv_p1.py diagnose RUN_DIR [--plan]  # separate D, same-state comparison only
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


def routing_review(summary, folder):
    """Only the independent reference may disagree. C/D commits must still match exactly."""
    probe = summary["probe"]
    diff = probe["total"] - probe["exact"]
    mirror = summary["mirror_disagreements"]
    require(
        summary["status"] == ("REVIEW" if diff else "PASS")
        and probe["verdict"] and probe["coverage_verified"] and probe["total"] > 0
        and probe["unexplained"] == 0 and 0 <= diff == probe["by_reason"]["nearest_tie"]
        and not any(n for reason, n in probe["by_reason"].items() if reason != "nearest_tie"),
        f"failed routing check or non-tie disagreement in {folder}, see equivalence.txt",
    )
    if diff or mirror:
        return f"{folder.name}: nearest_tie={diff}/{probe['total']}, mirror_disagreements={mirror}"


def arm_report(folder, arm, cfg):
    timing = records(folder, "timing")
    require(len(timing) == 2 and all(t["prefill_s"] > 0 for t in timing), "incomplete prefill times")
    result = dict(prefill_s=[t["prefill_s"] for t in timing])
    if cfg["timing_only"]:
        return result, []
    summary = read(folder / "summary.json")
    note = routing_review(summary, folder)
    if note:
        result.update(routing_review=note, probe=summary["probe"],
                      mirror_disagreements=summary["mirror_disagreements"])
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
                seed = cfg["seed"]
                if arm in "CD" and cfg.get("warm_seed") is not None and base["active_before"] > 0:
                    seed = cfg["warm_seed"]
                for key, mult in [("r2", cfg["attach"]), ("seed_r2", seed)]:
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
    fast = [e for e in dispatch if e["path"] in ("torch_no_fps", "novelty_fused")]
    if (cfg.get("reuse_abc") or cfg.get("warm_seed") is not None) and arm == "D":
        require(all(e["path"] != "novelty_fused" for e in fast), "unexpected legacy fused D")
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


def collect(root, cfg, *, table=None, plan=False, prompts=None):
    """Validate each group before moving on. Without a table this is a read-only report pass."""
    assignments, reports, review = {}, {}, []
    for arm in cfg["arms"]:
        folder = root / arm
        if cfg.get("reuse_abc") and not cfg["timing_only"] and arm != "D":
            folder = Path(cfg["reuse_abc"]) / arm
            require(folder.is_dir(), f"missing original diagnostic {folder}")
        if table is not None:
            if not folder.exists():
                print("Would run" if plan else "Run", folder, flush=True)
                if plan:
                    continue
                launch(folder, arm, cfg, table)
            else:
                print("Reuse", folder, flush=True)
                if cfg["timing_only"]:
                    require((folder / "eval.log").read_text().rstrip().endswith("Eval-only job finished."),
                            f"incomplete timing run in {folder}")
                else:
                    require((folder / "summary.json").is_file(), f"incomplete diagnostic run in {folder}")
        current = fingerprints(folder)
        require(prompts is None or prompts == current, "prompt identity mismatch")
        require(not set(current).intersection(cfg["calibration_hashes"]), "calibration prompt reused")
        prompts = current
        reports[arm], assignments[arm] = arm_report(folder, arm, cfg)
        if "routing_review" in reports[arm]:
            review.append(reports[arm]["routing_review"])
            print("REVIEW", review[-1], flush=True)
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
    return dict(
        status="REVIEW" if review else "TIMING" if cfg["timing_only"] else "PASS",
        review=review,
        instrumented=not cfg["timing_only"],
        prompts=prompts,
        arms=reports,
    )


def save_report(root, out):
    if out["instrumented"] and (root / "timing" / "report.json").exists():
        measured = read(root / "timing" / "report.json")
        require(measured["prompts"] == out["prompts"], "timing prompt mismatch")
        require(measured["arms"].keys() == out["arms"].keys(), "timing arms mismatch")
        out["prefill_s_without_probes"] = {arm: v["prefill_s"] for arm, v in measured["arms"].items()}
    write(root / "report.json", out)
    print(json.dumps(out, indent=2), "\nResults", root)
    if "comparison" in out:
        d = out["arms"]["D"]
        print("F", out["status"], out["review"], "C/D assignments and PROD: PASS")
        print("F D paths", d["paths"], "opened", d["opened"], "active", [round(x["mean"], 4) for x in d["growth"]])
        print("Cumulative SSE (D), delta = F - E")
        print("layer flush mass active_E active_F  K_E K_F K_delta K_change  V_E V_F V_delta V_change")
        for row in out["comparison"]["rows"]:
            values = []
            for metric in ("k_realized", "v_realized"):
                m = row[metric]
                pct = m["change_pct"]
                values.extend([f"{m['E']:.2f}", f"{m['F']:.2f}", f"{m['delta']:+.2f}",
                               f"{pct:+.2f}%" if pct is not None else "n/a"])
            print(row["layer"], row["flush"], row["mass"],
                  f"{row['active_E']:.2f}", f"{row['active_F']:.2f}", *values)
    return 2 if out["review"] else 0


def report(root):
    cfg = read(root / "run.json")
    out = collect(root, cfg)
    if "compare_to" in cfg and not cfg["timing_only"]:
        out["comparison"] = compare_ladders(root, paired_reference(cfg), out)
    return save_report(root, out)


def launch(folder, arm, cfg, table, *, plan=False, compare_layers=()):
    folder.mkdir()
    timing = cfg["timing_only"]
    stop = arm in "CD"
    opts = dict(
        niah_benchmark=cfg["task"],
        log_kv_semantic_seed_mode="historical_aware" if stop else "legacy",
        log_kv_semantic_novelty_dispatch=arm == "D",
        log_kv_cluster_lambda_rel=1.0,
    )
    if arm != "A":
        opts.update(
            log_kv_semantic_s_h_path=str(table.resolve()),
            log_kv_semantic_lambda_attach=cfg["attach"],
            log_kv_semantic_lambda_seed=cfg["seed"],
        )
    if stop and cfg.get("warm_seed") is not None:
        opts["log_kv_semantic_lambda_seed_warm"] = cfg["warm_seed"]
    env = dict(
        LOGKV_P1_DIR=str(folder),
        LOGKV_P1_COMPARE_LAYERS=",".join(map(str, compare_layers)),
        LOGKV_P1_SHADOW_LAYERS=",".join(map(str, LAYERS)) if cfg["shadow"] else "",
        LOGKV_SMOKE_ATTACH_PROOF="",
        LOGKV_P1_TIMING_ONLY="1" if timing else "0",
    )
    smoke.gpu(folder, stop, LAYERS, plan, experiment=dict(config=opts, env=env, timing_only=timing))
    if not plan and not timing:
        info = smoke.check(folder, LAYERS, 8, stop, False)
        write(folder / "summary.json", dict(info, mode="gpu", seed_stop=stop))
        if folder.name == "calibration":
            require(info["status"] == "PASS" and info["mirror_disagreements"] == 0, f"nonexact {folder}")


def execute(root, cfg, with_timing, *, plan=False):
    table = root / "winner.json"
    timing = root / "timing"
    timing_cfg = dict(cfg, timing_only=True, shadow=False)
    if with_timing and timing.exists():
        require(read(timing / "run.json") == timing_cfg, "timing configuration mismatch")
    # Verify the entire diagnostic pair before spending any GPU time on timing.
    baseline = paired_reference(cfg) if "compare_to" in cfg else None
    out = collect(root, cfg, table=table, plan=plan, prompts=baseline[1]["prompts"] if baseline else None)
    if baseline and not plan:
        out["comparison"] = compare_ladders(root, baseline, out)
    if with_timing:
        if not plan and not timing.exists():
            write(timing / "run.json", timing_cfg)
        measured = collect(timing, timing_cfg, table=table, plan=plan, prompts=out["prompts"])
        if not plan:
            save_report(timing, measured)
    if not plan:
        return save_report(root, out)


def restore_checkpoint(root):
    # Legacy run.json did not save the resolved checkpoint. Pin eval.py's actual
    # weights directory so that a newly exported step cannot change the comparison.
    paths = set()
    for log in [*root.glob("*/eval.log"), *root.glob("timing/*/eval.log")]:
        with log.open() as stream:
            for line in stream:
                if line.startswith("Checkpoint weights: "):
                    paths.add(Path(line.split(": ", 1)[1].strip()).parent.resolve())
                    break
                if "检测到分段 checkpoint，自动选择最新: " in line:
                    paths.add(Path(line.split("自动选择最新: ", 1)[1].strip()).resolve())
                    break
    require(len(paths) <= 1, f"inconsistent saved checkpoints: {paths}")
    if paths:
        checkpoint = paths.pop()
        explicit = os.getenv("EVAL_CHECKPOINT_DIR")
        if explicit:
            selected = Path(explicit).resolve()
            parent = checkpoint.name.startswith("step_") and selected == checkpoint.parent
            require(selected == checkpoint or parent, f"expected checkpoint {checkpoint}")
        os.environ["EVAL_CHECKPOINT_DIR"] = str(checkpoint)
        print("Reuse checkpoint", checkpoint)
    else:
        print("No resolved checkpoint in logs. Verify EVAL_CHECKPOINT_DIR matches the original run.")


def saved_config(root):
    cfg = read(root / "run.json")
    data = read(root / "winner.json")
    validate(data["s_h"])
    require(cfg["scales"] == data["s_h"] and cfg["calibration_hashes"] == data["calibration_hashes"],
            "winner.json does not match run.json")
    arms = cfg["arms"]
    require(arms and len(set(arms)) == len(arms) and set(arms) <= set("ABCD"), "invalid saved arms")
    require(0 < cfg["attach"] <= cfg["seed"] < math.inf, "invalid saved thresholds")
    if cfg.get("warm_seed") is not None:
        require(cfg["attach"] <= cfg["warm_seed"] < math.inf, "invalid saved warm seed")
    require(not cfg["timing_only"], "resume the diagnostic matrix, not its timing subdirectory")
    if "D" in arms:
        require("C" in arms and cfg["shadow"], "resuming D requires C and the PROD audit")
    calibration = root / "calibration"
    if calibration.exists():
        require(fingerprints(calibration) == cfg["calibration_hashes"], "calibration prompt mismatch")
    restore_checkpoint(root)
    return cfg


def paired_reference(cfg):
    source = Path(cfg["compare_to"])
    original = saved_config(source)
    require(cfg == dict(original, warm_seed=cfg["warm_seed"], compare_to=str(source)),
            "reference configuration changed")
    return source, collect(source, original)


def compare_ladders(root, baseline, out):
    """Compare committed D summaries after each flush, with identical archive coverage."""
    source, ref = baseline
    restore_checkpoint(root)
    require(ref["prompts"] == out["prompts"], "reference prompt mismatch")

    def index(folder):
        routing = smoke.table(folder / "D" / "stage1", "routing_diag")
        result = {}
        for r in records(folder / "D", "shadow"):
            layer, g, seq, flush = (r[name] for name in ("layer", "g", "seq", "flush"))
            r["active"] = routing[layer, g, seq, flush]["active_after"]
            result[layer, flush, seq, g] = r
        return result

    before, after = index(source), index(root)
    require(before.keys() == after.keys(), "E/F shadow coverage mismatch")
    groups = defaultdict(list)
    for k in sorted(before):
        require(before[k]["mass"] == after[k]["mass"], f"E/F mass mismatch {k}")
        groups[k[:2]].append(k)
    rows = []
    for (layer, flush), keys in groups.items():
        row = dict(layer=layer, flush=flush, mass=sum(before[k]["mass"] for k in keys),
                   active_E=mean(before[k]["active"] for k in keys),
                   active_F=mean(after[k]["active"] for k in keys))
        for metric in ("k_realized", "v_realized"):
            e, f = (sum(data[k][metric] for k in keys) for data in (before, after))
            row[metric] = dict(E=e, F=f, delta=f - e, change_pct=100 * (f / e - 1) if e else None)
        rows.append(row)
    return dict(reference=str(source), arm="D", rows=rows)


def sibling(source, cfg, with_timing, plan, warm_seed=None):
    """Keep the source matrix read-only, including prior diagnostics and timings."""
    if warm_seed is None:
        require(set(cfg["arms"]) == set("ABCD") and "reuse_abc" not in cfg, "expected the original ABCD matrix")
        root = source.with_name(source.name + "_torch")
        cfg = dict(cfg, arms=list("ABCD"), reuse_abc=str(source))
    else:
        require(cfg["arms"] == ["C", "D"] and cfg.get("warm_seed") is None, "expected a single-threshold C/D pair")
        require(cfg["attach"] <= warm_seed < math.inf, "need finite warm seed >= attach")
        root = source.with_name(f"{source.name}_warm{warm_seed}")
        cfg = dict(cfg, warm_seed=warm_seed, compare_to=str(source))
    print("Run directory", root, flush=True)
    if root.exists():
        require(saved_config(root) == cfg, f"incompatible existing matrix {root}")
    elif not plan:
        root.mkdir()
        write(root / "winner.json", read(source / "winner.json"))
        write(root / "run.json", cfg)
    return execute(root, cfg, with_timing, plan=plan)


def dispatch_index(folder, arm, cfg):
    _, hashes = arm_report(folder, arm, cfg)
    # arm_report iterates layers in ascending order, retaining file order within a layer.
    events = sorted(records(folder, "dispatch"), key=lambda r: r["layer"])
    return {key[:3]: event for key, event in zip(hashes, events, strict=True)}


def diagnose(root, cfg, plan):
    require(cfg.get("warm_seed") is None, "legacy Triton diagnosis only supports a single seed threshold")
    require({"C", "D"} <= set(cfg["arms"]), "diagnose requires a completed C and D")
    prompts = fingerprints(root / "C")
    require(prompts == fingerprints(root / "D") and not set(prompts).intersection(cfg["calibration_hashes"]),
            "expected identical C/D prompts separate from calibration")
    c, d = (dispatch_index(root / arm, arm, cfg) for arm in "CD")
    require(c.keys() == d.keys(), "C/D layer/sequence/flush mismatch")
    targets = []
    for key in c:
        require((c[key]["start"], c[key]["valid"]) == (d[key]["start"], d[key]["valid"]),
                f"C/D input range mismatch at {key}")
        if c[key]["assignment_sha256"] != d[key]["assignment_sha256"]:
            targets.append(key)
    if not targets:
        print("No C/D assignment mismatch. Nothing to diagnose.")
        return
    layers = sorted({key[0] for key in targets if d[key]["path"] == "novelty_fused"})
    require(layers, "no mismatch on the novelty_fused path")
    print("Original C/D mismatches (layer, seq, flush)", targets)
    print("One diagnostic D run, checking novelty_fused layers", layers)
    if plan:
        return

    dest = Path(tempfile.mkdtemp(prefix="diagnose_", dir=str(root.parent)))
    print("Diagnostic directory", dest, flush=True)
    launch(dest / "D", "D", cfg, root / "winner.json", compare_layers=layers)
    require(fingerprints(dest / "D") == prompts, "diagnostic prompt mismatch")
    new = dispatch_index(dest / "D", "D", cfg)
    require(new.keys() == d.keys(), "diagnostic coverage mismatch")
    changed, rows = [], []
    for key, event in new.items():
        for field in ("start", "valid"):
            require(event[field] == d[key][field], f"diagnostic {field} mismatch at {key}")
        if event["assignment_sha256"] != d[key]["assignment_sha256"]:
            changed.append(key)
        comparison = event.get("comparison")
        if key[0] in layers and event["path"] == "novelty_fused":
            require(comparison is not None, f"missing same-state comparison at {key}")
        if key in targets or comparison is not None:
            row = dict(layer=key[0], seq=key[1], flush=key[2], path=event["path"],
                       original_mismatch=key in targets, reproduces_D=key not in changed)
            if comparison is not None:
                row.update(comparison, torch_matches_C=comparison["torch_sha256"] == c[key]["assignment_sha256"])
            rows.append(row)
    compared = [row for row in rows if "mismatches" in row]
    out = dict(source=str(root), layers=layers, original_mismatches=targets, changed_vs_D=changed,
               compared_batches=len(compared), mismatches=sum(r["mismatches"] for r in compared),
               no_fps_mismatches=sum(r["no_fps_mismatches"] for r in compared), batches=rows)
    write(dest / "comparison.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "batches"}, indent=2))
    for row in rows:
        if row["original_mismatch"] or row.get("mismatches") or row.get("no_fps_mismatches"):
            print(json.dumps(dict(row, details=row.get("details", [])[:1])))
    print("Diagnostic only. Full comparison:", dest / "comparison.json")
    require(compared, "no novelty_fused comparisons in diagnostic run")


def run(args):
    for key in list(os.environ):
        if any(key.startswith("LOGKV_" + p + "_") for p in smoke.PROBES):
            os.environ.pop(key)
    require(args.plan or os.getenv("TRITON_INTERPRET") != "1", "GPU run requires real Triton")
    if args.mode in ("resume", "diagnose"):
        root = args.root.resolve()
        cfg = saved_config(root)
        if args.mode == "diagnose":
            return diagnose(root, cfg, args.plan)
        if args.redo_d or args.warm_seed is not None:
            return sibling(root, cfg, args.with_timing, args.plan, args.warm_seed)
        return execute(root, cfg, args.with_timing, plan=args.plan)
    require(0 < args.attach <= args.seed < math.inf, "need 0 < attach <= seed")
    if args.warm_seed is not None:
        require(args.attach <= args.warm_seed < math.inf and set(args.arms).intersection("CD"),
                "need finite warm seed >= attach and at least one of C/D")
    require(len(set(args.arms)) == len(args.arms), "repeated arm")
    OUT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="matrix_", dir=str(OUT.resolve())))
    print("Run directory", root, flush=True)
    table = root / "winner.json"
    cfg = dict(arms=args.arms, task=args.task, attach=args.attach, seed=args.seed,
               timing_only=args.timing_only, shadow=not args.timing_only and not args.no_shadow)
    if args.warm_seed is not None:
        cfg["warm_seed"] = args.warm_seed
    if args.fresh:
        require(args.task != "niah_multikey_1", "use a separate evaluation task")
        baseline = dict(cfg, task="niah_multikey_1", shadow=False, timing_only=False)
        launch(root / "calibration", "A", baseline, table, plan=args.plan)
        if not args.plan:
            calibrate(root / "calibration", table)
    elif not args.plan:
        write(table, read(args.table))
    if args.plan:
        for arm in args.arms:
            launch(root / arm, arm, cfg, table, plan=True)
        if args.with_timing:
            (root / "timing").mkdir()
            for arm in args.arms:
                launch(root / "timing" / arm, arm, dict(cfg, timing_only=True, shadow=False), table, plan=True)
        return
    data = read(table)
    validate(data["s_h"])
    cfg.update(scales=data["s_h"], calibration_hashes=data["calibration_hashes"])
    write(root / "run.json", cfg)
    return execute(root, cfg, args.with_timing)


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
    r.add_argument("--warm-seed", type=float, help="C/D seed multiplier for lanes with live centers (default: --seed)")
    r.add_argument("--plan", action="store_true")
    r.add_argument("--no-shadow", action="store_true")
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--timing-only", action="store_true")
    mode.add_argument(
        "--with-timing", action="store_true", help="rerun arms with all routing probes and shadow disabled"
    )
    resume_parser = sub.add_parser("resume", help="validate existing arms and run only missing ones in place")
    resume_parser.add_argument("root", type=Path)
    paired = resume_parser.add_mutually_exclusive_group()
    paired.add_argument("--redo-d", action="store_true", help="reuse A/B/C, run Torch D in RUN_DIR_torch")
    paired.add_argument("--warm-seed", type=float, help="run a paired C/D experiment in RUN_DIR_warm<VALUE>")
    resume_parser.add_argument("--with-timing", action="store_true", help="also fill missing timing arms")
    resume_parser.add_argument("--plan", action="store_true", help="check existing data and list work without writing")
    diag = sub.add_parser("diagnose", help="compare D against Torch before commit in a separate directory")
    diag.add_argument("root", type=Path)
    diag.add_argument("--plan", action="store_true", help="locate affected layers without GPU or writes")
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
