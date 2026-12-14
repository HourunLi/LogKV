#!/usr/bin/env python3
"""LogKV Ulysses. Run this script from the checkout root.

  python logkv_8k_smoke.py --cpu
  python logkv_8k_smoke.py --cpu --repeated --seed-stop
  python logkv_8k_smoke.py --gpu [--seed-stop]
  python logkv_8k_smoke.py --plan

--cpu uses one random BF16 layer, no checkpoint and a no-diagnostics control.
--gpu uses eval.sh, the K12 CPT / K24 cache probe, one GPU, one node, and the
existing local RULER data. Set EVAL_CHECKPOINT_DIR to select a checkpoint.
GPU PASS also requires a completed CUDA _attach_assign write in this run.
The first such launch is reported in triton_attach.json and summary.json.
The 8192 RULER target does not require an exact length after tokenization.
The native 32K evaluation window stays fixed. Use a fresh process per arm.
No training, updates to the checkout, or shadow-ladder driver are involved.
Exit 0 on success, 1 on failure, 2 for manual review of explained mismatches.
"""
import argparse
from collections import defaultdict
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
BASE = ROOT / "exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_cache_probe.yaml"
PROBES = {"ROUTING_DIAG": "stage1", "DUAL_ROUTE": "stage2a",
          "ROUTE_EQUIV": "equiv", "CALIB": "calib"}
ARMS = {"PROD", "S1", "S3"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def probe_env(folder, layers):
    options = {"LOGKV_ROUTING_DIAG_NN_STRIDE": "1", "LOGKV_CALIB_SPACES": "pre,post"}
    for prefix, name in PROBES.items():
        options[f"LOGKV_{prefix}_DIR"] = str(folder / name)
        if prefix != "ROUTING_DIAG":
            options[f"LOGKV_{prefix}_LAYERS"] = ",".join(map(str, layers))
            options[f"LOGKV_{prefix}_GROUPS"] = "all"
    return options


def cpu(folder, stop, layers, repeated):
    import torch
    from litgpt.config import Config
    from litgpt.model import GPT
    torch.set_num_threads(1)
    torch.manual_seed(514)
    cfg = Config(block_size=33792, n_layer=1, n_head=2, n_embd=256, n_query_groups=2,
                 rotary_percentage=1., norm_qk=True, norm_class_name="RMSNorm",
                 padded_vocab_size=512)
    model = GPT(cfg).to(dtype=torch.bfloat16).eval()
    model.set_log_kv_cache(
        1, device="cpu", dtype=torch.bfloat16, B=128, B_prime=370, recent_size=2048,
        prefill_block=2048, second_order_scale=0., semantic_clusters=True, cluster_k_max=24,
        semantic_anchor_mode="post_rope_mean", semantic_flush_granularity=2048,
        beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
        budget_mode="direct_int8", storage_bits=8, shared_tier=True, semantic_replay_updates=True,
        copy_pool_tokens=1024, semantic_centroid_backend="parallel", gamma_top_merge="lightest",
        semantic_seed_stop=stop)
    if repeated:
        inputs = [torch.arange(3, 7).repeat_interleave(2048)[None, :] for _ in range(2)]
    else:
        inputs = [torch.randint(0, 512, (1, 8192)) for _ in range(2)]

    @torch.inference_mode()
    def forward():
        hashes = []
        for x in inputs:
            model.reset_log_kv_cache()
            y = model(x, input_pos=torch.arange(8192)).float()
            require(torch.isfinite(y).all().item(), "nonfinite CPU logits")
            hashes.append(hashlib.sha256(y.numpy().tobytes()).hexdigest())
        return hashes

    control = forward()
    os.environ.update(probe_env(folder, layers))
    try:
        observed = forward()
    finally:
        for key in PROBES:
            os.environ.pop("LOGKV_" + key + "_DIR", None)
    require(control == observed, "diagnostics changed CPU logits")
    return {"torch": str(torch.__version__), "control_logits_match": True, "sha256": observed}


def gpu(folder, stop, layers, plan, *, experiment=None):
    import yaml
    require(BASE.is_file() and (ROOT / "eval.sh").is_file(), "Run from the LogKV root")
    options = probe_env(folder, layers)
    options["LOGKV_SMOKE_ATTACH_PROOF"] = str(folder / "triton_attach.json")
    options.update(EVAL_LENGTHS="none", EVAL_MAIN="0", LIMIT="2", GPUS_PER_NODE="1",
                   NIAH_ONLY="1", EVAL_RESULTS_CACHE_FILE=str(folder / "results-cache.json"),
                   EVAL_BARRIER_TAG=folder.name, PYTHON_BIN=sys.executable, DIAG_ARGS="")
    overrides = dict(config=str(BASE), output_path=str(folder / "eval"), eval_main=False,
                     benchmark="none", niah_benchmark="niah_multikey_1", eval_lengths=[],
                     eval_max_seq_lengths=[8192], limit=2, log_kv_semantic_seed_stop=stop)
    if experiment is not None:
        overrides.update(experiment["config"])
        options.pop("LOGKV_SMOKE_ATTACH_PROOF", None)
        if experiment["timing_only"]:
            for key in PROBES:
                options[f"LOGKV_{key}_DIR"] = ""
        options.update(experiment["env"])
    dest = folder / "probe.yaml"
    dest.write_text(yaml.safe_dump(overrides, sort_keys=False))
    cmd = ["bash", "eval.sh", str(dest)]
    print(json.dumps({"command": cmd, "env": options, "config": overrides}, indent=2), flush=True)
    if plan:
        return
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable")
    require(int(os.environ.get("NUM_NODES", "1")) == 1
            and int(os.environ.get("MA_NUM_HOSTS", "1")) == 1, "use a single-node job")
    with (folder / "eval.log").open("w") as log:
        with subprocess.Popen(cmd, env={**os.environ, **options}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            require(proc.wait() == 0, "eval.sh failed, see eval.log")


def check_triton(folder, details):
    """Keep the routing verdict available even if fused coverage is absent."""
    path = folder / "triton_attach.json"
    details["triton_attach"] = {"confirmed": False}
    require(path.is_file(), "No CUDA _attach_assign output observed. Check Triton availability, "
            "TRITON_INTERPRET, capacity_beta and whether all lanes filled before a later flush.")
    proof = json.loads(path.read_text())
    require(proof.get("kernel") == "_attach_assign" and proof.get("device", "").startswith("cuda:")
            and proof.get("k") == 24 and proof.get("valid_assignments", 0) > 0,
            "Invalid CUDA _attach_assign evidence")
    details["triton_attach"] = dict(proof, confirmed=True)


def table(folder, name, dual=False):
    result = {}
    for path in folder.glob(name + "_rank*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                r = json.loads(line)
                require("error" not in r, f"{path.name} reported {r.get('error')}")
                require(int(r["rank"]) == 0 and r["b"] == 0, "unexpected rank or batch")
                key = tuple(r[k] for k in ("layer", "g", "seq", "flush"))
                if dual:
                    require("arm" in r, f"missing arm in {path.name} at {key}")
                    key += (r["arm"],)
                require(key not in result, f"duplicate {name} {key}")
                result[key] = r
    require(result, f"missing records in {folder}")
    return result


def check(folder, layers, groups, stop, cpu_mode):
    from litgpt.log_kv_route_equiv import _aggregate
    stage1 = table(folder / "stage1", "routing_diag")
    equiv = table(folder / "equiv", "route_equiv")
    dual = table(folder / "stage2a", "dual_route", dual=True)
    calib = table(folder / "calib", "calib")
    by_seq = defaultdict(set)
    for layer, group, seq, flush in stage1:
        by_seq[seq].add(flush)
    require(set(by_seq) == {0, 1}, f"expected two sequences, found {sorted(by_seq)}")
    for seq, fs in by_seq.items():
        require(len(fs) >= 2 and fs == set(range(len(fs))), f"bad flush coverage {seq} {fs}")
        if cpu_mode:
            require(len(fs) == 3, "expected three CPU flushes")
    def expected(ids):
        return {(l, g, s, f) for l in ids for g in range(groups)
                for s, fs in by_seq.items() for f in fs}
    require(set(stage1) == expected(range(1 if cpu_mode else 36)), "incomplete Stage 1 coverage")
    keys = expected(layers)
    require(set(equiv) == keys == set(calib), "equivalence/calibration coverage mismatch")
    require(set(dual) == {k + (a,) for k in keys for a in ARMS}, "missing or extra Stage 2A arms")
    for k, row in equiv.items():
        base = stage1[k]
        n = row["n_tokens"]
        require(0 < n == row["ss"]["total"] == base["n_tokens"] == calib[k]["n_tokens"],
                f"token counts disagree at {k}")
        require(base["K_max"] == 24 and base["seed_stop"] == stop, "routing config mismatch")
        require(base["cold_start"] == (k[-1] == 0), f"unexpected cache reset at {k}")
        require(math.isfinite(row["postrope_absmax"]), f"nonfinite post-RoPE difference {k}")
        require("pre" in calib[k] and "post" in calib[k], "calibration space missing")
        for arm in ARMS:
            sim = dual[k + (arm,)]
            require(sim["n_tokens"] == n and sim["max_pos"] == row["max_pos"] == base["max_pos"],
                    f"misaligned {k} {arm}")
            require(all(math.isfinite(sim[m]) for m in ("E_pre_K", "E_post_K", "E_V")),
                    f"nonfinite SSE {k} {arm}")
    with (folder / "equivalence.txt").open("w") as f, contextlib.redirect_stdout(f):
        verdict = _aggregate(str(folder / "equiv"), str(folder / "stage2a"))
    print((folder / "equivalence.txt").read_text())
    require(verdict and verdict["total"] > 0, "no verdict")
    for module, args in (("routing_diag", ["stage1"]), ("dual_route_sim", ["stage2a"]),
                         ("calibration", ["calib", "calibration_table.json"])):
        with (folder / (module + ".txt")).open("w") as f:
            subprocess.run([sys.executable, "-m", "litgpt.log_kv_" + module,
                            *(str(folder / a) for a in args)], stdout=f, check=True)
    status = "FAIL" if not verdict["verdict"] else "PASS"
    if status == "PASS" and verdict["exact"] != verdict["total"]:
        status = "REVIEW"
    active = [stage1[layers[0], 0, 0, f]["active_after"] for f in sorted(by_seq[0])]
    return dict(status=status, probe=verdict, first_lane_active_after=active, mirror_disagreements=sum(
                r["mirror"]["dis"] for r in equiv.values()), flushes=[len(by_seq[s]) for s in (0, 1)],
                equivalence_rows=len(keys), stage2a_rows=len(dual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("cpu", "gpu", "plan"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--repeated", action="store_true", help="CPU only, repeated token per block")
    parser.add_argument("--seed-stop", action="store_true", help="enable seed-stop (default off)")
    parser.add_argument("--out", type=Path, default=ROOT / "out" / "routing_smoke")
    args = parser.parse_args()
    if args.repeated and not args.cpu:
        parser.error("--repeated requires --cpu")
    require((ROOT / "litgpt/log_kv_route_equiv.py").is_file(), "Run from the LogKV repo root")
    for k in list(os.environ):
        if any(k.startswith("LOGKV_" + p + "_") for p in PROBES):
            os.environ.pop(k)
    args.out.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="k24_", dir=str(args.out.resolve())))
    print("Run directory", folder, flush=True)
    layers = [0] if args.cpu else [0, 8, 16, 24, 32]
    details = {"mode": "cpu" if args.cpu else "gpu", "seed_stop": args.seed_stop}
    try:
        if args.cpu:
            details.update(cpu(folder, args.seed_stop, layers, args.repeated))
            details["repeated"] = args.repeated
        else:
            gpu(folder, args.seed_stop, layers, args.plan)
            if args.plan:
                return 0
        details.update(check(folder, layers, 2 if args.cpu else 8, args.seed_stop, args.cpu))
        if args.gpu:
            check_triton(folder, details)
    except Exception as e:
        details.update(status="FAIL", error=str(e))
    output = json.dumps(details, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(output + "\n")
    print(output)
    return {"PASS": 0, "FAIL": 1, "REVIEW": 2}[details["status"]]


if __name__ == "__main__":
    raise SystemExit(main())

