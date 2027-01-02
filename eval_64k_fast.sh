#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

arms=(fast compact)
limit=2
parallel=0
root=/home/ma-user/work/bucket-pangu-green/lihourun/efficiency/64k/logkv_ab
if (( $# == 1 )) && [[ $1 == --with-ref ]]; then
    arms=(ref fast compact)
elif (( $# == 1 || $# == 2 )) && [[ ( $1 == --tune || $1 == --tune-parallel ) && ${2-2} =~ ^([2-9]|[1-9][0-9]|100)$ ]]; then
    arms=(fast kernels flush4k)
    limit=${2-2}
    if [[ $1 == --tune-parallel ]]; then
        parallel=1
        root="$root/tune_parallel_n$limit"
    else
        root="$root/tune_n$limit"
    fi
elif (( $# )); then
    echo "Usage: $0 [--with-ref | {--tune|--tune-parallel} [samples-per-task: 2..100]]" >&2
    exit 2
fi

flags=(LOGKV_EVAL_SHARED_POS LOGKV_PREFILL_PAGE_PLAN LOGKV_ALPHA_PREFETCH_K_ONLY
       LOGKV_FUSED_LADDER_READ LOGKV_FUSED_LADDER_MOVE LOGKV_DECODE_GQA)
kernels=(LOGKV_DIRECT_PAGE_PACK LOGKV_FUSED_LADDER_STORE LOGKV_FUSED_DECODE_REDUCE)
# eval.py uses setdefault for fast flags, so inherited values would contaminate the comparison.
unset "${flags[@]}" LOGKV_PREFILL_PROFILE_DIR DIAG_ARGS

run_arm() {
    local arm=$1 gpu=$2 port=$3 tag=$4 result old fast compact config flag
    result="$root/$arm/long64k/niah/eval_results.json"
    old=""
    if [[ -f "$result" ]]; then old=$(cksum < "$result"); fi
    fast=1
    compact=0
    config=exp/qwen8b-32k/eval_ablation_dh_exact_first_all_on_demand.yaml
    unset "${kernels[@]}"
    if [[ $arm == ref ]]; then fast=0; fi
    if [[ $arm == compact ]]; then compact=1; fi
    if [[ $arm == kernels || $arm == flush4k ]]; then
        for flag in "${kernels[@]}"; do export "$flag=1"; done
    fi
    if [[ $arm == flush4k ]]; then
        compact=1
        config=exp/qwen8b-32k/eval_dh_on_demand_flush4k.yaml
    fi
    echo "===== 64K RULER $arm ====="
    CUDA_VISIBLE_DEVICES="$gpu" GPUS_PER_NODE=1 MA_NUM_HOSTS=1 LITGPT_EXPECTED_WORLD_SIZE=1 \
        MAIN_EVAL_MASTER_PORT="$port" NIAH_EVAL_MASTER_PORT=$((port + 1)) \
        MAIN_ONLY=0 NIAH_ONLY=0 YARN_MODE=per_length LOGKV_EVAL_MLP_CHUNK=2048 \
        EVAL_MAIN=0 EVAL_LENGTHS=64k EVAL_SUITES=ruler LIMIT="$limit" \
        LOGKV_ROUTE_OVERLAP=0 LOGKV_EVAL_FAST="$fast" LOGKV_COMPACT_RECENT="$compact" \
        LOGKV_EVAL_TOKEN_HASH=1 EVAL_OVERWRITE=1 EVAL_BARRIER_TAG="eff_dh_64k_$tag" \
        EVAL_OUTPUT_ROOT="$root/$arm" \
        bash eval.sh "$config"
    if [[ ! -s "$result" || "$old" == "$(cksum < "$result")" ]]; then
        echo "STOP $arm: missing or unchanged $result" >&2
        exit 1
    fi
}

if (( parallel )); then
    mkdir -p "$root"
    # Give each job a process group so an interrupt also reaches eval.sh and torchrun.
    set -m
    trap 'for pid in $(jobs -p); do kill -TERM -- "-$pid" 2>/dev/null || :; done; wait; exit 130' INT TERM HUP
    gpus=(5 6 7)
    for i in "${!arms[@]}"; do
        gpu=${gpus[i]}
        arm=${arms[i]}
        echo "GPU $gpu $arm  $root/$arm.log"
        run_arm "$arm" "$gpu" "$((29612 + 2 * i))" "parallel_$arm" > "$root/$arm.log" 2>&1 &
        pids[i]=$!
    done
    status=0
    for i in "${!arms[@]}"; do
        wait "${pids[i]}" || {
            status=$?
            arm=${arms[i]}
            echo "STOP $arm on GPU ${gpus[i]} failed (exit $status), see $root/$arm.log" >&2
        }
    done
    trap - INT TERM HUP
    set +m
    if (( status )); then exit "$status"; fi
else
    for arm in "${arms[@]}"; do run_arm "$arm" 0 29610 "$arm"; done
fi

"${PYTHON_BIN:-python3}" - "$root" "$limit" "${flags[*]}" "${kernels[*]}" "${arms[@]}" <<'PY'
import json
import math
import re
import sys
from pathlib import Path

if not __debug__:
    raise SystemExit("Use Python without -O or PYTHONOPTIMIZE")
root, limit, flags, kernels, *arms = sys.argv[1:]
limit = int(limit)
tune = "kernels" in arms
if tune:
    from long_eval_plan import RULER

def ruler_scores(results, rows):
    values = {}
    for task in RULER:
        samples = results["samples"][task]
        for sample in samples:
            key = task, sample["doc_id"]
            assert key in rows and key not in values and sample.get("filter", "none") == "none", key
            score = sample["65536"]
            assert 0 <= score <= 1 and sample["target_hash"], key
            values[key] = (sample["target_hash"], score)
        mean = sum(s["65536"] for s in samples) / limit
        assert math.isclose(mean, results["results"][task]["65536,none"], abs_tol=1e-6), task
    assert values.keys() == rows.keys(), "Incomplete RULER scores"
    return values

summaries = {}
quality = {}
generations = {}
for arm in arms:
    path = Path(root) / arm / "long64k/niah/eval_results.json"
    d = json.loads(path.read_text())
    m = d["inference_metrics"]
    expected = set() if arm == "ref" else set(flags.split())
    if arm in ("compact", "flush4k"):
        expected.add("LOGKV_COMPACT_RECENT")
    enabled = set(kernels.split()) if arm in ("kernels", "flush4k") else set()
    expected.update(enabled)
    assert set(m["requested_logkv_optimizations"]) == expected, (arm, "flags")
    if tune:
        actual = set(m["launched_logkv_kernels"])
        assert actual == enabled, (arm, "kernel dispatch mismatch", actual ^ enabled)
    assert d["log_kv_ablation"] == "dh_exact_first_all_on_demand" and d["log_kv_B_prime"] == 354, arm
    assert d["ulysses_size"] == 1, arm
    fields = ("checkpoint_dir", "benchmark", "metadata", "inference_mlp_chunk_size", "eval_prefill_chunk", "git_commit", "git_dirty")
    config = {k: v for k, v in d.items() if k in fields or k.startswith("log_kv_")}
    for k in ("log_kv_recent_size", "log_kv_prefill_block", "log_kv_semantic_flush_granularity"):
        assert config.pop(k) == (4096 if arm == "flush4k" else 2048), (arm, k)
    kv = d["cache_budget"]["persistent_cache_bytes"]
    assert kv == 3984536448 - (453574656 if arm == "compact" else 0), (arm, "KV bytes", kv)
    rows = {}
    for r in m["generate_until"]:
        parts = dict(s.split("=", 1) for s in r["sample_id"].split("|") if "=" in s)
        key = parts["task"], int(parts["doc"])
        assert key not in rows and r["rank"] == 0, (arm, key)
        assert r["decode_tokens"] == max(0, r["generated_tokens"] - 1), (arm, key)
        for k in ("prompt_token_sha256", "generated_token_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", r[k]), (arm, key, k)
        rows[key] = r
    tasks = {task for task, doc in rows}
    assert len(tasks) == 13 and set(rows) == {(t, i) for t in tasks for i in range(limit)}, arm
    if arm == arms[0]:
        first_config, first_rows = config, rows
    else:
        assert config == first_config, (arm, "configuration or version differs")
        assert rows.keys() == first_rows.keys(), (arm, "sample IDs")
        checks = ("prompt_len", "prompt_token_sha256")
        if not tune:
            checks += ("generated_tokens", "generated_token_sha256", "decode_tokens")
        for k in checks:
            bad = [key for key in rows if rows[key][k] != first_rows[key][k]]
            if bad:
                raise SystemExit(f"STOP {arm} {k} differs in {bad}")

    if tune:
        assert tasks == set(RULER) and d["metadata"]["max_seq_lengths"] == [65536], arm
        scores = ruler_scores(d["results"], rows)
        if arm == "fast":
            targets = {key: v[0] for key, v in scores.items()}
        assert all(targets[k] == v[0] for k, v in scores.items()), (arm, "targets differ")
        quality[arm] = {k: v[1] for k, v in scores.items()}
        generations[arm] = rows
        del d["results"]  # Release long raw prompts before reading the next file.

    # The first document of each task counts for quality, never for timing.
    warm = [r for (task, doc), r in rows.items() if doc != 0]
    n = len(warm)
    def total(k):
        return sum(r[k] for r in warm)
    pre, dec, count = total("prefill_time_s"), total("decode_time_s"), total("decode_tokens")
    peak = max(r["peak_memory_allocated_bytes"] for r in warm)
    assert pre > 0 and count > 0 and dec > 0 and peak > 0, arm
    summaries[arm] = (peak / 2**30, kv / 2**30, pre / n, total("prompt_len") / pre, 1000 * dec / count, count)
    assert all(map(math.isfinite, summaries[arm])), arm

print("Matched", len(rows), "prompts" if tune else "prompts and generated token sequences", "per arm, including warm-up")
if "ref" not in arms:
    print("No reference run. Output parity against the original path is unverified.")
print("Commit", d.get("git_commit"), "dirty", d.get("git_dirty"))
print("Arm N Peak_GiB KV_GiB TTFT_s Prefill_tok_s Decode_ms_tok Decode_tokens")
for arm, (peak, kv, ttft, throughput, ms, count) in summaries.items():
    print(f"{arm} {n} {peak:.5f} {kv:.5f} {ttft:.5f} {throughput:.2f} {ms:.5f} {count}")
if tune:
    print("RULER 64K scores (%) including warm-up,", limit, "per task. Small runs are only a smoke test.")
    print("Arm NIAH-8 VT Agg HotpotQA SQuAD Mean13")
    groups = ("niah_", "ruler_vt", ("ruler_cwe", "ruler_fwe"), "ruler_qa_hotpot", "ruler_qa_squad", "")
    for arm, data in quality.items():
        def mean(prefix):
            vals = [v for (task, _), v in data.items() if task.startswith(prefix)]
            return 100 * sum(vals) / len(vals)
        print(arm, *(f"{mean(k):.2f}" for k in groups))
    print("Comparison Changed_generations Score_up Score_down Delta_mean13_pp TTFT_speedup Decode_speedup"
          " Same_output_decode_tokens Same_output_decode_speedup")
    for a, b in (("fast", "kernels"), ("kernels", "flush4k"), ("fast", "flush4k")):
        x, y = generations[a], generations[b]
        delta = [quality[b][k] - quality[a][k] for k in x]
        same = [k for k in x if x[k]["generated_token_sha256"] == y[k]["generated_token_sha256"]]
        assert all(x[k]["decode_tokens"] == y[k]["decode_tokens"] for k in same)
        paired = [k for k in same if k[1] != 0 and x[k]["decode_tokens"] > 0]
        count = sum(x[k]["decode_tokens"] for k in paired)
        old, new = (sum(group[k]["decode_time_s"] for k in paired) for group in (x, y))
        print(f"{a}->{b}", len(x) - len(same), sum(d > 0 for d in delta),
              sum(d < 0 for d in delta), f"{100 * sum(delta) / len(delta):+.2f}",
              *(f"{summaries[a][i] / summaries[b][i]:.3f}x" for i in (2, 4)),
              count, f"{old / new:.3f}x" if new > 0 else "n/a")
PY
