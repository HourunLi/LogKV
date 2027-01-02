#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

arms=(fast compact)
limit=2
parallel=0
length=64k
gpus=(5 6 7)
port_base=29612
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
elif (( $# == 1 )) && [[ $1 == --compare-256k || $1 == --h2o-256k || $1 == --report-256k ]]; then
    original=(fullkv chunkkv kvzip kernels flush4k)
    length=256k
    root=/home/ma-user/work/bucket-pangu-green/lihourun/efficiency/256k/compare_n2
    if [[ $1 != --report-256k ]]; then
        parallel=1
        if [[ $1 == --h2o-256k ]]; then
            arms=(h2o)
            gpus=(5)
        else
            arms=("${original[@]}" h2o)
            gpus=(0 1 2 3 4 5)
        fi
        port_base=$((29620 + 2 * gpus[0]))
        baselines=${BASELINE_ROOT:-/data/lihourun/baselineForLogKV}
        # Use the configured weights even if a previous evaluation exported overrides.
        unset "${!LOGKV_@}" EVAL_RESULT_BASENAME EVAL_CHECKPOINT_DIR EVAL_TOKENIZER_DIR
    fi
elif (( $# )); then
    echo "Usage: $0 [--with-ref | {--tune|--tune-parallel} [samples-per-task: 2..100] | --compare-256k | --h2o-256k | --report-256k]" >&2
    exit 2
fi

flags=(LOGKV_EVAL_SHARED_POS LOGKV_PREFILL_PAGE_PLAN LOGKV_ALPHA_PREFETCH_K_ONLY
       LOGKV_FUSED_LADDER_READ LOGKV_FUSED_LADDER_MOVE LOGKV_DECODE_GQA)
kernels=(LOGKV_DIRECT_PAGE_PACK LOGKV_FUSED_LADDER_STORE LOGKV_FUSED_DECODE_REDUCE)
# eval.py uses setdefault for fast flags, so inherited values would contaminate the comparison.
unset "${flags[@]}" LOGKV_PREFILL_PROFILE_DIR DIAG_ARGS

run_arm() {
    local arm=$1 gpu=$2 port=$3 tag=$4 result old fast compact config flag
    local folder="$root/$arm" cmd=(bash eval.sh)
    if [[ $arm == chunkkv ]]; then folder+=/query_agnostic/matched-dh-budget-256k; fi
    result="$folder/long$length/niah/eval_results.json"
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
    echo "===== ${length%k}K RULER $arm ====="
    if [[ $length == 256k ]]; then
        export MA_NUM_GPUS=1 NPROC_PER_NODE=1 MASTER_PORT="$port" EVAL_MASTER_PORT=$((port + 1))
        case "$arm" in
            fullkv)
                fast=0
                config=exp/qwen8b-32k/eval_full_dense.yaml ;;
            chunkkv)
                cd "$baselines/chunkKV"
                cmd=(bash majob.sh --model-size 8b --no-main --yarn-mode per_length
                     --logkv-budget-result "$root/dh-budget-256k.json") ;;
            kvzip)
                cd "$baselines/KVzip"
                cmd=(bash majob.sh configs/kvzip_8b.yaml) ;;
            h2o)
                cd "$baselines/H2O"
                cmd=(bash majob.sh configs/h2o_8b.yaml) ;;
        esac
    fi
    if [[ $arm == chunkkv || $arm == kvzip || $arm == h2o ]]; then
        cmd+=(--lengths 256k --suites ruler --limit "$limit" --long-limit "$limit" --output "$root/$arm")
    else
        cmd+=("$config")
    fi
    CUDA_VISIBLE_DEVICES="$gpu" GPUS_PER_NODE=1 MA_NUM_HOSTS=1 LITGPT_EXPECTED_WORLD_SIZE=1 \
        MAIN_EVAL_MASTER_PORT="$port" NIAH_EVAL_MASTER_PORT=$((port + 1)) \
        MAIN_ONLY=0 NIAH_ONLY=0 YARN_MODE=per_length LOGKV_EVAL_MLP_CHUNK=2048 \
        EVAL_MAIN=0 EVAL_LENGTHS="$length" EVAL_SUITES=ruler LIMIT="$limit" \
        LOGKV_ROUTE_OVERLAP=0 LOGKV_EVAL_FAST="$fast" LOGKV_COMPACT_RECENT="$compact" \
        LOGKV_EVAL_TOKEN_HASH=1 EVAL_OVERWRITE=1 EVAL_BARRIER_TAG="eff_dh_${length}_$tag" \
        EVAL_OUTPUT_ROOT="$root/$arm" \
        "${cmd[@]}"
    if [[ ! -s "$result" || "$old" == "$(cksum < "$result")" ]]; then
        echo "STOP $arm: missing or unchanged $result" >&2
        exit 1
    fi
}

if (( parallel )); then
    mkdir -p "$root"
    if [[ $length == 256k ]]; then
        entries=("$baselines/H2O/majob.sh" "$baselines/H2O/configs/h2o_8b.yaml")
        if [[ $1 == --compare-256k ]]; then entries+=("$baselines/chunkKV/majob.sh" "$baselines/KVzip/majob.sh"); fi
        for entry in "${entries[@]}"; do
            if [[ ! -f $entry ]]; then echo "Missing $entry. Check BASELINE_ROOT." >&2; exit 2; fi
        done
        # A separate marker allows H2O to be added without touching the first five jobs.
        if [[ $1 == --compare-256k ]]; then
            echo running > "$root/launch.status"
            printf '%s\n' '{"cache_budget":{"dense_reference_window_tokens":263168,"dense_persistent_cache_bytes":38805700608,"persistent_cache_bytes":5475040128}}' > "$root/dh-budget-256k.json"
        fi
        echo running > "$root/h2o.status"
    fi
    # Give each job a process group so an interrupt also reaches eval.sh and torchrun.
    set -m
    trap 'for pid in $(jobs -p); do kill -TERM -- "-$pid" 2>/dev/null || :; done; wait; exit 130' INT TERM HUP
    for i in "${!arms[@]}"; do
        gpu=${gpus[i]}
        arm=${arms[i]}
        echo "GPU $gpu $arm  $root/$arm.log"
        run_arm "$arm" "$gpu" "$((port_base + 2 * i))" "parallel_$arm" > "$root/$arm.log" 2>&1 &
        pids[i]=$!
    done
    status=0
    original_status=0
    for i in "${!arms[@]}"; do
        arm=${arms[i]}
        if wait "${pids[i]}"; then
            if [[ $arm == h2o ]]; then echo complete > "$root/h2o.status"; fi
        else
            status=$?
            if [[ $arm != h2o ]]; then original_status=$status; fi
            echo "STOP $arm on GPU ${gpus[i]} failed (exit $status), see $root/$arm.log" >&2
        fi
    done
    trap - INT TERM HUP
    set +m
    if [[ $1 == --compare-256k && $original_status == 0 ]]; then echo complete > "$root/launch.status"; fi
    if (( status )); then exit "$status"; fi
elif [[ $length == 64k ]]; then
    for arm in "${arms[@]}"; do run_arm "$arm" 0 29610 "$arm"; done
fi

if [[ $length == 256k ]]; then
    arms=()
    if [[ -f $root/launch.status && $(<"$root/launch.status") == complete ]]; then
        arms=("${original[@]}")
    elif [[ $1 != --h2o-256k && ( -f $root/launch.status || ! -f $root/h2o.status ) ]]; then
        echo "Incomplete 256K run. Check $root/*.log and rerun --compare-256k." >&2
        exit 1
    fi
    if [[ -f $root/h2o.status ]]; then
        if [[ $(<"$root/h2o.status") != complete ]]; then
            echo "Incomplete H2O run. Check $root/h2o.log and rerun --h2o-256k." >&2
            exit 1
        fi
        arms+=(h2o)
    fi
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
h2o_only = arms == ["h2o"]
compare = "fullkv" in arms or h2o_only
tune = "kernels" in arms or h2o_only
baselines = ("chunkkv", "kvzip", "h2o")
length = 262144 if compare else 65536
label = f"{length // 1024}K"
if tune:
    from long_eval_plan import ruler_tasks
    tasks = ruler_tasks(length)

def ruler_scores(results, rows):
    values = {}
    for task in tasks:
        samples = results["samples"][task]
        for sample in samples:
            key = task, sample["doc_id"]
            assert key in rows and key not in values and sample.get("filter", "none") == "none", key
            score = sample[str(length)]
            assert 0 <= score <= 1 and sample["target_hash"], key
            if compare:
                assert sample["prompt_hash"], key
            values[key] = (sample["target_hash"], sample.get("prompt_hash"), score)
        mean = sum(s[str(length)] for s in samples) / limit
        assert math.isclose(mean, results["results"][task][f"{length},none"], abs_tol=1e-6), task
    assert values.keys() == rows.keys(), "Incomplete RULER scores"
    return values

def check_256k(arm, d, budget):
    assert d["inference_metrics"]["world_size"] == 1, arm
    assert d["inference_metrics"]["inference_mlp_chunk_size"] == 2048, arm
    assert budget["dense_reference_window_tokens"] == length + 1024, arm
    dh_bytes = 5475040128
    if arm == "fullkv":
        assert d["log_kv_dense_mode"] and d["eval_prefill_chunk"] == 2048, arm
        return (length + 1024) * 36 * 4096
    if arm in baselines:
        assert d["model_backend"].lower() == arm and budget["method"].lower() == arm, arm
        stage = d["resolved_eval"]["stage"]
        assert stage["config_overrides"]["rope_adjustments"]["factor"] == 8, arm
        assert stage["limit"] == limit and stage["config_overrides"]["block_size"] == length + 1024, arm
        assert Path(d["checkpoint_dir"]).resolve() == base_checkpoint, (arm, "base weights")
        if arm == "chunkkv":
            assert budget["query_visibility"] == "query_agnostic", arm
        # KVzip and H2O use the native P3 ceiling, before the DH sink was added.
        target = dh_bytes if arm == "chunkkv" else 5474874240
        assert budget["reference_logkv_bytes"] == target, (arm, "target bytes")
        if arm == "h2o":
            assert d["query_visibility"] == "query_agnostic", arm
            assert d["resolved_eval"]["evaluated_model"]["weight_role"] == "base", arm
            plan = budget["cache_plan"]
            # 2048 append slots share space with prefill. Only retained slots have FP32 scores.
            lanes = 36 * 8
            kept = (target - lanes * 2048 * 512) // (lanes * (512 + 4))
            assert plan["score_dtype"] == "float32" and plan["score_slots_per_layer"] == kept, arm
            assert plan["kv_slots_per_layer"] == kept + 2048 and plan["prefill_chunk_size"] == 2048, arm
            return lanes * ((kept + 2048) * 512 + kept * 4)
        entry = 36 * (4104 if arm == "chunkkv" else 4096)
        return target // entry * entry
    assert not d["log_kv_dense_mode"] and d["eval_prefill_chunk"] == 32768, arm
    assert d["log_kv_sink_tokens"] == 16 and d["log_kv_alpha_exact_tokens"] == 2048, arm
    assert Path(d["checkpoint_dir"]).resolve() != base_checkpoint, (arm, "expected CPT weights")
    return dh_bytes

summaries = {}
quality = {}
generations = {}
first_config = None
for arm in arms:
    external = arm in baselines
    path = Path(root) / arm
    if arm == "chunkkv":
        path /= "query_agnostic/matched-dh-budget-256k"
    d = json.loads((path / f"long{label.lower()}/niah/eval_results.json").read_text())
    m = d["inference_metrics"]
    if not external:
        assert d["ulysses_size"] == 1, arm
        expected = set() if arm in ("ref", "fullkv") else set(flags.split())
        if arm in ("compact", "flush4k"):
            expected.add("LOGKV_COMPACT_RECENT")
        enabled = set(kernels.split()) if arm in ("kernels", "flush4k") else set()
        expected.update(enabled)
        assert set(m["requested_logkv_optimizations"]) == expected, (arm, "flags")
        if tune:
            actual = set(m["launched_logkv_kernels"])
            assert actual == enabled, (arm, "kernel dispatch mismatch", actual ^ enabled)
    if arm == "fullkv" or h2o_only:
        base_checkpoint = Path(d["checkpoint_dir"]).resolve()
    elif not external:
        assert d["log_kv_ablation"] == "dh_exact_first_all_on_demand", arm
        assert d["log_kv_B_prime"] == (357 if compare else 354), arm
        fields = ("checkpoint_dir", "benchmark", "metadata", "inference_mlp_chunk_size", "eval_prefill_chunk", "git_commit", "git_dirty")
        config = {k: v for k, v in d.items() if k in fields or k.startswith("log_kv_")}
        for k in ("log_kv_recent_size", "log_kv_prefill_block", "log_kv_semantic_flush_granularity"):
            assert config.pop(k) == (4096 if arm == "flush4k" else 2048), (arm, k)
        if first_config is None:
            first_config = config
        assert config == first_config, (arm, "configuration or version differs")
    budget = d["cache_budget"]
    kv = budget["persistent_cache_bytes"]
    expected_kv = check_256k(arm, d, budget) if compare else 3984536448 - (453574656 if arm == "compact" else 0)
    assert kv == expected_kv, (arm, "KV bytes", kv, expected_kv)
    rows = {}
    for r in m["generate_until"]:
        parts = dict(s.split("=", 1) for s in r["sample_id"].split("|") if "=" in s)
        key = parts["task"], int(parts["doc"])
        assert key not in rows and r["rank"] == 0, (arm, key)
        assert r["decode_tokens"] == max(0, r["generated_tokens"] - 1), (arm, key)
        if not external:
            for k in ("prompt_token_sha256", "generated_token_sha256"):
                assert re.fullmatch("[0-9a-f]{64}", r[k]), (arm, key, k)
        rows[key] = r
    if not tune:
        tasks = {task for task, doc in rows}
        assert len(tasks) == 13, arm
    assert set(rows) == {(t, i) for t in tasks for i in range(limit)}, (arm, "sample IDs")
    if arm == arms[0]:
        first_rows = rows
    else:
        assert rows.keys() == first_rows.keys(), (arm, "sample IDs")
        checks = ("prompt_len",) if external else ("prompt_len", "prompt_token_sha256")
        if not tune:
            checks += ("generated_tokens", "generated_token_sha256", "decode_tokens")
        for k in checks:
            bad = [key for key in rows if rows[key][k] != first_rows[key][k]]
            if bad:
                raise SystemExit(f"STOP {arm} {k} differs in {bad}")

    if tune:
        assert d["metadata"]["max_seq_lengths"] == [length], arm
        scores = ruler_scores(d["results"], rows)
        if arm == arms[0]:
            identities = {key: v[:2] for key, v in scores.items()}
        assert all(identities[k] == v[:2] for k, v in scores.items()), (arm, "prompts or targets differ")
        quality[arm] = {k: v[2] for k, v in scores.items()}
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

if h2o_only:
    print("H2O only. Use --report-256k once the other five jobs finish to check matched inputs.")
    print("Base (h2o)", base_checkpoint)
else:
    print("Matched", len(rows), "prompts" if tune else "prompts and generated token sequences", "per arm, including warm-up")
if "fullkv" in arms:
    print("Base (fullkv, chunkkv, kvzip, h2o)" if "h2o" in arms else "Base (fullkv, chunkkv, kvzip)", base_checkpoint)
    print("CPT (kernels, flush4k)", first_config["checkpoint_dir"])
    print("All arms matched prompt hashes, targets and input lengths. Token IDs checked on FullKV and LogKV only.")
elif not h2o_only and "ref" not in arms:
    print("No reference run. Output parity against the original path is unverified.")
version = first_config or d
print("Commit", version.get("git_commit"), "dirty", version.get("git_dirty"))
print("Arm N Peak_GiB KV_GiB TTFT_s Prefill_tok_s Decode_ms_tok Decode_tokens")
for arm, (peak, kv, ttft, throughput, ms, count) in summaries.items():
    print(f"{arm} {n} {peak:.5f} {kv:.5f} {ttft:.5f} {throughput:.2f} {ms:.5f} {count}")
if tune:
    print(f"RULER {label} scores (%) including warm-up,", limit, "per task. Small runs are only a smoke test.")
    print("Arm NIAH-8 VT Agg HotpotQA", "Mean12" if compare else "SQuAD Mean13")
    groups = ("niah_", "ruler_vt", ("ruler_cwe", "ruler_fwe"), "ruler_qa_hotpot")
    groups += ("",) if compare else ("ruler_qa_squad", "")
    for arm, data in quality.items():
        def mean(prefix):
            vals = [v for (task, _), v in data.items() if task.startswith(prefix)]
            return 100 * sum(vals) / len(vals)
        print(arm, *(f"{mean(k):.2f}" for k in groups))
    if h2o_only:
        sys.exit(0)
    print(f"Comparison Changed_generations Score_up Score_down Delta_mean{len(tasks)}_pp TTFT_speedup Decode_speedup"
          " Same_output_decode_tokens Same_output_decode_speedup")
    pairs = (("kernels", "flush4k"),) if compare else (("fast", "kernels"), ("kernels", "flush4k"), ("fast", "flush4k"))
    for a, b in pairs:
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
