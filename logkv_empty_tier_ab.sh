#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "${1:-}/${2:-}" in
    train/k12) preset=arc_ulysses_256k_k12_gb8_2k ;;
    train/k24) preset=arc_ulysses_256k_k24_gb8_2k_copy_pool ;;
    eval/k12) preset=eval_ulysses_k12 ;;
    eval/k24) preset=eval_ulysses_k24_copy_pool ;;
    *) echo "Usage: bash $0 {train|eval} {k12|k24}" >&2; exit 2 ;;
esac

source ./modelarts_nodes.sh
if [[ ${NUM_NODES} != 1 ]]; then
    echo "ERROR: Run this A/B in a single-node 8-GPU job." >&2
    exit 1
fi

config="${PWD}/exp/qwen8b-32k/${preset}.yaml"
run_dir=$(mktemp -d "${PWD}/empty_tier_${1}_${2}.XXXXXX")
run_id=${run_dir##*/}
echo "A/B outputs: ${run_dir}"

export GPUS_PER_NODE=8 LITGPT_EXPECTED_WORLD_SIZE=8 LOGKV_ROUTE_OVERLAP=0
export EVAL_LENGTHS=none NIAH_ONLY=0
unset LOGKV_PREFILL_PROFILE_DIR LOGKV_CACHE_DIAGNOSTICS REPAIR_HF_CACHE

for mode in baseline skip_empty; do
    if [[ ${mode} == baseline ]]; then
        export LOGKV_SKIP_EMPTY_SHARED_TIER=0
    else
        export LOGKV_SKIP_EMPTY_SHARED_TIER=1
    fi
    echo "===== ${1} ${2}: ${mode} ====="
    if [[ $1 == train ]]; then
        # Reuse the formal model, data and U8 placement. One sample per optimizer step on eight GPUs.
        train_config="${run_dir}/${mode}.yaml"
        cat > "${train_config}" <<EOF
config: "${config}"
expid: "${run_id}_${mode}"
save_path: "${run_dir}/${mode}"
expected_world_size: 8
global_batch_size: 1
max_steps: 3
ulysses_selection_size: 3
warmup_steps: 0
log_kv_profile_steps: []
auto_resume: false
save_ckpt: false
enable_tensorboard: false
train_only: true
post_train_eval_config: null
EOF
        BENCHMARKS=none NIAH_BENCHMARKS=none bash majob.sh "${train_config}" 2>&1 | tee "${run_dir}/${mode}.log"
    else
        LOGKV_EVAL_SHARED_PREFILL=1 LIMIT=16 \
            DIAG_ARGS='--config_overrides {"block_size":263168,"rope_adjustments":{"factor":8.0,"beta_fast":32,"beta_slow":1,"original_max_seq_len":32768}}' \
            EVAL_BARRIER_TAG="${run_id}_${mode}" \
            EVAL_RESULT_BASENAME="${run_id}_${mode}.json" \
            EVAL_RESULTS_CACHE_FILE="${run_dir}/${mode}_samples.json" \
            bash eval.sh "${config}" longbench2_code none 2>&1 | tee "${run_dir}/${mode}.log"
    fi
done

for mode in baseline skip_empty; do
    echo "===== ${mode} ====="
    if [[ $1 == train ]]; then
        grep 'Time (slowest rank)' "${run_dir}/${mode}.log" | tail -n 2
    else
        grep 'Loglikelihood wall time' "${run_dir}/${mode}.log"
    fi
done
