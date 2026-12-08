#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

source ./modelarts_nodes.sh
if [[ ${NUM_NODES} != 1 ]]; then
    echo "ERROR: Run this A/B in a single-node 8-GPU job." >&2
    exit 1
fi

config=exp/qwen8b-32k/eval_ulysses_k24_copy_pool.yaml
run_dir=$(mktemp -d "${PWD}/shared_prefill_ab.XXXXXX")
run_id=${run_dir##*/}
echo "A/B logs and sample results: ${run_dir}"

export GPUS_PER_NODE=8 LITGPT_EXPECTED_WORLD_SIZE=8
export EVAL_LENGTHS=none LIMIT=16 NIAH_ONLY=0
export LOGKV_ROUTE_OVERLAP=0
unset LOGKV_PREFILL_PROFILE_DIR REPAIR_HF_CACHE
# Match the standard 256K pass while selecting a single LongBench v2 subtask.
export DIAG_ARGS='--config_overrides {"block_size":263168,"rope_adjustments":{"factor":8.0,"beta_fast":32,"beta_slow":1,"original_max_seq_len":32768}}'

for mode in baseline shared; do
    shared_prefill=0
    if [[ ${mode} == shared ]]; then
        shared_prefill=1
    fi
    LOGKV_EVAL_SHARED_PREFILL="${shared_prefill}" \
        EVAL_BARRIER_TAG="${run_id}_${mode}" \
        EVAL_RESULT_BASENAME="${run_id}_${mode}.json" \
        EVAL_RESULTS_CACHE_FILE="${run_dir}/${mode}_samples.json" \
        bash eval.sh "${config}" longbench2_code none 2>&1 | tee "${run_dir}/${mode}.log"
done

grep 'Loglikelihood wall time' "${run_dir}/baseline.log" "${run_dir}/shared.log"
