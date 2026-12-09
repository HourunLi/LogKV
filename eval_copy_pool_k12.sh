#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "$#:${1:-}:${2:-}" in
    2:0:per_token|2:1024:per_token|2:1024:random|2:1024:span) ;;
    *) echo "Usage: bash eval_copy_pool_k12.sh {0 per_token|1024 per_token|1024 random|1024 span}" >&2; exit 2 ;;
esac

# Let eval.sh discover the allocation and read the evaluation recipe from YAML.
unset GPUS_PER_NODE LITGPT_EXPECTED_WORLD_SIZE LOGKV_EVAL_PREFILL_CHUNK DIAG_ARGS
unset EVAL_LENGTHS EVAL_SUITES EVAL_MAIN NIAH_ONLY LIMIT LONG_EVAL_LIMIT YARN_MODE REPAIR_HF_CACHE
export EVAL_CHECKPOINT_DIR=/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k
tag="ulysses_copy_pool_k12_p${1}_${2}"
export EVAL_BARRIER_TAG="${tag}"
export EVAL_RESULT_BASENAME="eval_results_p${1}_${2}.json"
export EVAL_RESULTS_CACHE_FILE="${EVAL_CHECKPOINT_DIR}/evaluate/${tag}/eval_results_cache_${MA_VJ_NAME:-local}.json"
exec bash eval.sh "exp/qwen8b-32k/eval_${tag}.yaml"
