#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "$#:${1:-}:${2:-}" in
    1:0:|1:1024:|2:1024:span) ;;
    *) echo "Usage: bash eval_copy_pool_k24_long.sh {0|1024|1024 span}" >&2; exit 2 ;;
esac

unset GPUS_PER_NODE LITGPT_EXPECTED_WORLD_SIZE LOGKV_EVAL_PREFILL_CHUNK LIMIT LONG_EVAL_LIMIT REPAIR_HF_CACHE
export EVAL_CHECKPOINT_DIR=/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k
export EVAL_LENGTHS=32k,64k,128k,256k,512k,1m
export EVAL_MAIN=0
export EVAL_SUITES=ruler,babilong,ppl,books,turns,longbench2,infinitebench
export YARN_MODE=per_length
export NIAH_ONLY=0
tag=ulysses_zero_pool_k12_checkpoint_k24_cache_probe
recipe=eval_ulysses_k12_checkpoint_k24_cache_probe
export EVAL_BARRIER_TAG="k24_long_copy_pool_$1"
export EVAL_RESULT_BASENAME="eval_results_p$1.json"
export DIAG_ARGS="--log_kv_copy_pool_tokens $1"
if [[ ${2:-} == span ]]; then
    tag=ulysses_k12_checkpoint_k24_p1024_span
    recipe="eval_${tag}"
    export EVAL_BARRIER_TAG="${tag}"
    export EVAL_RESULT_BASENAME="eval_results_p1024_span.json"
    unset DIAG_ARGS
fi
export EVAL_RESULTS_CACHE_FILE="${EVAL_CHECKPOINT_DIR}/evaluate/${tag}/eval_results_cache_p${1}_${MA_VJ_NAME:-local}.json"

echo "Transfer probe with frozen zero-pool K12 CPT weights and K24 evaluation routing (P=$1, policy=${2:-per_token})"
exec bash eval.sh "exp/qwen8b-32k/${recipe}.yaml"
