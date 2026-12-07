#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

case "$#:${1:-}" in
    1:0|1:256|1:1024) ;;
    *) echo "Usage: bash eval_copy_pool.sh {0|256|1024}" >&2; exit 2 ;;
esac

unset GPUS_PER_NODE LITGPT_EXPECTED_WORLD_SIZE
export EVAL_CHECKPOINT_DIR=/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k
export LOGKV_EVAL_PREFILL_CHUNK=0
export EVAL_LENGTHS=none
export LIMIT=32

echo "NIAH copy-pool evaluation: P=$1"
export EVAL_BARRIER_TAG="copy_pool_$1"
export EVAL_RESULT_BASENAME="eval_results_p$1.json"
export DIAG_ARGS="--log_kv_copy_pool_tokens $1"
exec bash eval.sh exp/qwen8b-32k/eval_ulysses_k12_copy_pool_32k.yaml
