#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: bash niah_diag.sh TASK [gi|oracle|paired|retention|span|span-paired|span-mean|alpha-sweep|re-center|pool-replay-smoke|pool-replay|dense|dense-answer] [--checkpoint DIR] [--checkpoint-alias DIR] [--save-pool-trace] [--check]." >&2
    exit 1
}

[[ $# -ge 1 ]] || usage
TASK=$1
shift
MODE=
CHECK=
CHECKPOINT_ALIAS=
SAVE_POOL_TRACE=
if [[ $# -gt 0 && $1 != --* ]]; then
    MODE=$1
    shift
fi
NIAH_CHECKPOINT=${NIAH_CHECKPOINT:-/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k}
while [[ $# -gt 0 ]]; do
    case $1 in
        --check)
            CHECK=--check
            shift
            ;;
        --save-pool-trace)
            SAVE_POOL_TRACE=--save-pool-trace
            shift
            ;;
        --checkpoint|--checkpoint-alias)
            if [[ $# -lt 2 || -z $2 || $2 == --* ]]; then
                echo "ERROR: $1 requires a directory path." >&2
                exit 1
            fi
            if [[ $1 == --checkpoint-alias ]]; then
                CHECKPOINT_ALIAS=$2
            else
                NIAH_CHECKPOINT=$2
                # Relative CLI paths are relative to the caller, before entering the repo.
                if [[ ${NIAH_CHECKPOINT} != /* ]]; then
                    NIAH_CHECKPOINT="${PWD}/${NIAH_CHECKPOINT}"
                fi
            fi
            shift 2
            ;;
        *) usage ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${TASK}:${MODE}" in
    niah_single_2:|niah_single_2:gi|niah_single_2:paired) TASK_NAME=numbers ;;
    niah_single_3:|niah_single_3:gi|niah_single_3:paired) TASK_NAME=uuid ;;
    niah_multikey_1:oracle|niah_multikey_1:paired|niah_multikey_1:retention|niah_multikey_1:span|niah_multikey_1:span-paired|niah_multikey_1:span-mean|niah_multikey_1:alpha-sweep|niah_multikey_1:re-center) TASK_NAME=multikey_1 ;;
    niah_multikey_1:pool-replay-smoke|niah_multikey_1:pool-replay) TASK_NAME=multikey_1 ;;
    babilong_qa2_32k:oracle|babilong_qa2_32k:dense|babilong_qa2_32k:dense-answer) TASK_NAME=babilong_qa2 ;;
    *) echo "Use gi for numbers or UUID, paired for numbers, UUID or multikey, oracle for multikey or QA2, retention, a span mode, alpha-sweep, re-center or pool replay for multikey, and dense or dense-answer for QA2." >&2
       exit 1 ;;
esac

set --
RESULT="${NIAH_CHECKPOINT}/evaluate/first_merge_32k_${TASK_NAME}"
if [[ ${MODE} == gi ]]; then
    set -- --compare-copy-gain --samples "${NIAH_SAMPLES:-16}"
    RESULT="${RESULT}_gi"
elif [[ ${MODE} == oracle ]]; then
    set -- --oracle-evidence --samples "${NIAH_SAMPLES:-32}"
    RESULT="${RESULT}_oracle"
    NIAH_FAILURES=${NIAH_FAILURES:-8}
elif [[ ${MODE} == paired ]]; then
    SAMPLES=16
    if [[ ${TASK_NAME} == multikey_1 ]]; then SAMPLES=32; fi
    set -- --generate-copy-gain --samples "${NIAH_SAMPLES:-${SAMPLES}}"
    RESULT="${RESULT}_paired"
elif [[ ${MODE} == retention ]]; then
    set -- --generate-copy-gain --multikey-retention --samples 32
    RESULT="${RESULT}_retention"
elif [[ ${MODE} == span ]]; then
    set -- --multikey-span --samples 32
    RESULT="${RESULT}_span"
elif [[ ${MODE} == span-paired ]]; then
    set -- --multikey-span-paired --samples 64
    RESULT="${RESULT}_span_paired"
elif [[ ${MODE} == span-mean ]]; then
    set -- --multikey-span-mean --samples 64
    RESULT="${RESULT}_span_mean"
elif [[ ${MODE} == alpha-sweep ]]; then
    set -- --multikey-alpha-sweep --samples 32
    RESULT="${RESULT}_alpha_sweep"
elif [[ ${MODE} == re-center ]]; then
    set -- --multikey-recenter --samples 32
    RESULT="${RESULT}_recenter"
elif [[ ${MODE} == pool-replay-smoke ]]; then
    set -- --multikey-recenter --samples 32 --copy-pool-replay smoke
    RESULT="${RESULT}_pool_replay_smoke"
elif [[ ${MODE} == pool-replay ]]; then
    set -- --multikey-recenter --samples 32 --copy-pool-replay full
    RESULT="${RESULT}_pool_replay"
elif [[ ${MODE} == dense ]]; then
    set -- --qa2-dense --samples "${NIAH_SAMPLES:-8}"
    RESULT="${RESULT}_dense"
elif [[ ${MODE} == dense-answer ]]; then
    set -- --qa2-dense --qa2-answer-cue --samples 8
    RESULT="${RESULT}_dense_answer"
elif [[ -n ${NIAH_SAMPLES:-} ]]; then
    set -- --samples "${NIAH_SAMPLES}"
fi
NIAH_OUT="${RESULT}${NIAH_OUTPUT_TAG:+_${NIAH_OUTPUT_TAG}}.jsonl"
export LOGKV_EVAL_PREFILL_CHUNK=0
export PYTHONUNBUFFERED=1
NIAH_ARGS=(
    unused/niah_surprisal.py
    --config exp/qwen8b-32k/eval_ulysses_k12_reference.yaml
    --checkpoint "${NIAH_CHECKPOINT}"
    --trace-first-merge --tasks "${TASK}" --length 32768
    "$@" --failures "${NIAH_FAILURES:-2}" --out "${NIAH_OUT}"
)
if [[ -n ${CHECKPOINT_ALIAS} ]]; then
    NIAH_ARGS+=(--checkpoint-alias "${CHECKPOINT_ALIAS}")
fi
if [[ -n ${SAVE_POOL_TRACE} ]]; then
    NIAH_ARGS+=("${SAVE_POOL_TRACE}")
fi
if [[ ${CHECK} == --check ]]; then
    unset NIAH_EXPECTED_NODES NIAH_EXPECTED_NODE_RANK
    exec env RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 bash diag.sh "${NIAH_ARGS[@]}" --device cpu --check-only
fi

source ./modelarts_nodes.sh
if [[ -z ${NIAH_MASTER_PORT:-} ]]; then
    MASTER_PORT=${MASTER_PORT:-6000}
    if [[ ! ${MASTER_PORT} =~ ^[1-9][0-9]{0,4}$ ]] || (( MASTER_PORT > 65533 )); then
        echo "MASTER_PORT must be within 1..65533 when deriving NIAH_MASTER_PORT." >&2
        exit 1
    fi
    NIAH_MASTER_PORT=$((MASTER_PORT + 2))
fi
if [[ ! ${NIAH_MASTER_PORT} =~ ^[1-9][0-9]{0,4}$ ]] || (( NIAH_MASTER_PORT > 65535 )); then
    echo "NIAH_MASTER_PORT must be within 1..65535." >&2
    exit 1
fi
export NIAH_EXPECTED_NODES=${NUM_NODES}
export NIAH_EXPECTED_NODE_RANK=${NODE_RANK}

echo "NIAH task=${TASK}, mode=${MODE:-screen}, node index=${NODE_INDEX}, rank=${NODE_RANK}/${NUM_NODES}"
echo "NIAH rendezvous: ${MASTER_ADDR}:${NIAH_MASTER_PORT}"
echo "Checkpoint: ${NIAH_CHECKPOINT}"
echo "Output: ${NIAH_OUT}"

# One coordinator per node discovers and starts the node's local GPU workers.
exec bash diag.sh --torchrun \
    --nnodes "${NUM_NODES}" --node_rank "${NODE_RANK}" --nproc_per_node 1 \
    --rdzv_backend static --rdzv_endpoint "${MASTER_ADDR}:${NIAH_MASTER_PORT}" \
    "${NIAH_ARGS[@]}" --devices auto
