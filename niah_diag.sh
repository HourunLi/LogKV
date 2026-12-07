#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ $# -ne 1 ]]; then
    echo "Usage: bash niah_diag.sh {niah_single_2|niah_single_3}" >&2
    exit 1
fi
TASK=$1
case "${TASK}" in
    niah_single_2) TASK_NAME=numbers ;;
    niah_single_3) TASK_NAME=uuid ;;
    *) echo "Task must be niah_single_2 or niah_single_3." >&2
       exit 1 ;;
esac

NIAH_CHECKPOINT=${NIAH_CHECKPOINT:-/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k}
NIAH_FAILURES=${NIAH_FAILURES:-2}
NUM_NODES=${MA_NUM_HOSTS:-${VC_WORKER_NUM:-}}
if [[ -n ${VC_WORKER_HOSTS:-} ]]; then
    IFS=, read -r -a WORKER_HOSTS <<< "${VC_WORKER_HOSTS}"
    NUM_NODES=${NUM_NODES:-${#WORKER_HOSTS[@]}}
fi
NUM_NODES=${NUM_NODES:-${GROUP_WORLD_SIZE:-1}}
if [[ ! ${NUM_NODES} =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid ModelArts node count: ${NUM_NODES}." >&2
    exit 1
fi

if (( NUM_NODES == 1 )); then
    NODE_INDEX=0
    NODE_RANK=0
    MASTER_ADDR=127.0.0.1
else
    NODE_INDEX=${VC_TASK_INDEX:-${MA_TASK_INDEX:-${NODE_RANK:-${GROUP_RANK:-}}}}
    MASTER_INDEX=${MA_MASTER_INDEX:-0}
    if [[ ! ${NODE_INDEX} =~ ^(0|[1-9][0-9]*)$ ]] || (( NODE_INDEX >= NUM_NODES )); then
        echo "Invalid ModelArts node rank ${NODE_INDEX:-<unset>} for ${NUM_NODES} nodes. Set VC_TASK_INDEX, MA_TASK_INDEX, NODE_RANK or GROUP_RANK." >&2
        exit 1
    fi
    if [[ ! ${MASTER_INDEX} =~ ^(0|[1-9][0-9]*)$ ]] || (( MASTER_INDEX >= NUM_NODES )); then
        echo "Invalid MA_MASTER_INDEX=${MASTER_INDEX} for ${NUM_NODES} nodes." >&2
        exit 1
    fi
    if [[ -n ${WORKER_HOSTS[MASTER_INDEX]:-} ]]; then
        MASTER_ADDR=${WORKER_HOSTS[MASTER_INDEX]}
    elif [[ -n ${MA_VJ_NAME:-} && -n ${MA_TASK_NAME:-} ]]; then
        MASTER_ADDR="${MA_VJ_NAME}-${MA_TASK_NAME}-${MASTER_INDEX}.${MA_VJ_NAME}"
    fi
    case "${MASTER_ADDR:-}" in
        ''|localhost|127.*|0.0.0.0|::|::1|\[::1\])
            echo "Multi-node diagnostics require a master address reachable from every node. Set VC_WORKER_HOSTS, MA_VJ_NAME and MA_TASK_NAME, or MASTER_ADDR." >&2
            exit 1 ;;
    esac
    # torchrun starts the TCP store on rank 0. Put it on the advertised master node.
    NODE_RANK=$(((NODE_INDEX - MASTER_INDEX + NUM_NODES) % NUM_NODES))
fi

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
set --
if [[ -n ${NIAH_SAMPLES:-} ]]; then
    set -- --samples "${NIAH_SAMPLES}"
fi
NIAH_OUT="${NIAH_CHECKPOINT}/evaluate/first_merge_32k_${TASK_NAME}${NIAH_OUTPUT_TAG:+_${NIAH_OUTPUT_TAG}}.jsonl"
export LOGKV_EVAL_PREFILL_CHUNK=0
export PYTHONUNBUFFERED=1
export NIAH_EXPECTED_NODES=${NUM_NODES}
export NIAH_EXPECTED_NODE_RANK=${NODE_RANK}

echo "NIAH task=${TASK}, node index=${NODE_INDEX}, rank=${NODE_RANK}/${NUM_NODES}, samples=${NIAH_SAMPLES:-auto}"
echo "NIAH rendezvous: ${MASTER_ADDR}:${NIAH_MASTER_PORT}"
echo "Checkpoint: ${NIAH_CHECKPOINT}"
echo "Output: ${NIAH_OUT}"

# One coordinator per node discovers and starts the node's local GPU workers.
exec bash diag.sh --torchrun \
    --nnodes "${NUM_NODES}" --node_rank "${NODE_RANK}" --nproc_per_node 1 \
    --rdzv_backend static --rdzv_endpoint "${MASTER_ADDR}:${NIAH_MASTER_PORT}" \
    unused/niah_surprisal.py \
    --config exp/qwen8b-32k/eval_ulysses_k12_reference.yaml \
    --checkpoint "${NIAH_CHECKPOINT}" \
    --trace-first-merge --tasks "${TASK}" --devices auto \
    --length 32768 "$@" --failures "${NIAH_FAILURES}" \
    --out "${NIAH_OUT}"
