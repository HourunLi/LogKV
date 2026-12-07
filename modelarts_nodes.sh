# Resolve ModelArts node count and the rank/address pair for static torchrun.
NUM_NODES=${MA_NUM_HOSTS:-${VC_WORKER_NUM:-}}
if [[ -n ${VC_WORKER_HOSTS:-} ]]; then
    IFS=, read -r -a WORKER_HOSTS <<< "${VC_WORKER_HOSTS}"
    NUM_NODES=${NUM_NODES:-${#WORKER_HOSTS[@]}}
fi
NUM_NODES=${NUM_NODES:-${GROUP_WORLD_SIZE:-1}}
if [[ ! ${NUM_NODES} =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid ModelArts node count: ${NUM_NODES}." >&2
    return 1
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
        return 1
    fi
    if [[ ! ${MASTER_INDEX} =~ ^(0|[1-9][0-9]*)$ ]] || (( MASTER_INDEX >= NUM_NODES )); then
        echo "Invalid MA_MASTER_INDEX=${MASTER_INDEX} for ${NUM_NODES} nodes." >&2
        return 1
    fi
    if [[ -n ${WORKER_HOSTS[MASTER_INDEX]:-} ]]; then
        MASTER_ADDR=${WORKER_HOSTS[MASTER_INDEX]}
    elif [[ -n ${MA_VJ_NAME:-} && -n ${MA_TASK_NAME:-} ]]; then
        MASTER_ADDR="${MA_VJ_NAME}-${MA_TASK_NAME}-${MASTER_INDEX}.${MA_VJ_NAME}"
    fi
    case "${MASTER_ADDR:-}" in
        ''|localhost|127.*|0.0.0.0|::|::1|\[::1\])
            echo "Multi-node diagnostics require a master address reachable from every node. Set VC_WORKER_HOSTS, MA_VJ_NAME and MA_TASK_NAME, or MASTER_ADDR." >&2
            return 1 ;;
    esac
    # torchrun starts the TCP store on rank 0. Put it on the advertised master node.
    NODE_RANK=$(((NODE_INDEX - MASTER_INDEX + NUM_NODES) % NUM_NODES))
fi
