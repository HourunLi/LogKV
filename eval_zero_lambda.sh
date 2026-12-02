#!/usr/bin/env bash
# Single-node ModelArts run on eight GPUs.
set -eu
stages=(s3 s4 s5_k24 s5_k48)
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
if (( ${#devices[@]} != 8 )); then
    echo "Expected eight visible GPUs for four two-GPU evaluations" >&2
    exit 1
fi
pids=()
for i in "${!stages[@]}"; do
    stage=${stages[i]}
    port=$((6100 + 2*i))
    CUDA_VISIBLE_DEVICES="${devices[2*i]},${devices[2*i+1]}" GPUS_PER_NODE=2 LITGPT_EXPECTED_WORLD_SIZE=2 \
        MAIN_EVAL_MASTER_PORT=$port NIAH_EVAL_MASTER_PORT=$((port+1)) \
        bash eval.sh "exp/qwen8b-32k/eval_v2_${stage}_zero_lambda_128k.yaml" &
    pids+=($!)
done
status=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[i]}"; then
        echo "Evaluation failed: ${stages[i]}" >&2
        status=1
    fi
done
exit "$status"
