#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

before_rope=de2cf06edfac89c3bc38285afd5f3ddc1c54e395
after_rope=3159da6a88490a10a3ff03ee6b022b25ac476ecf
after_beta=51bcc72dd369b01696292ea22249d8f756a8a479
mode=${1:-}
case "${mode}" in
    rope-eval) base=${before_rope}; candidate=${after_rope} ;;
    beta-train|beta-eval) base=${after_rope}; candidate=${after_beta} ;;
    *) echo "Usage: bash $0 {rope-eval|beta-train|beta-eval}" >&2; exit 2 ;;
esac

source ./modelarts_nodes.sh
if [[ ${NUM_NODES} != 1 ]]; then
    echo "ERROR: Run this A/B in a single-node 8-GPU job." >&2
    exit 1
fi
if ! git cat-file -e "${base}^{commit}" 2>/dev/null || ! git cat-file -e "${candidate}^{commit}" 2>/dev/null; then
    # ModelArts may have checked out a shallow copy.
    remote=$(git config --get branch.Ulysses.remote || echo origin)
    git fetch --no-tags "${remote}" "${base}" "${candidate}"
fi
if [[ ${mode} != beta-train && -n ${EVAL_CHECKPOINT_DIR:-} ]]; then
    export EVAL_CHECKPOINT_DIR
    EVAL_CHECKPOINT_DIR=$(cd -- "${EVAL_CHECKPOINT_DIR}" && pwd -P)
fi

run_dir=$(mktemp -d "${PWD}/logkv_ab_${mode}.XXXXXX")
run_id=${run_dir##*/}
echo "A/B outputs: ${run_dir}"
export GPUS_PER_NODE=8 LITGPT_EXPECTED_WORLD_SIZE=8 LOGKV_ROUTE_OVERLAP=0
export LOGKV_SKIP_EMPTY_SHARED_TIER=1 EVAL_LENGTHS=none NIAH_ONLY=0
unset LOGKV_PREFILL_PROFILE_DIR LOGKV_CACHE_DIAGNOSTICS REPAIR_HF_CACHE DIAG_ARGS

run_variant() (
    side=$1
    commit=$2
    echo "===== ${mode}: ${side} ${commit} ====="
    git worktree add --detach "${run_dir}/source-${side}" "${commit}"
    cd -- "${run_dir}/source-${side}"
    config="${run_dir}/${side}.yaml"
    if [[ ${mode} == beta-train ]]; then
        cat > "${config}" <<EOF
config: "${PWD}/exp/qwen8b-32k/arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml"
expid: "${run_id}_${side}"
save_path: "${run_dir}/${side}"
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
        BENCHMARKS=none NIAH_BENCHMARKS=none bash majob.sh "${config}" 2>&1 | tee "${run_dir}/${side}.log"
    else
        cat > "${config}" <<EOF
config: "${PWD}/exp/qwen8b-32k/eval_ulysses_k24_copy_pool.yaml"
output_path: "${run_dir}/${side}"
config_overrides: {block_size: 263168, rope_adjustments: {factor: 8.0, beta_fast: 32, beta_slow: 1, original_max_seq_len: 32768}}
EOF
        LOGKV_EVAL_SHARED_PREFILL=1 LIMIT=16 EVAL_BARRIER_TAG="${run_id}_${side}" \
            EVAL_RESULTS_CACHE_FILE="${run_dir}/${side}_samples.json" \
            bash eval.sh "${config}" longbench2_code none 2>&1 | tee "${run_dir}/${side}.log"
    fi
)

run_variant A "${base}"
if [[ ${mode} != beta-train ]]; then
    # Pin B to A's actual weights, including when eval.sh selects a step_* directory.
    export EVAL_CHECKPOINT_DIR
    EVAL_CHECKPOINT_DIR=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint_dir"])' \
        "${run_dir}/A"/eval_results_*.json)
fi
run_variant B "${candidate}"

python3 - "${run_dir}" "${mode}" "${base}" "${candidate}" <<'PY' | tee "${run_dir}/summary.txt"
import json
import math
from pathlib import Path
import re
import sys

folder, mode, base, candidate = sys.argv[1:]
root = Path(folder)
sides = ("A", "B")
logs = {side: (root / f"{side}.log").read_text() for side in sides}


def one_match(side, pattern):
    matches = re.findall(pattern, logs[side], re.MULTILINE)
    if len(matches) != 1:
        raise SystemExit(f"Expected one match for {pattern!r} in {side}.log, found {len(matches)}")
    return matches[0]


print(f"{mode} | A {base[:8]} vs B {candidate[:8]} | empty shared tier skipped")
if mode == "beta-train":
    for pattern in (r"Training checkpoint source .+: (.+)$", r"Ulysses block selection: (.+)$"):
        a, b = (one_match(side, pattern) for side in sides)
        if a != b:
            raise SystemExit(f"Training input mismatch: {a!r} vs {b!r}")
        print(a)

    losses = {}
    times = {}
    for side in sides:
        metrics = (root / side / "training_metrics.jsonl").read_text().splitlines()
        steps = [json.loads(line) for line in metrics]
        if [r["step"] for r in steps] != [1, 2, 3] or any(
            r["world_size"] != 8 or r["train/samples"] != 1 for r in steps
        ):
            raise SystemExit(f"Expected three 8-GPU steps of one sample each in run {side}")
        losses[side] = [float(one_match(side, rf"\| Step {step} \| .*?\bloss: (\S+) \|.*Time \(slowest rank\)"))
                        for step in (1, 2, 3)]
        if not all(math.isfinite(loss) for loss in losses[side]):
            raise SystemExit(f"Non-finite BF16 training loss in run {side}")
        times[side] = sum(r["train/step_time_s"] for r in steps[1:])
    print("BF16 training loss (four decimal places in launcher logs)")
    for step, (a, b) in enumerate(zip(losses["A"], losses["B"]), 1):
        print(f"  step {step}: A {a:.4f}, B {b:.4f}, |delta| {abs(a - b):.4f}")
    timing = "Slowest-rank wall time, steps 2+3"
else:
    samples = {}
    times = {}
    checkpoints = {}
    for side, commit in zip(sides, (base, candidate)):
        report, = (root / side).glob("eval_results_*.json")
        result = json.loads(report.read_text())
        if (result["git_commit"], result["ulysses_size"], result["eval_prefill_chunk"]) != (commit, 1, 32768):
            raise SystemExit(f"Unexpected eval commit, Ulysses size or prefill chunk in run {side}")
        checkpoints[side] = result["checkpoint_dir"]
        times[side] = float(one_match(side, r"Loglikelihood wall time: ([\d.]+)s \(64 requests, shared prefill=1\)"))
        rows = json.loads((root / f"{side}_samples.json").read_text())["samples"]["longbench2_code"]
        samples[side] = {row["doc_id"]: row for row in rows}
        if len(rows) != 16 or len(samples[side]) != 16:
            raise SystemExit(f"Expected 16 distinct LongBench v2 code questions in run {side}")

    if checkpoints["A"] != checkpoints["B"] or samples["A"].keys() != samples["B"].keys():
        raise SystemExit("Evaluation checkpoint or question IDs differ")
    errors = []
    greedy_flips = answer_flips = 0
    for doc_id, a in samples["A"].items():
        b = samples["B"][doc_id]
        if (a["arguments"], a["target"]) != (b["arguments"], b["target"]):
            raise SystemExit(f"Prompt or target differs for doc_id={doc_id}")
        x, y = a["filtered_resps"], b["filtered_resps"]
        if len(x) != 4 or len(y) != 4 or not all(math.isfinite(row[0]) for row in x + y):
            raise SystemExit(f"Expected four finite option scores for doc_id={doc_id}")
        errors.extend(abs(u[0] - v[0]) for u, v in zip(x, y))
        greedy_flips += sum(u[1] != v[1] for u, v in zip(x, y))
        answer_flips += max(range(4), key=lambda i: x[i][0]) != max(range(4), key=lambda i: y[i][0])
    print(f"Checkpoint: {checkpoints['A']}")
    print(f"BF16 eval: max |delta log-prob| {max(errors):.8g}, "
          f"greedy flips {greedy_flips}/64, answer flips {answer_flips}/16")
    timing = "Loglikelihood wall time"

if not all(math.isfinite(t) and t > 0 for t in times.values()):
    raise SystemExit("A/B wall times must be finite and positive")
print(f"{timing}: A {times['A']:.3f}s, B {times['B']:.3f}s, speedup {times['A'] / times['B']:.3f}x")
PY
