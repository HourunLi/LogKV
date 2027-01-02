"""Exercise the 64K runner with the real YAML and synthetic RULER results."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from test_long_eval_plan import ROOT, _launcher, plan_module


def test_flush4k_launch(tmp_path):
    launches = []
    for name, size in (("eval_ablation_dh_exact_first_all_on_demand", "2048"), ("eval_dh_on_demand_flush4k", "4096")):
        done, passes = _launcher(tmp_path, ROOT / "exp/qwen8b-32k" / f"{name}.yaml",
                                 env=dict(EVAL_MAIN="0", EVAL_LENGTHS="64k", EVAL_SUITES="ruler", LIMIT="2"))
        assert done.returncode == 0, done.stderr
        (entry,) = passes
        assert entry[3].split(",") == plan_module.RULER and entry[4] == "[65536]"
        args = entry[-1].split()
        flags = dict(zip(args[::2], args[1::2], strict=True))
        for k in ("recent_size", "prefill_block", "semantic_flush_granularity"):
            assert flags.pop("--log_kv_" + k) == size
        assert flags["--log_kv_alpha_exact_tokens"] == "2048"
        launches.append((entry[1:-1], flags))
    assert launches[0] == launches[1]


@pytest.mark.parametrize("mode,failure", [
    ("--tune", ""), ("--tune", "prompt"), ("--tune", "kernel"),
    ("--tune-parallel", ""), ("--tune-parallel", "worker"), ("--tune-parallel", "stale"),
])
def test_tune_report(tmp_path, mode, failure):
    script = (ROOT / "eval_64k_fast.sh").read_text()
    root = next(line for line in script.splitlines() if line.startswith("root="))
    (tmp_path / "run.sh").write_text(script.replace(root, 'root="$PWD/results"'))
    shutil.copy(ROOT / "long_eval_plan.py", tmp_path)
    (tmp_path / "eval.sh").write_text("""set -e
arm=$(basename "$EVAL_OUTPUT_ROOT")
[[ $GPUS_PER_NODE == 1 && $MA_NUM_HOSTS == 1 && $LITGPT_EXPECTED_WORLD_SIZE == 1 && $LIMIT == 2 ]]
if [[ $MODE == --tune-parallel ]]; then
    echo "$CUDA_VISIBLE_DEVICES $MAIN_EVAL_MASTER_PORT $NIAH_EVAL_MASTER_PORT $EVAL_BARRIER_TAG" > "$arm.started"
    # No job may finish until all three have started.
    for i in {1..150}; do
        if [[ -f fast.started && -f kernels.started && -f flush4k.started ]]; then break; fi
        sleep 0.02
    done
    [[ -f fast.started && -f kernels.started && -f flush4k.started ]]
    echo "running $arm"
    if [[ $arm == kernels && $FAILURE == stale ]]; then exit 0; fi
else
    [[ $CUDA_VISIBLE_DEVICES == 0 && $MAIN_EVAL_MASTER_PORT == 29610 && $NIAH_EVAL_MASTER_PORT == 29611 ]]
fi
if [[ $arm == fast ]]; then [[ -z $LOGKV_DIRECT_PAGE_PACK ]]; else [[ $LOGKV_DIRECT_PAGE_PACK == 1 ]]; fi
if [[ $arm == flush4k ]]; then [[ $LOGKV_COMPACT_RECENT == 1 && $1 == *flush4k.yaml ]]; fi
mkdir -p "$EVAL_OUTPUT_ROOT/long64k/niah"
cp "$arm.json" "$EVAL_OUTPUT_ROOT/long64k/niah/eval_results.json"
if [[ $arm == kernels && $FAILURE == worker ]]; then exit 7; fi
""")
    fast = ["LOGKV_" + k for k in ("EVAL_SHARED_POS", "PREFILL_PAGE_PLAN", "ALPHA_PREFETCH_K_ONLY",
                                    "FUSED_LADDER_READ", "FUSED_LADDER_MOVE", "DECODE_GQA")]
    kernels = ["LOGKV_DIRECT_PAGE_PACK", "LOGKV_FUSED_LADDER_STORE", "LOGKV_FUSED_DECODE_REDUCE"]
    for arm in ("fast", "kernels", "flush4k"):
        active = [] if arm == "fast" else kernels
        size = 4096 if arm == "flush4k" else 2048
        flags = fast + active + (["LOGKV_COMPACT_RECENT"] if arm == "flush4k" else [])
        rows, samples, means = [], {}, {}
        for task in plan_module.RULER:
            changed = arm == "flush4k" and task == "ruler_vt"
            samples[task] = [dict(doc_id=i, target_hash="abc", **{"65536": float(changed and i)}) for i in range(2)]
            means[task] = {"65536,none": float(changed) / 2}
            for i in (0, 1):
                rows.append(dict(sample_id=f"rank0|task={task}|doc={i}", rank=0, prompt_len=65000, generated_tokens=3,
                                 decode_tokens=2, prefill_time_s=2 if i else 500, decode_time_s=.1,
                                 peak_memory_allocated_bytes=2**30, generated_token_sha256=("d" if changed and i else "c") * 64,
                                 prompt_token_sha256=("b" if changed and failure == "prompt" else "a") * 64))
        report = dict(launched_logkv_kernels=[] if failure == "kernel" else active,
                      requested_logkv_optimizations=flags, generate_until=rows)
        data = dict(log_kv_ablation="dh_exact_first_all_on_demand", log_kv_B_prime=354, log_kv_recent_size=size,
                    log_kv_prefill_block=size, log_kv_semantic_flush_granularity=size, ulysses_size=1,
                    metadata={"max_seq_lengths": [65536]}, cache_budget={"persistent_cache_bytes": 3984536448},
                    inference_metrics=report, results=dict(samples=samples, results=means))
        (tmp_path / f"{arm}.json").write_text(json.dumps(data))
    parallel = tmp_path / "results/tune_parallel_n2"
    if failure == "stale":
        prior = parallel / "kernels/long64k/niah/eval_results.json"
        prior.parent.mkdir(parents=True)
        shutil.copy(tmp_path / "kernels.json", prior)
    env = dict(os.environ, PYTHON_BIN=sys.executable, LOGKV_DIRECT_PAGE_PACK="1", MODE=mode, FAILURE=failure)
    done = subprocess.run(["bash", "run.sh", mode], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
    if mode == "--tune-parallel":
        tags = set()
        for i, arm in enumerate(("fast", "kernels", "flush4k")):
            device, main, niah, tag = (tmp_path / f"{arm}.started").read_text().split()
            assert (int(device), int(main), int(niah)) == (5 + i, 29612 + 2 * i, 29613 + 2 * i)
            assert f"GPU {5 + i} {arm} " in done.stdout
            assert tag != f"eff_dh_64k_{arm}"
            tags.add(tag)
            assert f"running {arm}" in (parallel / f"{arm}.log").read_text()
        assert len(tags) == 3
        if failure:
            assert done.returncode == (7 if failure == "worker" else 1), done
            assert "kernels on GPU 6 failed" in done.stderr
            assert "kernels.log" in done.stderr
            assert "Peak_GiB" not in done.stdout
            return
    if failure:
        assert done.returncode and failure in done.stderr, done
    else:
        assert done.returncode == 0, done.stderr
        assert "flush4k 13 1.00000 3.71089 2.00000 32500.00 50.00000 26" in done.stdout
        assert "fast->flush4k 1 1 0 +3.85 1.000x 1.000x 24 1.000x" in done.stdout
