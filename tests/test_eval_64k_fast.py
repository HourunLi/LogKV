"""Exercise the efficiency runner with the real YAML and synthetic RULER results."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from test_long_eval_plan import ROOT, _launcher, _overrides, plan_module


@pytest.mark.parametrize("length,width", [(65536, "354"), (262144, "357")])
def test_flush4k_launch(tmp_path, length, width):
    launches = []
    env = dict(EVAL_MAIN="0", EVAL_LENGTHS=f"{length // 1024}k", EVAL_SUITES="ruler", LIMIT="2")
    for name, size in (("eval_ablation_dh_exact_first_all_on_demand", "2048"), ("eval_dh_on_demand_flush4k", "4096")):
        done, passes = _launcher(tmp_path, ROOT / "exp/qwen8b-32k" / f"{name}.yaml", env=env)
        assert done.returncode == 0, done.stderr
        (entry,) = passes
        assert entry[3].split(",") == plan_module.ruler_tasks(length) and entry[4] == f"[{length}]"
        assert _overrides(entry[1])["rope_adjustments"]["factor"] == length // 32768
        assert _overrides(entry[1])["block_size"] == length + 1024 and entry[1].endswith("--limit 2")
        args = entry[-1].split()
        flags = dict(zip(args[::2], args[1::2], strict=True))
        for k in ("recent_size", "prefill_block", "semantic_flush_granularity"):
            assert flags.pop("--log_kv_" + k) == size
        assert flags["--log_kv_alpha_exact_tokens"] == "2048"
        assert flags["--log_kv_B_prime"] == width and flags["--log_kv_sink_tokens"] == "16"
        assert flags["--eval_prefill_chunk"] == "32768" and flags["--ulysses_size"] == "1"
        launches.append((entry[1:-1], flags))
    assert launches[0] == launches[1]
    if length == 262144:
        done, passes = _launcher(tmp_path, ROOT / "exp/qwen8b-32k/eval_full_dense.yaml", env=env)
        assert done.returncode == 0, done.stderr
        (dense,) = passes
        assert dense[1:-1] == launches[0][0] and "--log_kv_dense_mode true" in dense[-1]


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
    for arm in ("fast", "kernels", "flush4k"):
        (tmp_path / f"{arm}.json").write_text(json.dumps(_result(arm, 65536, failure)))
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


def _result(arm, length, failure=""):
    external = arm in ("chunkkv", "kvzip", "h2o")
    rows, samples, means = [], {}, {}
    for task in plan_module.ruler_tasks(length):
        changed = arm == "flush4k" and task == "ruler_vt"
        samples[task] = [dict(doc_id=i, target_hash="abc", prompt_hash=task + str(i),
                              **{str(length): float(changed and i)}) for i in range(2)]
        means[task] = {f"{length},none": float(changed) / 2}
        for i in (0, 1):
            row = dict(sample_id=f"rank0|task={task}|doc={i}", rank=0, prompt_len=length - 536, generated_tokens=3,
                       decode_tokens=2, prefill_time_s=2 if i else 500, decode_time_s=.1,
                       peak_memory_allocated_bytes=2**30 if i else 2**31)
            if not external:
                row.update(generated_token_sha256=("d" if changed and i else "c") * 64,
                           prompt_token_sha256=("b" if changed and failure == "prompt" else "a") * 64)
            rows.append(row)
    budget = dict(dense_reference_window_tokens=length + 1024,
                  persistent_cache_bytes=3984536448 if length == 65536 else 5475040128)
    report = dict(generate_until=rows, world_size=1, inference_mlp_chunk_size=2048)
    data = dict(metadata={"max_seq_lengths": [length]}, checkpoint_dir="Base", cache_budget=budget,
                inference_metrics=report, results=dict(samples=samples, results=means))
    if external:
        stage = dict(limit=2, config_overrides=dict(rope_adjustments=dict(factor=8), block_size=263168))
        data.update(model_backend=arm, resolved_eval={"stage": stage})
        if arm == "chunkkv":
            budget.update(method="ChunkKV", query_visibility="query_agnostic", reference_logkv_bytes=5475040128,
                          persistent_cache_bytes=5474949408)
        elif arm == "h2o":
            data["query_visibility"] = "query_agnostic"
            data["resolved_eval"]["evaluated_model"] = {"weight_role": "base"}
            plan = dict(score_dtype="float32", score_slots_per_layer=34808, kv_slots_per_layer=36856,
                        prefill_chunk_size=2048)
            budget.update(method="H2O", reference_logkv_bytes=5474874240, persistent_cache_bytes=5474737152,
                          cache_plan=plan)
        else:
            budget.update(method="KVzip", reference_logkv_bytes=5474874240, persistent_cache_bytes=5474746368)
        return data
    data.update(ulysses_size=1, log_kv_dense_mode=arm == "fullkv")
    if arm == "fullkv":
        budget["persistent_cache_bytes"] = 38805700608
        report.update(launched_logkv_kernels=[], requested_logkv_optimizations=[])
        return dict(data, eval_prefill_chunk=2048)
    fast = ["LOGKV_" + k for k in ("EVAL_SHARED_POS", "PREFILL_PAGE_PLAN", "ALPHA_PREFETCH_K_ONLY",
                                   "FUSED_LADDER_READ", "FUSED_LADDER_MOVE", "DECODE_GQA")]
    active = [] if arm == "fast" else ["LOGKV_DIRECT_PAGE_PACK", "LOGKV_FUSED_LADDER_STORE", "LOGKV_FUSED_DECODE_REDUCE"]
    size = 4096 if arm == "flush4k" else 2048
    flags = fast + active + (["LOGKV_COMPACT_RECENT"] if arm == "flush4k" else [])
    report.update(launched_logkv_kernels=[] if failure == "kernel" else active, requested_logkv_optimizations=flags)
    data.update(checkpoint_dir="DH", log_kv_ablation="dh_exact_first_all_on_demand",
                log_kv_B_prime=354 if length == 65536 else 357, eval_prefill_chunk=32768, log_kv_recent_size=size,
                log_kv_prefill_block=size, log_kv_semantic_flush_granularity=size, log_kv_sink_tokens=16,
                log_kv_alpha_exact_tokens=2048)
    return data


ARMS_256K = ("fullkv", "chunkkv", "kvzip", "kernels", "flush4k", "h2o")


@pytest.fixture
def run_256k(tmp_path):
    script = (ROOT / "eval_64k_fast.sh").read_text()
    (tmp_path / "run.sh").write_text(script.replace(
        "/home/ma-user/work/bucket-pangu-green/lihourun/efficiency/256k/compare_n2", "$PWD/results"))
    shutil.copy(ROOT / "long_eval_plan.py", tmp_path)
    for arm in ARMS_256K:
        (tmp_path / f"{arm}.json").write_text(json.dumps(_result(arm, 262144)))
    launcher = """set -eu
arm=$(basename "$EVAL_OUTPUT_ROOT")
folder="$EVAL_OUTPUT_ROOT"
[[ $GPUS_PER_NODE == 1 && $MA_NUM_GPUS == 1 && $MA_NUM_HOSTS == 1 && $LIMIT == 2 ]]
[[ $EVAL_LENGTHS == 256k && $EVAL_SUITES == ruler && $EVAL_MAIN == 0 && $EVAL_OVERWRITE == 1 ]]
[[ -z ${LOGKV_PREFILL_PROFILE_DIR-} && $LOGKV_EVAL_TOKEN_HASH == 1 ]]
[[ -z ${EVAL_CHECKPOINT_DIR-} && -z ${EVAL_TOKENIZER_DIR-} ]]
case "$arm" in
    fullkv) [[ $1 == */eval_full_dense.yaml && $LOGKV_EVAL_FAST == 0 ]] ;;
    chunkkv)
        [[ $PWD == "$BASELINE_ROOT/chunkKV" && $* == "--model-size 8b --no-main --yarn-mode per_length --logkv-budget-result $BASELINE_ROOT/results/dh-budget-256k.json --lengths 256k --suites ruler --limit 2 --long-limit 2 --output $folder" ]]
        folder+=/query_agnostic/matched-dh-budget-256k ;;
    kvzip) [[ $PWD == "$BASELINE_ROOT/KVzip" && $* == "configs/kvzip_8b.yaml --lengths 256k --suites ruler --limit 2 --long-limit 2 --output $folder" ]] ;;
    h2o)
        [[ $PWD == "$BASELINE_ROOT/H2O" && $* == "configs/h2o_8b.yaml --lengths 256k --suites ruler --limit 2 --long-limit 2 --output $folder" ]]
        [[ $CUDA_VISIBLE_DEVICES == 5 && $MAIN_EVAL_MASTER_PORT == 29630 && $NIAH_EVAL_MASTER_PORT == 29631 ]]
        if [[ ${FAIL_H2O:-0} == 1 ]]; then exit 7; fi ;;
    kernels) [[ $1 == */eval_ablation_dh_exact_first_all_on_demand.yaml && $LOGKV_COMPACT_RECENT == 0 && $LOGKV_DIRECT_PAGE_PACK == 1 ]] ;;
    flush4k) [[ $1 == */eval_dh_on_demand_flush4k.yaml && $LOGKV_COMPACT_RECENT == 1 && $LOGKV_DIRECT_PAGE_PACK == 1 ]] ;;
esac
echo "$CUDA_VISIBLE_DEVICES $MAIN_EVAL_MASTER_PORT $NIAH_EVAL_MASTER_PORT" > "$BASELINE_ROOT/$arm.started"
mkdir -p "$folder/long256k/niah"
cp "$BASELINE_ROOT/$arm.json" "$folder/long256k/niah/eval_results.json"
"""
    for name in ("eval.sh", "chunkKV/majob.sh", "KVzip/majob.sh", "H2O/majob.sh"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(launcher)
    (tmp_path / "H2O/configs").mkdir()
    (tmp_path / "H2O/configs/h2o_8b.yaml").touch()
    env = dict(os.environ, PYTHON_BIN=sys.executable, BASELINE_ROOT=str(tmp_path), MA_NUM_GPUS="8",
               LOGKV_PREFILL_PROFILE_DIR="bad", EVAL_CHECKPOINT_DIR="wrong", EVAL_TOKENIZER_DIR="wrong",
               LOGKV_DIRECT_PAGE_PACK="0")

    def run(mode, **overrides):
        return subprocess.run(["bash", "run.sh", mode], cwd=tmp_path, env={**env, **overrides},
                              capture_output=True, text=True, timeout=20)

    return run


def test_compare_256k(tmp_path, run_256k):
    done = run_256k("--compare-256k")
    assert done.returncode == 0, (done, [(p.name, p.read_text()) for p in (tmp_path / "results").glob("*.log")])
    for i, arm in enumerate(ARMS_256K):
        assert (tmp_path / f"{arm}.started").read_text().split() == [str(i), str(29620 + 2 * i), str(29621 + 2 * i)]
    root = tmp_path / "results"
    assert json.loads((root / "dh-budget-256k.json").read_text())["cache_budget"] == {
        "dense_reference_window_tokens": 263168, "dense_persistent_cache_bytes": 38805700608,
        "persistent_cache_bytes": 5475040128}
    assert "Matched 24 prompts" in done.stdout and "Mean12" in done.stdout and "SQuAD" not in done.stdout
    assert "CPT (kernels, flush4k) DH" in done.stdout and "Base (fullkv, chunkkv, kvzip, h2o)" in done.stdout
    assert "fullkv 12 1.00000 36.14062 2.00000 130804.00 50.00000 24" in done.stdout
    assert "h2o 12 1.00000 5.09875 2.00000 130804.00 50.00000 24" in done.stdout
    assert "h2o 0.00 0.00 0.00 0.00 0.00" in done.stdout
    assert "kernels->flush4k 1 1 0 +4.17 1.000x 1.000x 22 1.000x" in done.stdout
    replay = run_256k("--report-256k", BASELINE_ROOT="missing")
    assert replay.returncode == 0 and done.stdout.endswith(replay.stdout)
    kernels = root / "kernels/long256k/niah/eval_results.json"
    kernels.write_text(json.dumps(dict(_result("kernels", 262144), checkpoint_dir="Base")))
    assert "expected CPT weights" in run_256k("--report-256k").stderr
    shutil.copy(tmp_path / "kernels.json", kernels)
    path = root / "kvzip/long256k/niah/eval_results.json"
    for failure in ("prompt", "budget", "missing"):
        bad = _result("kvzip", 262144)
        if failure == "prompt":
            bad["results"]["samples"]["ruler_vt"][0]["prompt_hash"] = "other"
        elif failure == "budget":
            bad["cache_budget"]["persistent_cache_bytes"] += 1
        else:
            bad["inference_metrics"]["generate_until"].pop()
        path.write_text(json.dumps(bad))
        invalid = run_256k("--report-256k")
        assert invalid.returncode and "Peak_GiB" not in invalid.stdout
    stale = run_256k("--compare-256k")
    assert stale.returncode and "fullkv on GPU 0 failed" in stale.stderr
    assert "Incomplete 256K run" in run_256k("--report-256k").stderr


@pytest.mark.parametrize("legacy", [True, False])
def test_h2o_only_and_retry(tmp_path, run_256k, legacy):
    root = tmp_path / "results"
    # An H2O failure must leave all five existing results usable without launching them again.
    failed = run_256k("--compare-256k", FAIL_H2O="1")
    assert failed.returncode == 7 and "h2o on GPU 5 failed" in failed.stderr
    assert "Incomplete H2O run" in run_256k("--report-256k").stderr
    assert (root / "launch.status").read_text().strip() == "complete"
    if legacy:
        (root / "h2o.status").unlink()  # Previously published five-arm runs have no H2O marker.
        old = run_256k("--report-256k")
        assert old.returncode == 0 and "fullkv 12 " in old.stdout and "\nh2o " not in old.stdout
    for name in ("eval.sh", "chunkKV/majob.sh", "KVzip/majob.sh"):
        (tmp_path / name).unlink()
    added = run_256k("--h2o-256k")
    assert added.returncode == 0 and "GPU 5 h2o " in added.stdout and added.stdout.count("GPU ") == 1
    assert "fullkv 12 " in added.stdout and "h2o 12 " in added.stdout
    assert added.stdout.endswith(run_256k("--report-256k").stdout)
    h2o = root / "h2o/long256k/niah/eval_results.json"
    other = _result("h2o", 262144)
    other["results"]["samples"]["ruler_vt"][0]["prompt_hash"] = "other"
    h2o.write_text(json.dumps(other))
    mismatch = run_256k("--report-256k")
    assert mismatch.returncode and "prompts or targets differ" in mismatch.stderr and "Peak_GiB" not in mismatch.stdout
    shutil.copy(tmp_path / "h2o.json", h2o)
    stale = run_256k("--h2o-256k")
    assert stale.returncode and "Incomplete H2O run" in run_256k("--report-256k").stderr
    assert (root / "launch.status").read_text().strip() == "complete"


def test_h2o_while_five_jobs_are_running(tmp_path, run_256k):
    root = tmp_path / "results"
    root.mkdir()
    (root / "launch.status").write_text("running\n")
    done = run_256k("--h2o-256k")
    assert done.returncode == 0 and "H2O only" in done.stdout and "Matched" not in done.stdout
    assert (root / "launch.status").read_text() == "running\n"
    assert "Incomplete 256K run" in run_256k("--report-256k").stderr


def test_h2o_standalone(tmp_path, run_256k):
    root = tmp_path / "results"
    done = run_256k("--h2o-256k")
    assert done.returncode == 0 and "H2O only" in done.stdout and "Matched" not in done.stdout
    assert "h2o 12 " in done.stdout and "kernels->" not in done.stdout
    assert not (root / "launch.status").exists() and not (root / "dh-budget-256k.json").exists()
    assert done.stdout.endswith(run_256k("--report-256k").stdout)
    path = root / "h2o/long256k/niah/eval_results.json"
    for failure in ("scores", "kv", "checkpoint"):
        bad = _result("h2o", 262144)
        if failure == "scores":
            bad["cache_budget"]["cache_plan"]["score_dtype"] = "float16"
        elif failure == "kv":
            bad["cache_budget"]["persistent_cache_bytes"] -= 34808 * 8 * 4 * 36
        else:
            bad["resolved_eval"]["evaluated_model"]["weight_role"] = "cpt"
        path.write_text(json.dumps(bad))
        invalid = run_256k("--report-256k")
        assert invalid.returncode and "Peak_GiB" not in invalid.stdout
