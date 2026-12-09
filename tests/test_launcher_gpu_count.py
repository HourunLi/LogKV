"""Exercise launcher GPU detection without starting training or requiring CUDA."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["majob.sh", "eval.sh"])
@pytest.mark.parametrize("visible,overrides,expected", [
    (1, {}, 1), (2, {}, 2), (4, {}, 4), (8, {}, 8),
    (2, {"LOCAL_WORLD_SIZE": "8"}, 2),
    (4, {"MA_NUM_GPUS": "8"}, 4),
    (8, {"MA_NUM_GPUS": "2"}, 2),
    (4, {"GPUS_PER_NODE": "2"}, 2),
    (0, {}, None),
    (2, {"GPUS_PER_NODE": "4"}, None),
    (8, {"MA_NUM_GPUS": "2", "GPUS_PER_NODE": "4"}, None),
    (4, {"GPUS_PER_NODE": "0"}, None),
    (4, {"MA_NUM_GPUS": "0"}, None),
    (4, {"GPUS_PER_NODE": "invalid"}, None),
])
def test_launcher_selects_visible_gpus(tmp_path, script, visible, overrides, expected):
    source = (ROOT / script).read_text()
    start = source.index('GPUS_PER_NODE=$("${PYTHON_BIN}" ')
    stop = source.index('\nPY_GPU_COUNT\n) || exit 1', start) + len('\nPY_GPU_COUNT\n) || exit 1')
    # Replace only the CUDA query, keeping the real launcher selection and errors.
    (tmp_path / "torch.py").write_text(
        "import os\nfrom types import SimpleNamespace\n"
        "assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-test-mask'\n"
        "cuda = SimpleNamespace(device_count=lambda: int(os.environ['TEST_VISIBLE_GPUS']))\n"
    )
    env = {key: value for key, value in os.environ.items()
           if key not in ("GPUS_PER_NODE", "MA_NUM_GPUS", "LOCAL_WORLD_SIZE")}
    env.update(PYTHON_BIN=sys.executable, PYTHONPATH=str(tmp_path),
               TEST_VISIBLE_GPUS=str(visible), CUDA_VISIBLE_DEVICES="GPU-test-mask", **overrides)
    shell = source[start:stop] + '\nprintf "selected=%s\\n" "$GPUS_PER_NODE"'
    result = subprocess.run(["bash", "-c", shell], cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    if expected is None:
        assert result.returncode != 0
        assert "ERROR:" in result.stderr
        assert "selected=" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == f"selected={expected}"
        assert f"visible={visible}" in result.stderr
        assert f"using={expected}" in result.stderr


@pytest.mark.parametrize("explicit", [False, True])
def test_eval_starts_with_only_python3_and_custom_caches(tmp_path, explicit):
    # Exercise the real entry point through GPU detection, stopping before a model is loaded.
    python = tmp_path / ("job python" if explicit else "python3")
    python.symlink_to(sys.executable)
    (tmp_path / "dirname").symlink_to(shutil.which("dirname"))
    (tmp_path / "torch.py").write_text(
        "import os\nfrom types import SimpleNamespace\n"
        "assert os.environ['HF_HOME'] == '/shared/hf'\n"
        "assert os.environ['HF_HUB_CACHE'] == '/shared/hub'\n"
        "cuda = SimpleNamespace(device_count=lambda: 1)\n"
    )
    env = dict(PATH=str(tmp_path), HOME=str(tmp_path), PYTHONPATH=str(tmp_path),
               HF_HOME="/shared/hf", HF_HUB_CACHE="/shared/hub")
    if explicit:
        env["PYTHON_BIN"] = str(python)
    result = subprocess.run(["/bin/bash", str(ROOT / "eval.sh")], env=env,
                            capture_output=True, text=True)
    assert "GPU detection: visible=1" in result.stderr, result.stderr
    assert "ERROR: missing YAML config." in result.stdout


@pytest.mark.parametrize("task,filename,modelarts,samples,topology", [
    ("niah_single_2", "numbers", {"MA_NUM_HOSTS": "1", "MA_NUM_GPUS": "8", "VC_TASK_INDEX": "9"}, None,
     ("1", "0", "127.0.0.1:6002")),
    ("niah_single_3", "uuid", {"MA_NUM_HOSTS": "3", "MA_NUM_GPUS": "4", "VC_TASK_INDEX": "2",
                              "MA_VJ_NAME": "job", "MA_TASK_NAME": "worker", "MA_MASTER_INDEX": "0",
                              "MASTER_PORT": "6100", "NODE_RANK": "0"}, "16", ("3", "2", "job-worker-0.job:6102")),
    ("niah_single_3", "uuid", {"MA_TASK_INDEX": "1", "VC_WORKER_HOSTS": "host0,host1", "MA_MASTER_INDEX": "1",
                              "GROUP_WORLD_SIZE": "1", "NIAH_MASTER_PORT": "6200"}, None, ("2", "0", "host1:6200")),
    ("niah_single_2", "numbers", {"MA_NUM_HOSTS": "2", "VC_TASK_INDEX": "0", "VC_WORKER_HOSTS": "host0,host1",
                                 "MA_MASTER_INDEX": "1"}, None, ("2", "1", "host1:6002")),
    ("niah_single_2", "numbers", {"GROUP_WORLD_SIZE": "2", "GROUP_RANK": "1", "MASTER_ADDR": "host0",
                                 "MA_VJ_NAME": "job"}, None, ("2", "1", "host0:6002")),
])
@pytest.mark.parametrize("compare_gain", [False, True])
def test_niah_launcher_passes_selected_task_and_reuses_diag_env(tmp_path, task, filename, modelarts, samples, topology,
                                                               compare_gain):
    launcher = tmp_path / "niah_diag.sh"
    launcher.write_text((ROOT / "niah_diag.sh").read_text())
    shutil.copyfile(ROOT / "modelarts_nodes.sh", tmp_path / "modelarts_nodes.sh")
    (tmp_path / "diag.sh").write_text(
        'printf "received\\n"\n'
        'printf "%s\\n" "$PWD" "$LOGKV_EVAL_PREFILL_CHUNK" "$PYTHONUNBUFFERED" '
        '"$NIAH_EXPECTED_NODES" "$NIAH_EXPECTED_NODE_RANK" "$@"\n'
    )
    env = dict(PATH=os.environ["PATH"], NIAH_OUTPUT_TAG="test", **modelarts)
    if samples is not None:
        env["NIAH_SAMPLES"] = samples
    mode = ["gi"] if compare_gain else []
    result = subprocess.run(["bash", str(launcher), task, *mode], cwd=tmp_path.parent, env=env,
                            capture_output=True, text=True, check=True)
    root, prefill, unbuffered, nodes, node_rank, *args = result.stdout.split("received\n", 1)[1].splitlines()
    assert Path(root).resolve() == tmp_path.resolve()
    assert (prefill, unbuffered) == ("0", "1")
    assert args[0] == "--torchrun"
    assert "unused/niah_surprisal.py" in args and "--trace-first-merge" in args
    assert (nodes, node_rank) == topology[:2]
    checkpoint = "/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k"
    output = f"{checkpoint}/evaluate/first_merge_32k_{filename}{'_gi' if compare_gain else ''}_test.jsonl"
    for flag, value in (("--tasks", task), ("--devices", "auto"), ("--checkpoint", checkpoint),
                        ("--nnodes", nodes), ("--node_rank", node_rank),
                        ("--nproc_per_node", "1"), ("--failures", "2"),
                        ("--rdzv_backend", "static"), ("--rdzv_endpoint", topology[2]),
                        ("--out", output)):
        assert args[args.index(flag) + 1] == value
    assert ("--compare-copy-gain" in args) == compare_gain
    if compare_gain and samples is None:
        samples = "16"
    if samples is None:
        assert "--samples" not in args
    else:
        assert args[args.index("--samples") + 1] == samples


@pytest.mark.parametrize("args,overrides,error", [
    ([], {}, "Usage:"),
    (["invalid"], {}, "Use gi for numbers"),
    (["niah_multikey_1", "span", "--checkpoint"], {}, "--checkpoint requires a directory path"),
    (["niah_multikey_1", "span", "--checkpoint", "--check"], {}, "--checkpoint requires a directory path"),
    (["niah_multikey_1", "span", "--checkpoint-alias", "--check"], {}, "--checkpoint-alias requires a directory path"),
    (["niah_single_2"], {"MA_NUM_HOSTS": "2", "MASTER_ADDR": "host0"}, "Invalid ModelArts node rank <unset>"),
    (["niah_single_2"], {"MA_NUM_HOSTS": "2", "VC_TASK_INDEX": "0", "MA_VJ_NAME": "job"}, "require a master address"),
    (["niah_single_2"], {"MA_NUM_HOSTS": "2", "VC_TASK_INDEX": "2"}, "Invalid ModelArts node rank"),
    (["niah_single_2"], {"MA_NUM_HOSTS": "2", "VC_TASK_INDEX": "0", "MA_MASTER_INDEX": "2"}, "Invalid MA_MASTER_INDEX"),
    (["niah_single_2"], {"NIAH_MASTER_PORT": "65536"}, "NIAH_MASTER_PORT must be within"),
    (["niah_single_2"], {"MASTER_PORT": "65534"}, "MASTER_PORT must be within"),
])
def test_niah_launcher_rejects_invalid_launches(tmp_path, args, overrides, error):
    result = subprocess.run(["bash", str(ROOT / "niah_diag.sh"), *args], cwd=tmp_path,
                            env=dict(PATH=os.environ["PATH"], **overrides),
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize("options,check_only,relative", [
    (["--checkpoint", "custom weights", "--checkpoint-alias", "/training/old weights", "--check"], True, True),
    (["--check", "--checkpoint", "custom weights"], True, True),
    (["--checkpoint", "/mnt/custom weights", "--checkpoint-alias", "/training/old weights"], False, False),
    ([], False, False),
])
@pytest.mark.parametrize("mode,sample_count", [("span", "32"), ("span-mean", "64"), ("re-center", "32"),
                                              ("pool-replay-smoke", "32"), ("pool-replay", "32")])
def test_niah_launcher_uses_checkpoint_path_for_weights_and_outputs(
    tmp_path, options, check_only, relative, mode, sample_count
):
    shutil.copyfile(ROOT / "niah_diag.sh", tmp_path / "niah_diag.sh")
    shutil.copyfile(ROOT / "modelarts_nodes.sh", tmp_path / "modelarts_nodes.sh")
    (tmp_path / "diag.sh").write_text('printf "received\\n"\nprintf "%s\\n" "$@"\n')
    caller = tmp_path.parent.resolve()
    env = dict(PATH=os.environ["PATH"], MA_NUM_HOSTS="1", NIAH_CHECKPOINT="/env/default weights")
    trace_flag = ["--save-pool-trace"] if mode == "re-center" else []
    result = subprocess.run(["bash", str(tmp_path / "niah_diag.sh"), "niah_multikey_1", mode, *options, *trace_flag],
                            cwd=caller, env=env, text=True, capture_output=True, check=True)
    args = result.stdout.split("received\n", 1)[1].splitlines()
    if options:
        checkpoint = options[options.index("--checkpoint") + 1]
    else:
        checkpoint = env["NIAH_CHECKPOINT"]
    if relative:
        checkpoint = str(caller / checkpoint)
    assert args[args.index("--checkpoint") + 1] == checkpoint
    if "--checkpoint-alias" in options:
        assert args[args.index("--checkpoint-alias") + 1] == "/training/old weights"
    else:
        assert "--checkpoint-alias" not in args
    suffix = "recenter" if mode == "re-center" else mode.replace("-", "_")
    assert args[args.index("--out") + 1] == f"{checkpoint}/evaluate/first_merge_32k_multikey_1_{suffix}.jsonl"
    if mode.startswith("pool-replay"):
        assert "--multikey-recenter" in args
        assert args[args.index("--copy-pool-replay") + 1] == ("smoke" if mode.endswith("-smoke") else "full")
    elif mode == "re-center":
        assert "--multikey-recenter" in args and "--save-pool-trace" in args
        assert "--copy-pool-replay" not in args
    else:
        assert f"--multikey-{mode}" in args
    assert args[args.index("--samples") + 1] == sample_count
    assert ("--check-only" in args) == check_only
    assert ("--torchrun" in args) != check_only


@pytest.mark.parametrize("pool", ["0", "256", "1024", None])
def test_copy_pool_launcher_requires_pool_and_leaves_gpu_detection_to_eval(tmp_path, pool):
    shutil.copyfile(ROOT / "eval_copy_pool.sh", tmp_path / "eval_copy_pool.sh")
    (tmp_path / "eval.sh").write_text(
        'test -z "${GPUS_PER_NODE:-}${LITGPT_EXPECTED_WORLD_SIZE:-}" || exit 1\n'
        'printf "%s\\n" "$DIAG_ARGS" "$EVAL_RESULT_BASENAME" "$1"\n'
    )
    args = [] if pool is None else [pool]
    result = subprocess.run(["bash", "eval_copy_pool.sh", *args], cwd=tmp_path, capture_output=True, text=True,
                            env={**os.environ, "GPUS_PER_NODE": "1", "LITGPT_EXPECTED_WORLD_SIZE": "2"})
    if pool is None:
        assert result.returncode == 2 and "Usage:" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[1:] == [f"--log_kv_copy_pool_tokens {pool}", f"eval_results_p{pool}.json",
                                                 "exp/qwen8b-32k/eval_ulysses_k12_copy_pool_32k.yaml"]


@pytest.mark.parametrize("pool", ["0", "1024", "256", None])
def test_k24_long_copy_pool_launcher_passes_only_long_eval(tmp_path, pool):
    shutil.copyfile(ROOT / "eval_copy_pool_k24_long.sh", tmp_path / "eval_copy_pool_k24_long.sh")
    (tmp_path / "eval.sh").write_text(
        'test -z "${GPUS_PER_NODE:-}${LITGPT_EXPECTED_WORLD_SIZE:-}${LOGKV_EVAL_PREFILL_CHUNK:-}$LIMIT$REPAIR_HF_CACHE" || exit 1\n'
        'printf "%s\\n" "$EVAL_CHECKPOINT_DIR" "$EVAL_MAIN" "$EVAL_LENGTHS" "$EVAL_SUITES" '
        '"$NIAH_ONLY" "$DIAG_ARGS" "$EVAL_RESULT_BASENAME" "$EVAL_BARRIER_TAG" "$EVAL_RESULTS_CACHE_FILE" "$1"\n'
    )
    args = [] if pool is None else [pool]
    env = dict(os.environ, GPUS_PER_NODE="1", LITGPT_EXPECTED_WORLD_SIZE="2", LOGKV_EVAL_PREFILL_CHUNK="32768",
               LIMIT="32", NIAH_ONLY="1", EVAL_MAIN="1", EVAL_LENGTHS="none", REPAIR_HF_CACHE="1", MA_VJ_NAME="job-a")
    result = subprocess.run(["bash", "eval_copy_pool_k24_long.sh", *args], cwd=tmp_path, env=env,
                            capture_output=True, text=True)
    if pool in (None, "256"):
        assert result.returncode == 2 and "Usage:" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        checkpoint, main, lengths, suites, niah_only, diag, basename, barrier, cache, config = result.stdout.splitlines()[1:]
        assert checkpoint.endswith("/ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k")
        assert (main, lengths, suites, niah_only) == (
            "0", "32k,64k,128k,256k,512k,1m", "ruler,babilong,ppl,books,turns,longbench2,infinitebench", "0"
        )
        assert (diag, basename, barrier, config) == (
            f"--log_kv_copy_pool_tokens {pool}", f"eval_results_p{pool}.json", f"k24_long_copy_pool_{pool}",
            "exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_cache_probe.yaml"
        )
        assert cache == f"{checkpoint}/evaluate/ulysses_zero_pool_k12_checkpoint_k24_cache_probe/eval_results_cache_p{pool}_job-a.json"
