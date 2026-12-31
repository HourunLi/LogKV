"""8B configurations are self-contained and support distributed training."""

import ast
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import yaml

EXP = Path(__file__).resolve().parents[1] / "exp"
QWEN8B = EXP / "qwen8b-32k"
BASE_8B = "/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base/"
SAVE_8B = "/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-logKV/qwen8b-32k-gamma_k12_b128_p1024_2k"
METHODS = ("baseline", "cpt_dense", "dense", "query", "word_first", "word_first_query")


def resolve(path):
    cfg = yaml.safe_load(path.read_text()) or {}
    if "config" in cfg:
        cfg = {**resolve(path.parent / cfg.pop("config")), **cfg}
    return cfg


@pytest.mark.parametrize("name", sorted(p.name for p in QWEN8B.glob("*.yaml")))
def test_each_8b_config_loads_without_other_model_configs(name, tmp_path):
    isolated = tmp_path / QWEN8B.name
    shutil.copytree(QWEN8B, isolated)
    cfg = resolve(isolated / name)
    dense = name in {"dense_niah_base.yaml", "eval_long_dense.yaml", "eval_full_dense.yaml"}
    if not dense:
        assert cfg["fsdp_low_memory"] is True
        batch16 = ("arc_v2_", "eval_v2_final", "arc_ulysses_", "eval_ulysses_", "eval_ablation_")
        expected_batch = 16 if name.startswith(batch16) else 128
        expected_batch = {
            "arc_ulysses_256k_dense.yaml": 8,
            "arc_ulysses_256k_dense_smoke.yaml": 1,
            "eval_ulysses_dense_smoke.yaml": 1,
            "arc_ulysses_256k_k12_gb8_2k.yaml": 8,
            "arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml": 8,
            "arc_ulysses_256k_k24_copy_pool_smoke_16gpu.yaml": 2,
            "arc_ulysses_256k_copy_pool_smoke.yaml": 1,
            "arc_ulysses_256k_smoke_batch1.yaml": 1,
            "arc_ulysses_256k_smoke_batch1_eval.yaml": 1,
            "arc_ulysses_256k_smoke_batch4.yaml": 4,
            "arc_ulysses_256k_profile_route.yaml": 1,
            "arc_ulysses_256k_profile_reuse_attention.yaml": 1,
            "arc_ulysses_256k_profile_reuse_attention_u4.yaml": 2,
            "arc_ulysses_256k_profile_reuse_attention_u2.yaml": 4,
            "arc_ulysses_256k_profile_reuse_attention_u2_offload.yaml": 4,
        }.get(name, expected_batch)
        assert cfg["global_batch_size"] == expected_batch and cfg["micro_batch_size"] == 1
        assert cfg["arch_name"] == "Qwen/Qwen3-8B-Base" and cfg["ckpt_dir"] == BASE_8B
    else:
        assert cfg["checkpoint_dir"] == cfg["tokenizer_dir"] == BASE_8B
        assert cfg["log_kv_dense_mode"] is True
    leftovers = [f"{k}={v}" for k, v in cfg.items() if "1.7b" in str(v).lower()]
    assert not leftovers, leftovers


def test_dense_ulysses_matches_p3_training_and_isolates_smoke():
    p3 = resolve(QWEN8B / "arc_ulysses_256k_k12_gb8_2k.yaml")
    dense = resolve(QWEN8B / "arc_ulysses_256k_dense.yaml")
    smoke = resolve(QWEN8B / "arc_ulysses_256k_dense_smoke.yaml")
    for key in ("expid", "save_path", "merged_state_staging_dir", "tensorboard_root"):
        outputs = {cfg.pop(key) for cfg in (p3, dense, smoke)}
        assert len(outputs) == 3 and all(outputs)
    assert dense == {
        **p3,
        "expected_world_size": 32,
        "log_kv_dense_mode": True,
        "log_kv_semantic_clusters": False,
        "log_kv_shared_tier": False,
        "log_kv_semantic_replay_updates": False,
        "checkpoint_reuse_attention_output": False,
        "checkpoint_input_offload": False,
        "checkpoint_input_gpu_layers": 0,
        "checkpoint_route_gpu_layers": 0,
        "enable_tensorboard": False,
        "post_train_eval_config": None,
    }
    assert dense["train_only"] and dense["save_ckpt"] and dense["auto_resume"] and dense["resume_dir"] is None
    assert (dense["context_length"], dense["synthetic_retrieval_prob"]) == (262144, 0.3)
    assert (dense["expected_world_size"], dense["ulysses_size"], dense["global_batch_size"]) == (32, 8, 8)
    assert dense["ulysses_selection_size"] == dense["global_batch_size"] * dense["max_steps"] == 16000
    assert smoke == {
        **dense,
        "expected_world_size": 8,
        "global_batch_size": 1,
        "max_steps": 1,
        "auto_resume": False,
        "save_ckpt": True,
        "enable_tensorboard": False,
        "smoke_memory_log": True,
        "dense_flash_probe": True,
        "post_train_eval_config": "eval_ulysses_dense_smoke.yaml",
        "eval_suites": ["turns"],
    }


def test_dense_smoke_evaluates_saved_weights_with_per_length_yarn():
    from long_eval_plan import plan

    train = resolve(QWEN8B / "arc_ulysses_256k_dense_smoke.yaml")
    evaluation = resolve(QWEN8B / train["post_train_eval_config"])
    assert evaluation["save_path"] == train["save_path"]
    assert evaluation["eval_tag"] == "dense_smoke" and evaluation["log_kv_dense_mode"]
    assert evaluation["ulysses_size"] == evaluation["long_limit"] == 1
    assert evaluation["eval_main"] is False
    assert evaluation["benchmark"] == evaluation["niah_benchmark"] == "none"
    passes = plan(",".join(evaluation["eval_lengths"]), ",".join(evaluation["eval_suites"]),
                  base_overrides=evaluation["config_overrides"])
    assert [p["main"] for p in passes] == [["niah_turns_32k"], ["niah_turns_128k"], ["niah_turns_256k"]]
    assert all(not p["niah"] for p in passes)
    rope = [p["config_overrides"]["rope_adjustments"] for p in passes]
    assert rope[0] is None and [r["factor"] for r in rope[1:]] == [4, 8]


def test_a6_uses_base_weights_and_preserves_original_sink_free_p3_inference():
    full = resolve(QWEN8B / "eval_ulysses_p3_full.yaml")
    a6 = resolve(QWEN8B / "eval_ablation_a6_without_cpt.yaml")
    output = Path(SAVE_8B).parent / "qwen8b-base/evaluate/ulysses_base_a6_without_cpt"
    assert a6 == {
        **full,
        "log_kv_sink_tokens": 0,
        "eval_pin_model_paths": True,
        "checkpoint_dir": BASE_8B,
        "tokenizer_dir": BASE_8B,
        "save_path": None,
        "eval_checkpoint_fallback_dir": None,
        "eval_tag": output.name,
        "output_path": str(output),
    }


@pytest.mark.parametrize(("train_file", "ranks", "steps", "limit"), [
    ("arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml", 64, 2000, 100),
    ("arc_ulysses_256k_k24_copy_pool_smoke_16gpu.yaml", 16, 1, 1),
])
def test_k24_copy_pool_train_and_post_train_eval_use_the_same_recipe(train_file, ranks, steps, limit):
    train = resolve(QWEN8B / train_file)
    evaluation = resolve(QWEN8B / train["post_train_eval_config"])
    assert train["expected_world_size"] == ranks
    assert train["global_batch_size"] == ranks // 8
    assert train["context_length"] == 262144 and train["max_steps"] == steps and train["save_ckpt"]
    assert train["ulysses_selection_size"] == train["global_batch_size"] * train["max_steps"]
    assert train["save_path"] == evaluation["save_path"]
    assert train["ulysses_size"] == 8 and evaluation["ulysses_size"] == 1
    for config in (train, evaluation):
        assert config["log_kv_cluster_k_max"] == 24 and config["log_kv_B_prime"] == 370
        assert config["log_kv_copy_pool_tokens"] == 1024 and config["log_kv_copy_pool_policy"] == "per_token"
        assert config["log_kv_copy_pool_seed"] == 0
    assert evaluation["eval_prefill_chunk"] == 32768 and evaluation["log_kv_budget_mode"] == "direct_int8"
    assert evaluation["eval_main"] is False
    assert evaluation["benchmark"] == evaluation["niah_benchmark"] == "none"
    assert evaluation["eval_lengths"] == ["32k", "64k", "128k", "256k", "512k", "1m"]
    assert train["eval_suites"] == evaluation["eval_suites"] == [
        "ruler", "babilong", "ppl", "books", "turns", "longbench2", "infinitebench",
    ]
    assert evaluation["long_limit"] == limit

    if steps == 1:
        formal = resolve(QWEN8B / "arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml")
        assert train["save_path"] != formal["save_path"]
        assert train["merged_state_staging_dir"] != formal["merged_state_staging_dir"]


@pytest.mark.parametrize(("clusters", "pool", "policy"), [
    (12, 0, "per_token"), (12, 1024, "per_token"), (12, 1024, "random"), (12, 1024, "span"), (24, 1024, "span"),
])
def test_k12_checkpoint_copy_pool_long_eval_launch(tmp_path, clusters, pool, policy):
    launcher = "eval_copy_pool_k12.sh" if clusters == 12 else "eval_copy_pool_k24_long.sh"
    shutil.copyfile(EXP.parent / launcher, tmp_path / launcher)
    (tmp_path / "eval.sh").write_text(
        'test -z "$DIAG_ARGS$LIMIT$GPUS_PER_NODE" || exit 1\n'
        'printf "%s\\n" "$1" "$EVAL_CHECKPOINT_DIR" "$EVAL_BARRIER_TAG" "$EVAL_RESULTS_CACHE_FILE" '
        '"$EVAL_RESULT_BASENAME" "$EVAL_LENGTHS" "$EVAL_SUITES"\n'
    )
    env = dict(os.environ, MA_VJ_NAME="job", DIAG_ARGS="stale", LIMIT="1", EVAL_LENGTHS="none",
               EVAL_SUITES="ruler", GPUS_PER_NODE="1")
    run = subprocess.run(["bash", launcher, str(pool), policy], cwd=tmp_path, env=env,
                         text=True, capture_output=True, check=True)
    output = run.stdout.splitlines()
    if clusters == 24:
        assert "K24 evaluation routing" in output.pop(0)
    config, checkpoint, barrier, cache, basename, lengths, suites = output
    cfg = resolve(EXP.parent / config)
    assert checkpoint == cfg["save_path"] and checkpoint.endswith("/qwen8b-256k-ulysses-k12-gb8-2k")
    tag = f"ulysses_copy_pool_k12_p{pool}_{policy}" if clusters == 12 else "ulysses_k12_checkpoint_k24_p1024_span"
    assert barrier == cfg["eval_tag"] == tag
    cache_prefix = "" if clusters == 12 else "p1024_"
    assert cache == f"{checkpoint}/evaluate/{tag}/eval_results_cache_{cache_prefix}job.json"
    assert basename == f"eval_results_p{pool}_{policy}.json"
    assert (cfg["log_kv_copy_pool_tokens"], cfg["log_kv_copy_pool_policy"], cfg["log_kv_copy_pool_seed"]) == (pool, policy, 0)
    width = 740 if clusters == 12 else 370
    assert (cfg["log_kv_cluster_k_max"], cfg["log_kv_B_prime"]) == (clusters, width)
    assert (cfg["ulysses_size"], cfg["eval_prefill_chunk"], cfg["long_limit"]) == (1, 32768, 100)
    assert cfg["eval_main"] is False and cfg["benchmark"] == cfg["niah_benchmark"] == "none"
    assert cfg["eval_lengths"] == ["32k", "64k", "128k", "256k", "512k", "1m"]
    assert cfg["eval_suites"] == ["ruler", "babilong", "ppl", "books", "turns", "longbench2", "infinitebench"]
    if clusters == 12:
        assert lengths == suites == ""
    else:
        assert lengths.split(",") == cfg["eval_lengths"]
        assert suites.split(",") == cfg["eval_suites"]


def test_8b_batch_is_valid_for_64_ranks():
    cfg = resolve(QWEN8B / "arc_gamma_k12_b128_p1024_2k.yaml")
    tree = ast.parse((EXP.parent / "demo.py").read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    start = next(index for index, node in enumerate(main.body)
                 if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "launch")
    stop = next(index for index, node in enumerate(main.body)
                if any(isinstance(child, ast.Constant) and child.value == "Tensorboard root:"
                       for child in ast.walk(node)))
    setup = compile(ast.Module(body=main.body[start + 1:stop], type_ignores=[]), "demo.py", "exec")
    scope = dict(fabric=SimpleNamespace(world_size=64, print=lambda *args: None),
                 global_batch_size=cfg["global_batch_size"], micro_batch_size=cfg["micro_batch_size"],
                 _o=lambda name, default: cfg.get(name, default), ulysses_size=1, ulysses_selection_size=None,
                 use_fsdp=True, fsdp_low_memory=cfg["fsdp_low_memory"])
    exec(setup, scope)
    assert scope["gradient_accumulation_steps"] == 2


@pytest.mark.parametrize("method", sorted(METHODS))
def test_full_evaluations_read_the_8b_checkpoint_and_write_apart(method):
    cfg = resolve(QWEN8B / f"eval_full_{method}.yaml")
    # eval.sh evaluates save_path (a training YAML) or checkpoint_dir, and hands it to RULER as `pretrained`.
    evaluated = cfg.get("save_path") or cfg.get("checkpoint_dir")
    assert evaluated == (BASE_8B if method == "dense" else SAVE_8B)
    if method == "dense":
        assert cfg["log_kv_dense_mode"] is True and cfg["metadata"]["pretrained"] == BASE_8B
        assert cfg["output_path"] == "/home/ma-user/work/bucket-pangu-green/lihourun/ckpt-new/qwen8b_dense_niah_base_eval"
    else:
        assert cfg["arch_name"] == "Qwen/Qwen3-8B-Base" and cfg["ckpt_dir"] == BASE_8B
        assert cfg["eval_tag"] == f"full_{method}" and cfg.get("output_path") is None
        assert bool(cfg.get("log_kv_dense_mode")) == (method == "cpt_dense")
    assert cfg["eval_main"] is True and cfg["long_limit"] == 100 and cfg.get("limit") is None


def test_baseline_and_word_first_share_the_checkpoint_and_differ_by_the_admission_score():
    baseline, word_first = (resolve(QWEN8B / f"eval_full_{m}.yaml") for m in ("baseline", "word_first"))
    diff = {k for k in set(baseline) | set(word_first) if baseline.get(k) != word_first.get(k)}
    assert diff == {"log_kv_gamma_surprisal", "eval_tag"}
    assert word_first["log_kv_gamma_surprisal"] == "word_first" and baseline.get("log_kv_gamma_surprisal") is None


@pytest.fixture
def full_8b_launcher(tmp_path):
    root = tmp_path / "8B evaluation"
    root.mkdir()
    shutil.copyfile(EXP.parent / "eval8b_full.sh", root / "eval8b_full.sh")
    shutil.copytree(QWEN8B, root / "exp/qwen8b-32k")
    (root / "eval.sh").write_text(
        '[ -f "$1" ] || exit 3\n'
        'printf "CONFIG=%s\\n" "$1"\n'
        'printf "ROOT=%s\\n" "$PWD"\n'
        'printf "LIMIT=%s\\n" "${LIMIT:-}"\n'
        'printf "DATA=%s\\n" "${LONGBENCH2_DIR:-}"\n')
    return root


@pytest.mark.parametrize("method", [None, *METHODS])
def test_full_launcher_selects_8b_config_and_preserves_environment(full_8b_launcher, tmp_path, method):
    args = ["bash", str(full_8b_launcher / "eval8b_full.sh"), *([] if method is None else [method])]
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True,
                            env={**os.environ, "LIMIT": "2", "LONGBENCH2_DIR": str(tmp_path / "plain data")})
    assert result.returncode == 0, result.stderr
    forwarded = dict(line.split("=", 1) for line in result.stdout.splitlines()
                     if line.startswith(("CONFIG=", "ROOT=", "LIMIT=", "DATA=")))
    expected = full_8b_launcher / f"exp/qwen8b-32k/eval_full_{method or 'word_first'}.yaml"
    assert forwarded == dict(CONFIG=str(expected), ROOT=str(full_8b_launcher), LIMIT="2", DATA=str(tmp_path / "plain data"))


@pytest.mark.parametrize("args,status", [(["--help"], 0), (["unknown"], 2), (["word_first", "extra"], 2)])
def test_full_launcher_help_and_invalid_args_do_not_start_evaluation(full_8b_launcher, args, status):
    result = subprocess.run(["bash", str(full_8b_launcher / "eval8b_full.sh"), *args], capture_output=True, text=True)
    assert result.returncode == status and "CONFIG=" not in result.stdout
    assert "Usage:" in result.stdout + result.stderr


@pytest.mark.parametrize("k,width", [(12, 695), (24, 347), (48, 173)])
def test_v2_checkpoint_and_shared_pool_follow_selected_k(k, width):
    suffix = "" if k == 12 else f"_k{k}"
    train = resolve(QWEN8B / f"arc_v2_256k{suffix}.yaml")
    smoke = resolve(QWEN8B / f"arc_v2_smoke{suffix}.yaml")
    final = resolve(QWEN8B / f"eval_v2_final_int8_k{k}.yaml")
    current = resolve(QWEN8B / f"eval_v2_current_int8_k{k}.yaml")
    for cfg in (train, smoke, final, current):
        assert (cfg["log_kv_cluster_k_max"], cfg["log_kv_B_prime"]) == (k, width)
        assert not cfg.get("log_kv_group_budgets_path")
    assert train["checkpoint_input_offload"] and train["context_length"] == 262144
    assert train["max_steps"] * train["global_batch_size"] == 9600
    assert smoke["max_steps"] == 1 and not smoke["save_ckpt"]
    assert smoke["log_kv_surprisal_precomputed"] == train["log_kv_surprisal_precomputed"]
    assert final["save_path"] == train["save_path"] != smoke["save_path"]
    mini = resolve(EXP / "qwen1.7b-32k/arc_v2_smoke_mini.yaml")
    assert mini["max_steps"] == 3 and mini["log_kv_profile_steps"] == [2, 3]
    assert mini["prepare_smoke_data"] and mini["max_steps"] * mini["global_batch_size"] == 24
    assert Path(mini["data_dir"]).name == "smoke1b_24blocks_data"
    assert Path(train["data_dir"]).name == "8b_filtered"
    assert Path(mini["log_kv_surprisal_precomputed"]).name == "smoke1b_24blocks_surprisal_s2"
    assert Path(train["log_kv_surprisal_precomputed"]).name == f"8b_base_k{k}_surprisal_s2"
    assert current["save_path"] == SAVE_8B
    assert Path(final["save_path"]).name == f"qwen8b-256k-v2-k{k}-s2"
    assert current["log_kv_budget_mode"] == final["log_kv_budget_mode"] == "direct_int8"
