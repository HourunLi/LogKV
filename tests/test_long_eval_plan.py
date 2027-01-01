"""One evaluation over several lengths (long_eval_plan.py, eval.sh with eval_lengths / EVAL_LENGTHS)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("long_eval_plan", ROOT / "long_eval_plan.py")
plan_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan_module)
plan = plan_module.plan


def test_per_length_passes_take_the_factor_their_length_needs():
    passes = plan("32k,64k,128k,256k", output_dir="/out/", base_overrides={"rope_adjustments": {"factor": 4.0},
                                                                          "n_layer": 28})
    assert [p["name"] for p in passes] == ["32k", "64k", "128k", "256k"]
    assert [p["config_overrides"]["block_size"] for p in passes] == [33792, 66560, 132096, 263168]
    assert "rope_adjustments" not in passes[0]["config_overrides"]  # 32K: the trained length, no YaRN
    assert [p["config_overrides"].get("rope_adjustments", {}).get("factor") for p in passes] == [None, 2., 4., 8.]
    assert passes[3]["config_overrides"]["rope_adjustments"] == dict(factor=8., beta_fast=32, beta_slow=1,
                                                                     original_max_seq_len=32768)
    assert all(p["config_overrides"]["n_layer"] == 28 for p in passes)  # the YAML's other overrides stay
    assert [p["output_dir"] for p in passes] == ["/out/long32k", "/out/long64k", "/out/long128k", "/out/long256k"]
    assert [p["ruler_lengths"] for p in passes] == [[32768], [65536], [131072], [262144]]
    assert len(passes[2]["niah"]) == 13 and len(passes[3]["niah"]) == 12 and "ruler_qa_squad" not in passes[3]["niah"]
    assert passes[1]["main"] == ["babilong_64k", "long_ppl_64k", "long_ppl_books_64k", "niah_turns_64k",
                                 "longbench2_64k", "infinitebench_64k"]
    # LongBench v2 is required; the other data-bound suites may be optional.
    assert passes[1]["optional"] == ["long_ppl_64k", "long_ppl_books_64k", "infinitebench_64k"]
    assert passes[0]["main"][-1] == "infinitebench_32k"  # InfiniteBench at 32K too: the reference


def test_fixed_passes_share_the_longest_lengths_factor():
    passes = plan("32k,128k", yarn_mode="fixed", output_dir="/out")
    assert [p["config_overrides"]["block_size"] for p in passes] == [33792, 132096]  # windows still per length
    assert [p["config_overrides"]["rope_adjustments"]["factor"] for p in passes] == [4., 4.]
    assert [p["output_dir"] for p in passes] == ["/out/yarn4/long32k", "/out/yarn4/long128k"]
    assert plan("256k", yarn_mode="fixed")[0]["output_dir"] == "yarn8/long256k"


def test_suites_and_niah_only_narrow_the_tasks():
    p, = plan("128k", suites="turns,ruler,books")
    assert p["main"] == ["long_ppl_books_128k", "niah_turns_128k"] and len(p["niah"]) == 13
    assert p["optional"] == []  # named suites must run
    p, = plan("128k", suites="babilong")
    assert p["niah"] == [] and p["main"] == ["babilong_128k"]
    p, = plan("64k", niah_only=True)
    assert p["main"] == [] and len(p["niah"]) == 13
    for bad in (dict(lengths="48k"), dict(lengths="32k", suites="mmlu"), dict(lengths="32k", yarn_mode="dynamic"),
                dict(lengths="")):
        with pytest.raises(ValueError):
            plan(**bad)


def _launcher(tmp_path, config, env=None, args=()):
    """eval.sh's config reading, task lists, pass plan and stage loop, with run_stages printing what each run gets."""
    source = (ROOT / "eval.sh").read_text()

    def between(start, end_marker):
        i = source.index(start)
        return source[i:source.index(end_marker, i) + len(end_marker)]
    read_config = between('CONFIG_EXPORTS=$("${PYTHON_BIN}" ', '\n# Several lengths in one job (eval_lengths in the YAML')
    lengths_block = between("# Several lengths in one job (eval_lengths in the YAML", "    exit 1\nfi\n")
    build_args = between("LOG_KV_ARG_LIST=(", "\nDIAG_ARGS=")
    task_lists = between('DEFAULT_BENCHMARKS="boolq', "    esac\ndone\n")
    plan_block = between("# The length passes (long_eval_plan.py)", '"${LONG_EVAL_PASSES[@]}"\nfi\n')
    loop = between('if [ -z "${EVAL_LENGTHS}" ] || [ "${EVAL_MAIN}" = "1" ]; then', "    run_stages\ndone\n")
    stub = ('run_stages() { echo "PASS|${EVAL_OUTPUT_DIR}|${PASS_ARGS[*]}|${BENCHMARKS}|${NIAH_BENCHMARKS}|'
            '${EVAL_MAX_SEQ_LENGTHS}|${EVAL_OPTIONAL_TASKS}|${LOG_KV_ARG_LIST[*]}"; }')
    paths = ('echo "MODEL|${SAVE_DIR}|${TOKENIZER_CANDIDATES}|${EVAL_CHECKPOINT_AVAILABLE}"\n'
             'echo "BASENAME|${EVAL_OUTPUT_BASENAME}"')
    samples = """bash -c 'echo "SAMPLES|${RULER_LONG_SAMPLES-unset}|${LONG_PPL_DOCS-unset}"'"""
    shell = "\n".join(("CONFIG_FILE=$1", read_config, paths, samples, lengths_block, build_args, task_lists, plan_block, stub, loop))
    environment = {**os.environ, "PYTHON_BIN": sys.executable, **(env or {}),
                   "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
    for name in ("EVAL_LENGTHS", "EVAL_SUITES", "YARN_MODE", "MAIN_ONLY", "NIAH_ONLY", "EVAL_MAIN", "LIMIT", "LONG_EVAL_LIMIT",
                 "EVAL_CHECKPOINT_DIR", "EVAL_RESULT_BASENAME", "RULER_LONG_SAMPLES", "LONG_PPL_DOCS"):
        if name not in (env or {}):
            environment.pop(name, None)
    done = subprocess.run(["bash", "-c", shell, "bash", str(config), *args], capture_output=True, text=True,
                          cwd=ROOT, env=environment)
    passes = [line.split("|")[1:] for line in done.stdout.splitlines() if line.startswith("PASS|")]
    return done, passes


def _overrides(pass_args):
    """The JSON of "--config_overrides <json> [--limit N]"."""
    return json.loads(pass_args.split(" ", 1)[1].rsplit(" --limit ", 1)[0])


def test_k24_seed_stop_matches_the_p1024_baseline_launch(tmp_path):
    configs = ROOT / "exp/qwen8b-32k"
    lengths = "64k,128k,256k,512k,1m"
    done, baseline = _launcher(tmp_path, configs / "eval_ulysses_k12_checkpoint_k24_cache_probe.yaml",
                               env={"EVAL_LENGTHS": lengths, "EVAL_MAIN": "0"})
    assert done.returncode == 0, done.stderr
    done, seed_stop = _launcher(tmp_path, configs / "eval_ulysses_k12_checkpoint_k24_p1024_seed_stop.yaml")
    assert done.returncode == 0, done.stderr
    assert len(baseline) == len(seed_stop) == 5
    for length, old, new in zip(lengths.split(","), baseline, seed_stop):
        old_output, new_output = Path(old[0]), Path(new[0])
        assert old_output.name == new_output.name == f"long{length}"
        assert new_output.parent.name == "ulysses_k12_checkpoint_k24_p1024_seed_stop"
        assert old_output.parent != new_output.parent
        assert old_output.parent.parent == new_output.parent.parent
        assert old[1:-1] == new[1:-1]
        assert "--log_kv_copy_pool_tokens 1024" in old[-1]
        assert "--log_kv_semantic_seed_stop false" in old[-1]
        assert new[-1] == old[-1].replace("--log_kv_semantic_seed_stop false", "--log_kv_semantic_seed_stop true")


@pytest.mark.parametrize("suffix,pass_count", [
    ("p1024_seed_stop", 5),
    ("p2048_seed_stop", 5),
    ("p2048_alpha_cache_span32", 6),
    ("p1024_alpha_novelty_tok", 6),
    ("p1024_alpha_novelty_tok_span32", 6),
    ("p2048_alpha_novelty_tok_span32", 6),
    ("p2048_alpha_novelty_tok_span16", 6),
    ("p1024_alpha_cache_span16", 6),
    ("p2048_alpha_novelty_tok_span32_p3", 6),
    ("p2048_alpha_novelty_tok_span32_d11", 6),
])
def test_k24_checkpoint_mount_priority(tmp_path, suffix, pass_count):
    tag = f"ulysses_k12_checkpoint_k24_{suffix}"
    training = tmp_path / "home-checkpoint"
    notebook = tmp_path / "data-checkpoint"
    notebook_step = notebook / "step_002000"
    notebook_step.mkdir(parents=True)
    (notebook_step / "lit_model.pth").touch()
    training_weights = training / "lit_model.pth"
    training_weights.mkdir(parents=True)

    config = tmp_path / "eval.yaml"
    parent = ROOT / "exp" / "qwen8b-32k" / f"eval_{tag}.yaml"
    config.write_text(f"config: {parent}\nsave_path: {training}\neval_checkpoint_fallback_dir: {notebook}\n")

    def output_root(env=None):
        done, passes = _launcher(tmp_path, config, env=env)
        assert done.returncode == 0, done.stderr
        assert len(passes) == pass_count
        expected_tag = tag + ("_sink16" if suffix.endswith("_p3") else "")
        assert all(Path(entry[0]).parent.name == expected_tag for entry in passes)
        return Path(passes[0][0]).parents[2]

    assert output_root() == notebook
    (training_weights / "weights").touch()
    assert output_root() == training
    assert output_root({"EVAL_CHECKPOINT_DIR": str(notebook_step)}) == notebook_step


@pytest.mark.parametrize(("clusters", "width"), [(12, 728), (24, 364), (48, 182)])
def test_k12_checkpoint_hybrid_long_eval_launch(tmp_path, clusters, width):
    tag = f"ulysses_k12_checkpoint_k{clusters}_p1024_hybrid"
    config = ROOT / "exp/qwen8b-32k" / f"eval_{tag}.yaml"
    done, passes = _launcher(tmp_path, config)
    assert done.returncode == 0, done.stderr
    assert [out.split("/")[-1] for out, *_ in passes] == [
        "long32k", "long64k", "long128k", "long256k", "long512k", "long1m",
    ]
    for out, _, _, _, _, _, args in passes:
        assert f"/qwen8b-256k-ulysses-k12-gb8-2k/evaluate/{tag}/" in out
        assert "--log_kv_alpha_hybrid true" in args
        assert "--log_kv_alpha_exact_tokens 1024" in args
        assert "--log_kv_copy_pool_tokens 0" in args
        assert f"--log_kv_cluster_k_max {clusters}" in args
        assert f"--log_kv_B_prime {width}" in args
        assert "--ulysses_size 1" in args


def test_k24_alpha_cache_checkpoint_comparison(tmp_path):
    import yaml

    configs = ROOT / "exp/qwen8b-32k"
    train = yaml.safe_load((configs / "arc_ulysses_256k_k24_gb8_2k_copy_pool.yaml").read_text())
    tag = "ulysses_k24_checkpoint_k24_p1024_alpha_cache"
    path = configs / f"eval_{tag}.yaml"
    cfg = yaml.safe_load(path.read_text())
    assert cfg["save_path"] == train["save_path"]
    assert cfg["eval_checkpoint_fallback_dir"] == f"/data/lihourun/ckpt-logKV/{train['expid']}"
    old, reference = _launcher(tmp_path, configs / "eval_ulysses_k12_checkpoint_k24_p1024_alpha_cache.yaml")
    new, passes = _launcher(tmp_path, path)
    assert old.returncode == new.returncode == 0, old.stderr + new.stderr
    assert len(reference) == len(passes) == 6
    for baseline, current in zip(reference, passes):
        assert Path(current[0]) == Path(train["save_path"]) / "evaluate" / tag / Path(baseline[0]).name
        assert current[1:] == baseline[1:]


def test_k24_alpha_cache_variants_match_the_original_budget(tmp_path):
    import runpy

    ladder_bytes = runpy.run_path(str(ROOT / "litgpt/log_kv_int8.py"))["shared_ladder_bytes"]
    prefix = "ulysses_k12_checkpoint_k24_"

    def launch(suffix, env=None):
        tag = prefix + suffix
        done, passes = _launcher(tmp_path, ROOT / "exp/qwen8b-32k" / f"eval_{tag}.yaml", env=env)
        assert done.returncode == 0, done.stderr
        assert all(Path(row[0]).parent.name == tag for row in passes)
        return passes

    def flags(row):
        args = row[-1].split()
        result = dict(zip(args[::2], args[1::2]))
        assert 2 * len(result) == len(args)
        return result

    baseline = launch("p1024_alpha_cache")
    assert len(baseline) == 6
    for suffix, pool, grouped, span in [
        ("p2048_alpha_cache", 2048, False, 64),
        ("p1024_alpha_cache_per_group", 1024, True, 64),
        ("p1024_alpha_cache_span32", 1024, False, 32),
        ("p2048_alpha_cache_span32", 2048, False, 32),
        ("p1024_alpha_novelty_tok", 1024, False, 64),
        ("p1024_alpha_novelty_tok_span32", 1024, False, 32),
        ("p2048_alpha_novelty_tok_span32", 2048, False, 32),
        ("p2048_alpha_novelty_tok_span16", 2048, False, 16),
        ("p1024_alpha_cache_span16", 1024, False, 16),
    ]:
        variant = launch(suffix)
        assert len(variant) == len(baseline)
        for orig, new in zip(baseline, variant):
            assert Path(orig[0]).parents[1] == Path(new[0]).parents[1]
            assert orig[1:-1] == new[1:-1]
            args, expected = flags(new), flags(orig)
            assert expected["--log_kv_B_prime"] == "364"
            width = int(args["--log_kv_B_prime"])
            expected["--log_kv_B_prime"] = str(width)
            expected["--log_kv_alpha_exact_tokens"] = str(pool)
            expected["--log_kv_alpha_span_max_tokens"] = str(span)
            assert "--log_kv_alpha_score" not in expected
            if "novelty_tok" in suffix:
                expected["--log_kv_alpha_score"] = "novelty_tok"
            if grouped:
                path = args["--log_kv_group_budgets_path"]
                assert json.loads((ROOT / path).read_text()) == [[1024] * 8] * 36
                expected["--log_kv_group_budgets_path"] = path
            assert args == expected

            window = _overrides(new[1])["block_size"] - 2048
            budget = ladder_bytes(window - 1024, 24, 364, 8) + 1024 * (8 * 272 + 9)
            # Group-local positions and valid flags, plus nine int32 group offsets.
            exact = pool * (8 * 272 + (8 if grouped else 1) * 9) + (36 if grouped else 0)
            assert ladder_bytes(window - pool, 24, width, 8) + exact <= budget
            assert ladder_bytes(window - pool, 24, width + 1, 8) + exact > budget

    subset = launch("p2048_alpha_cache", {"EVAL_LENGTHS": "64k,1m"})
    assert [flags(row)["--log_kv_B_prime"] for row in subset] == ["354", "358"]


def test_main_only_restores_the_main_suite_for_long_only_alpha_configs(tmp_path):
    configs = ROOT / "exp/qwen8b-32k"
    done, reference = _launcher(tmp_path, configs / "eval_ulysses_p3_full.yaml",
                                env={"EVAL_LENGTHS": "none"}, args=("", "none"))
    assert done.returncode == 0, done.stderr
    main, = reference
    assert main[2].startswith("boolq,piqa,") and main[3] == "none"
    assert main[5] == "niah_turns_32k,long_ppl_books_32k"
    for suffix in ("p3", "d11", "d18", "bplus"):
        tag = f"ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_{suffix}"
        path = configs / f"eval_{tag}.yaml"
        done, original = _launcher(tmp_path, path)
        assert done.returncode == 0 and len(original) == 6, done.stderr
        done, rows = _launcher(tmp_path, path, env={"MAIN_ONLY": "1"})
        assert done.returncode == 0, done.stderr
        row, = rows
        expected_tag = tag + ("_sink16" if suffix == "p3" else "")
        assert Path(row[0]) == Path(original[0][0]).parent and Path(row[0]).name == expected_tag
        assert row[1:-1] == main[1:-1]  # Same tasks, native window, optional datasets and no long_limit.
        assert row[-1] == original[0][-1]  # Keep this method's flags and native width.


def test_main_only_preserves_subsets_and_overrides_length_selection(tmp_path):
    config = tmp_path / "subset.yaml"
    config.write_text("checkpoint_dir: /ckpt\nbenchmark: piqa\nniah_benchmark: niah_single_1\n"
                      "eval_lengths: [32k, 64k]\nlimit: 5\n")
    env = {"MAIN_ONLY": "1", "EVAL_LENGTHS": "512k,1m", "EVAL_MAIN": "0"}
    for args, tasks in [((), "piqa"), (("boolq,arc_easy",), "boolq,arc_easy")]:
        done, rows = _launcher(tmp_path, config, env=env, args=args)
        assert done.returncode == 0, done.stderr
        row, = rows
        assert row[1:4] == ["--limit 5", tasks, "none"] and not row[5]
    done, rows = _launcher(tmp_path, config, env={**env, "NIAH_ONLY": "1"})
    assert done.returncode != 0 and "NIAH_ONLY=1" in done.stdout and not rows
    done, rows = _launcher(tmp_path, config, env=env, args=("none",))
    assert done.returncode != 0 and "MAIN_ONLY=1" in done.stdout and not rows


def test_alpha_swap_evaluations_keep_all_six_alpha_f_passes(tmp_path):
    base = "ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32"

    def launch(tag):
        done, rows = _launcher(tmp_path, ROOT / "exp/qwen8b-32k" / f"eval_{tag}.yaml")
        assert done.returncode == 0, done.stderr
        assert [Path(row[0]).name for row in rows] == [
            "long32k", "long64k", "long128k", "long256k", "long512k", "long1m",
        ]
        expected_tag = tag + ("_sink16" if tag.endswith("_p3") else "")
        assert all(Path(row[0]).parent.name == expected_tag for row in rows)
        return rows

    reference = launch(base)
    for suffix, policy in (("p3", "p3"), ("d11", "p3_guard"), ("d18", "p3_joint"), ("bplus", None)):
        option = f"--log_kv_alpha_swap_policy {policy}" if policy else "--log_kv_alpha_bplus true"
        for ref, row in zip(reference, launch(f"{base}_{suffix}")):
            assert Path(row[0]).parents[1] == Path(ref[0]).parents[1]
            assert row[1:-1] == ref[1:-1]
            assert row[1].endswith("--limit 100")
            name = Path(row[0]).name[4:]
            assert row[2].split(",") == [
                f"babilong_{name}", f"long_ppl_{name}", f"long_ppl_books_{name}", f"niah_turns_{name}",
                f"longbench2_{name}",
            ] + ([] if name in ("512k", "1m") else [f"infinitebench_{name}"])
            assert row[3].split(",") == plan_module.ruler_tasks(json.loads(row[4])[0])
            assert not row[5]  # Explicit suites are required, including both PPL datasets.
            assert "--log_kv_alpha_swap_policy" not in ref[-1]
            assert "--log_kv_alpha_bplus" not in ref[-1]
            expected = ref[-1].replace("--log_kv_sink_tokens 0", "--log_kv_sink_tokens 16") if suffix == "p3" else ref[-1]
            assert row[-1].replace(f" {option}", "") == expected
            assert option in row[-1]


@pytest.mark.parametrize("mode,pass_count", [("a6", 7), ("dh_exact_first_all_on_demand", 1)])
def test_without_cpt_pins_base_weights_and_tokenizer_despite_cpt_environment(tmp_path, mode, pass_count):
    parent = ROOT / f"exp/qwen8b-32k/eval_ablation_{mode}_without_cpt.yaml"
    config = tmp_path / "without_cpt.yaml"
    base = tmp_path / "base"
    step = base / "step_002000"
    step.mkdir(parents=True)
    (step / "lit_model.pth").touch()
    config.write_text(f"config: {parent}\ncheckpoint_dir: {base}\ntokenizer_dir: {base}\n")
    env = {"EVAL_CHECKPOINT_DIR": str(step), "EVAL_TOKENIZER_DIR": str(step)}
    for available in (0, 1):
        if available:
            (base / "lit_model.pth").touch()
        done, passes = _launcher(tmp_path, config, env)
        assert done.returncode == 0 and len(passes) == pass_count, done.stderr
        assert f"MODEL|{base}|{base}|{available}" in done.stdout.splitlines()


def test_all_on_demand_without_cpt_matches_128k_only(tmp_path):
    configs = ROOT / "exp/qwen8b-32k"
    mode = "dh_exact_first_all_on_demand"
    done, reference = _launcher(tmp_path, configs / f"eval_ablation_{mode}.yaml", env={"EVAL_LENGTHS": "128k"})
    assert done.returncode == 0, done.stderr
    ref, = reference
    done, rows = _launcher(tmp_path, configs / f"eval_ablation_{mode}_without_cpt.yaml")
    assert done.returncode == 0, done.stderr
    base = "/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/Qwen/Qwen3-8B-Base/"
    assert f"MODEL|{base}|{base}|" in done.stdout
    assert "SAMPLES|unset|unset" in done.stdout.splitlines()
    row, = rows
    assert Path(row[0]).parts[-4:] == ("qwen8b-base", "evaluate", f"ulysses_base_{mode}_without_cpt_sink16", "long128k")
    assert row[1:] == ref[1:]


def test_p3_256k_budget_sweep_only_runs_niah8_and_aggregation(tmp_path):
    configs = ROOT / "exp/qwen8b-32k"
    done, reference = _launcher(tmp_path, configs / "eval_ulysses_p3_full.yaml",
                                env={"EVAL_LENGTHS": "256k", "EVAL_MAIN": "0", "EVAL_SUITES": "ruler"})
    assert done.returncode == 0, done.stderr
    base, = reference
    model = next(line for line in done.stdout.splitlines() if line.startswith("MODEL|"))
    tasks = [t for t in plan_module.RULER if t.startswith("niah_")] + ["ruler_cwe", "ruler_fwe"]
    for width in (40, 90, 170, 357, 680):
        tag = f"ulysses_p3_256k_b{width}"
        done, rows = _launcher(tmp_path, configs / f"eval_{tag}.yaml")
        assert done.returncode == 0 and model in done.stdout.splitlines(), done.stderr
        row, = rows
        assert Path(row[0]) == Path(base[0]).parents[1] / tag
        assert row[1] == base[1] and row[1].endswith("--limit 100")
        assert row[2:6] == ["none", ",".join(tasks), "[262144]", ""]
        expected = base[-1].replace("--log_kv_sink_tokens 16", "--log_kv_sink_tokens 0")
        assert row[-1] == expected.replace("--log_kv_B 128", "--log_kv_B 256").replace(
            "--log_kv_B_prime 357", f"--log_kv_B_prime {width}")


def test_p3_ablation_launchers_match_the_reference(tmp_path):
    from litgpt.log_kv_int8 import shared_ladder_bytes

    configs = ROOT / "exp/qwen8b-32k"
    base = configs / "eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml"
    done, original = _launcher(tmp_path, base)
    assert done.returncode == 0 and len(original) == 6, done.stderr
    assert "SAMPLES|unset|unset" in done.stdout.splitlines()
    done, main = _launcher(tmp_path, configs / "eval_ulysses_k12.yaml", {"EVAL_LENGTHS": "none"})
    assert done.returncode == 0 and len(main) == 1, done.stderr
    done, reference = _launcher(tmp_path, configs / "eval_ulysses_p3_full.yaml")
    assert done.returncode == 0 and len(reference) == 7, done.stderr
    model = next(line for line in done.stdout.splitlines() if line.startswith("MODEL|"))
    first = reference[0]
    assert first[1:-1] == main[0][1:-1] and "--limit" not in first[1]
    assert first[-1] == original[0][-1]  # Native width and P3 settings for the main line.
    assert Path(first[0]).parent == Path(original[0][0]).parents[1]
    for old, new in zip(original, reference[1:], strict=True):
        assert Path(new[0]) == Path(first[0]) / Path(old[0]).name
        assert new[1] == old[1] and new[4:] == old[4:]
        for column in (2, 3):
            measured = set(first[column].split(",")) if new[4] == "[32768]" else set()
            assert new[column].split(",") == [task for task in old[column].split(",") if task not in measured]

    def flags(row):
        args = row[-1].split()
        return dict(zip(args[::2], args[1::2], strict=True))

    assert Path(first[0]).name == "ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3_full_sink16"
    assert all(flags(row)["--log_kv_sink_tokens"] == "16" for row in reference)

    def legacy_flags(row):
        return flags(row) | {"--log_kv_sink_tokens": "0"}

    def ladder_and_pool_bytes(row, *, add_width=0):
        args = flags(row)
        groups, dim = 8, 128  # Qwen3-8B
        pool = int(args["--log_kv_alpha_exact_tokens"])
        archived = _overrides(row[1])["block_size"] - int(args["--log_kv_recent_size"]) - pool
        width = int(args["--log_kv_B_prime"]) + add_width
        ladder = shared_ladder_bytes(archived, int(args["--log_kv_cluster_k_max"]), width, groups)
        return ladder + pool * (groups * 2 * (dim + 2 * (dim // 32)) + 9)

    for index, (mode, widths) in enumerate([
        ("no_pool", (376, 373, 371, 370, 369, 369)),
        ("single_cluster", (8400, 8496, 8544, 8568, 8592, 8592)),
        ("fixed_pairs", (350, 354, 356, 357, 358, 358)),
        ("fixed_top", (350, 354, 356, 357, 358, 358)),
        ("single_stage", (350, 354, 356, 357, 358, 358)),
    ], start=1):
        name = f"a{index}_{mode}"
        done, rows = _launcher(tmp_path, configs / f"eval_ablation_{name}.yaml")
        assert done.returncode == 0 and len(rows) == 7, done.stderr
        output = Path(first[0]).parent / f"ulysses_k12_checkpoint_{name}"
        for ref, row, width in zip(reference, rows, (widths[0], *widths), strict=True):
            assert Path(row[0]) == output / Path(ref[0]).relative_to(first[0])
            assert row[1:-1] == ref[1:-1]  # Includes tasks, generation margin, limit and YaRN.
            expected = legacy_flags(ref)
            assert "--log_kv_ablation" not in expected
            expected["--log_kv_ablation"] = mode
            ceiling = ladder_and_pool_bytes(ref)
            actual = ladder_and_pool_bytes(row)
            assert actual <= ceiling
            if mode == "no_pool":
                del expected["--log_kv_alpha_score"], expected["--log_kv_alpha_swap_policy"]
                expected["--log_kv_alpha_exact_tokens"] = "0"
                expected["--log_kv_beta_novelty"] = "false"
                assert ladder_and_pool_bytes(row, add_width=1) > ceiling
            elif mode == "single_cluster":
                assert width == 24 * int(expected["--log_kv_B_prime"])
                expected["--log_kv_cluster_k_max"] = "1"
                expected["--log_kv_semantic_replay_updates"] = "false"
            else:
                assert actual == ceiling
            expected["--log_kv_B_prime"] = str(width)
            assert flags(row) == expected

    done, rows = _launcher(tmp_path, configs / "eval_ablation_dh_exact_first_no_log.yaml")
    assert done.returncode == 0 and len(rows) == 1, done.stderr
    assert model in done.stdout.splitlines() and "SAMPLES|500|all" in done.stdout.splitlines()
    assert "BASENAME|" in done.stdout.splitlines()
    no_log = rows[0]
    assert Path(no_log[0]) == Path(first[0]).parent / "ulysses_k12_checkpoint_dh_exact_first_no_log" / "long128k"

    # Compare to the original passes so 32K includes the tasks normally covered by the main line.
    lengths = ("long32k", "long128k", "long256k", "long1m")
    for name, expected_lengths in (
        ("large_no_log", lengths), ("large_mask", lengths), ("soft_log", lengths),
        ("dh_shared_first_capped_log", ("long128k",)),
        ("dh_exact_first_capped_log", ("long128k",)),
        ("dh_exact_first_capped_log_full", lengths),
        ("dh_exact_first", lengths), ("dh_exact_first_soft_log", lengths),
        ("dh_shared_first_capped_log_tau3", ("long128k",)),
        ("dh_exact_first_capped_log_tau3", ("long128k",)),
    ):
        selected = [row for row in original if Path(row[0]).name in expected_lengths]
        config = configs / f"eval_ablation_{name}.yaml"
        done, rows = _launcher(tmp_path, config)
        assert done.returncode == 0 and len(rows) == len(expected_lengths), done.stderr
        assert model in done.stdout.splitlines()
        limited = name in ("soft_log", "dh_exact_first", "dh_exact_first_soft_log", "dh_exact_first_capped_log_full")
        samples = "SAMPLES|unset|unset" if limited else "SAMPLES|500|all"
        assert samples in done.stdout.splitlines()
        formal = name in ("dh_exact_first", "dh_exact_first_soft_log", "dh_exact_first_capped_log_full")
        assert ("BASENAME|full.json" if formal else "BASENAME|") in done.stdout.splitlines()
        mode = name.removesuffix("_full")
        tag = f"{mode}_tau4" if mode.endswith("_capped_log") else mode
        if name.endswith("_full"):
            tag += "_full"
        if name == "dh_exact_first":
            tag += "_sink16"
            mode = "dh_exact_first_on_demand"
        output = Path(first[0]).parent / f"ulysses_k12_checkpoint_{tag}"
        for ref, row in zip(selected, rows, strict=True):
            assert Path(row[0]) == output / Path(ref[0]).name
            assert ref[1].endswith(" --limit 100")
            assert row[1] == (ref[1] if limited else ref[1].removesuffix(" --limit 100"))
            assert row[2:-1] == ref[2:-1] and not row[5]
            expected = flags(ref) if name == "dh_exact_first" else legacy_flags(ref)
            assert flags(row) == expected | {"--log_kv_ablation": mode}
            assert ladder_and_pool_bytes(row) == ladder_and_pool_bytes(ref)
        if name == "dh_exact_first":
            for suffix, changes in (
                ("no_log_full", {"--log_kv_no_log": "true"}),
                ("all_on_demand", {"--log_kv_ablation": "dh_exact_first_all_on_demand"}),
                ("all_on_demand_no_log",
                 {"--log_kv_ablation": "dh_exact_first_all_on_demand", "--log_kv_no_log": "true"}),
                ("all_on_demand_soft_log", {"--log_kv_ablation": "dh_exact_first_all_on_demand_soft_log"}),
                ("all_on_demand_capped_log", {"--log_kv_ablation": "dh_exact_first_all_on_demand_capped_log"}),
            ):
                variant_config = configs / f"eval_ablation_dh_exact_first_{suffix}.yaml"
                done, variant = _launcher(tmp_path, variant_config)
                assert done.returncode == 0, done.stderr
                assert {model, samples, "BASENAME|full.json"} <= set(done.stdout.splitlines())
                if suffix.startswith("all_on_demand"):
                    env = {"EVAL_MAIN": "0", "EVAL_LENGTHS": "32k,128k,256k,1m"}
                    done, four = _launcher(tmp_path, variant_config, env=env)
                    assert done.returncode == 0 and four[1:] == variant, done.stderr
                    variant = four
                variant_tag = f"{suffix}_tau4" if suffix.endswith("_capped_log") else suffix
                variant_output = output.parent / f"ulysses_k12_checkpoint_dh_exact_first_{variant_tag}_sink16"
                for ref, row in zip(rows, variant, strict=True):
                    assert Path(row[0]) == variant_output / Path(ref[0]).name
                    assert row[1:-1] == ref[1:-1]
                    assert flags(row) == flags(ref) | changes
        if formal or mode == "dh_exact_first_capped_log":
            full, = [row for row in rows if row[4] == "[131072]"]
            done, subset = _launcher(tmp_path, config, env={"EVAL_LENGTHS": "128k", "EVAL_SUITES": "ruler,turns"})
            assert done.returncode == 0 and samples in done.stdout.splitlines(), done.stderr
            assert len(full[3].split(",")) == 13
            assert subset == [[*full[:2], "niah_turns_128k", *full[3:]]]
            assert no_log[1] == subset[0][1].removesuffix(" --limit 100")
            assert no_log[2:-1] == subset[0][2:-1]
            assert flags(no_log) == legacy_flags(full) | {
                "--log_kv_ablation": "dh_exact_first", "--log_kv_no_log": "true",
            }

    ref, = [row for row in reference if row[4] == "[131072]"]
    for mode in ("deferred_flat", "deferred_hierarchical", "on_demand_flat", "no_log", "exact_only"):
        done, rows = _launcher(tmp_path, configs / f"eval_ablation_{mode}.yaml")
        assert done.returncode == 0 and len(rows) == 1, done.stderr
        assert model in done.stdout.splitlines()
        row, = rows
        assert Path(row[0]) == Path(first[0]).parent / f"ulysses_k12_checkpoint_{mode}" / "long128k"
        if mode in ("on_demand_flat", "no_log", "exact_only"):
            assert len(ref[3].split(",")) == 13
            assert row[1:-1] == [ref[1], "niah_turns_128k", ref[3], "[131072]", ""]
        else:
            assert row[1:-1] == ref[1:-1]
        assert flags(row) == legacy_flags(ref) | {"--log_kv_ablation": mode}
        assert ladder_and_pool_bytes(row) == ladder_and_pool_bytes(ref)

    for mode in ("deferred_flat", "single_stage", "on_demand_flat"):
        name = "a5_single_stage_no_log" if mode == "single_stage" else f"{mode}_no_log"
        done, rows = _launcher(tmp_path, configs / f"eval_ablation_{name}.yaml")
        assert done.returncode == 0 and len(rows) == 1, done.stderr
        assert model in done.stdout.splitlines()
        row, = rows
        assert Path(row[0]) == Path(first[0]).parent / f"ulysses_k12_checkpoint_{name}" / "long128k"
        assert row[1:-1] == [ref[1], "niah_turns_128k", ref[3], "[131072]", ""]
        assert flags(row) == legacy_flags(ref) | {"--log_kv_ablation": mode, "--log_kv_no_log": "true"}
        assert ladder_and_pool_bytes(row) == ladder_and_pool_bytes(ref)


def test_yaml_yarn_mode_and_result_basename_allow_overrides(tmp_path):
    config = tmp_path / "long.yaml"
    config.write_text("checkpoint_dir: /ckpt\neval_lengths: [32k, 128k]\nyarn_mode: fixed\neval_result_basename: full.json\n")
    done, rows = _launcher(tmp_path, config)
    assert done.returncode == 0 and "BASENAME|full.json" in done.stdout.splitlines(), done.stderr
    assert rows[0][0].endswith("/yarn4/long32k")
    done, rows = _launcher(tmp_path, config, env={"YARN_MODE": "per_length", "EVAL_RESULT_BASENAME": "trial.json"})
    assert done.returncode == 0 and "BASENAME|trial.json" in done.stdout.splitlines(), done.stderr
    assert "/yarn4/" not in rows[0][0]


def test_mass_ablation_respects_explicit_sample_overrides(tmp_path):
    config = ROOT / "exp/qwen8b-32k/eval_ablation_large_no_log.yaml"
    done, rows = _launcher(tmp_path, config, env=dict(RULER_LONG_SAMPLES="5", LONG_PPL_DOCS="3", LIMIT="2"))
    assert done.returncode == 0 and len(rows) == 4, done.stderr
    assert "SAMPLES|5|3" in done.stdout.splitlines()
    assert all(row[1].endswith(" --limit 2") for row in rows)


def test_no_log_requires_a_yaml_boolean(tmp_path):
    config = tmp_path / "no_log.yaml"
    config.write_text('checkpoint_dir: /ckpt\nlog_kv_no_log: "false"\n')
    done, rows = _launcher(tmp_path, config)
    assert done.returncode != 0 and not rows
    assert "log_kv_no_log must be a YAML boolean" in done.stderr


def test_the_launcher_runs_one_pass_per_length(tmp_path):
    config = tmp_path / "long.yaml"
    config.write_text("checkpoint_dir: /ckpt\noutput_path: /out\neval_lengths: [32k, 64k, 128k, 256k]\nlimit: 100\n"
                      "config_overrides:\n  n_layer: 28\n")
    done, passes = _launcher(tmp_path, config)
    assert done.returncode == 0, done.stderr
    assert [p[0] for p in passes] == ["/out/long32k", "/out/long64k", "/out/long128k", "/out/long256k"]
    overrides = [_overrides(p[1]) for p in passes]
    assert [o["block_size"] for o in overrides] == [33792, 66560, 132096, 263168]
    assert [o.get("rope_adjustments", {}).get("factor") for o in overrides] == [None, 2., 4., 8.]
    assert all(o["n_layer"] == 28 for o in overrides)
    assert all(p[1].endswith(" --limit 100") for p in passes)
    assert all("--config_overrides" not in p[6] and "--limit" not in p[6] for p in passes)  # only the pass's own
    assert passes[3][2] == ("babilong_256k,long_ppl_256k,long_ppl_books_256k,niah_turns_256k,longbench2_256k,"
                            "infinitebench_256k")
    assert "ruler_qa_squad" not in passes[3][3] and passes[3][4] == "[262144]"
    assert passes[0][5] == "long_ppl_32k,long_ppl_books_32k,infinitebench_32k"

    done, passes = _launcher(tmp_path, config, env=dict(EVAL_LENGTHS="128k", EVAL_SUITES="turns", YARN_MODE="fixed"))
    assert done.returncode == 0, done.stderr
    (out, args, main, niah, lengths, optional, _), = passes
    assert out == "/out/yarn4/long128k" and main == "niah_turns_128k" and niah == "none" and optional == ""
    done, passes = _launcher(tmp_path, config, env=dict(NIAH_ONLY="1", EVAL_LENGTHS="64k"))
    assert [p[2] for p in passes] == ["none"] and passes[0][3].startswith("niah_single_1")
    done, passes = _launcher(tmp_path, config, args=("piqa",))
    assert done.returncode != 0 and "EVAL_SUITES" in done.stdout and not passes  # task lists are not for this mode
    done, passes = _launcher(tmp_path, config, env=dict(EVAL_LENGTHS="48k"))
    assert done.returncode != 0 and not passes


def test_a_single_length_yaml_runs_as_before(tmp_path):
    config = tmp_path / "plain.yaml"
    config.write_text("checkpoint_dir: /ckpt\nlimit: 7\nconfig_overrides:\n  block_size: 66560\n")
    done, passes = _launcher(tmp_path, config)
    assert done.returncode == 0, done.stderr
    (out, args, *_rest, log_kv_args), = passes
    assert args == '--config_overrides {"block_size": 66560} --limit 7' and "--config_overrides" not in log_kv_args
    done, passes = _launcher(tmp_path, config, env=dict(LIMIT="2"))
    assert passes[0][1].endswith("--limit 2")


def test_the_full_evaluation_runs_the_main_line_then_every_length(tmp_path):
    """eval_main: the 32K main line (default lists, the YAML's limit, its overrides) into output_path, then the
    passes with long_limit samples per task, leaving out what the main line measured."""
    config = tmp_path / "full.yaml"
    config.write_text("checkpoint_dir: /ckpt\noutput_path: /out\neval_lengths: [32k, 64k]\neval_main: true\n"
                      "long_limit: 100\nconfig_overrides:\n  n_layer: 28\n")
    done, passes = _launcher(tmp_path, config)
    assert done.returncode == 0, done.stdout + done.stderr
    assert [p[0] for p in passes] == ["/out", "/out/long32k", "/out/long64k"]
    main_line, long32k, long64k = passes
    assert main_line[1] == '--config_overrides {"n_layer": 28}'  # no limit: the whole main line
    assert main_line[2].startswith("boolq,") and main_line[2].endswith(",niah_turns_32k,long_ppl_books_32k")
    assert "niah_single_2_words" in main_line[3] and main_line[4] == "[1024, 2048, 4096, 8192, 16384, 32768]"
    assert main_line[5] == "niah_turns_32k,long_ppl_books_32k"
    # 32K: what the main line did not measure (its turns and book curve, its eight needles at 32768).
    assert long32k[2] == "babilong_32k,long_ppl_32k,longbench2_32k,infinitebench_32k"
    assert long32k[3] == "ruler_vt,ruler_cwe,ruler_fwe,ruler_qa_squad,ruler_qa_hotpot"
    assert long64k[2].startswith("babilong_64k,") and len(long64k[3].split(",")) == 13
    assert all(p[1].endswith(" --limit 100") and _overrides(p[1])["n_layer"] == 28 for p in (long32k, long64k))
    done, passes = _launcher(tmp_path, config, env=dict(LIMIT="2"))  # a quick check: every run at 2
    assert [p[1].rsplit(" ", 1)[-1] for p in passes] == ["2", "2", "2"]
    done, passes = _launcher(tmp_path, config, env=dict(EVAL_LENGTHS="none"))  # the main line only
    assert [p[0] for p in passes] == ["/out"]
    tagged = tmp_path / "tagged.yaml"  # several methods on one checkpoint: one folder each
    tagged.write_text("checkpoint_dir: /ckpt\neval_lengths: [64k]\neval_main: true\neval_tag: full_query\n")
    done, passes = _launcher(tmp_path, tagged)
    assert [p[0] for p in passes] == ["/ckpt/evaluate/full_query", "/ckpt/evaluate/full_query/long64k"]
    done, passes = _launcher(tmp_path, config, env=dict(EVAL_MAIN="0"))  # the lengths only, as eval_long_*.yaml
    assert [p[0] for p in passes] == ["/out/long32k", "/out/long64k"]
    assert passes[0][2].endswith("niah_turns_32k,longbench2_32k,infinitebench_32k")


def _majob_long_eval(tmp_path, context_length, env=None, main=None, niah=None):
    """majob.sh's post-training long-context block, with torchrun printing its arguments."""
    source = (ROOT / "majob.sh").read_text()
    lines = source.splitlines()
    default = {name: subprocess.run(["bash", "-c", "\n".join(l for l in lines if l.startswith(name + "=")) + f'\necho "${name}"'],
                                    capture_output=True, text=True).stdout.strip()
               for name in ("DEFAULT_BENCHMARKS", "DEFAULT_NIAH_BENCHMARKS")}
    main = default["DEFAULT_BENCHMARKS"].rstrip(",") + ",niah_turns_32k,long_ppl_books_32k" if main is None else main
    niah = default["DEFAULT_NIAH_BENCHMARKS"] if niah is None else niah
    block = source[source.index("# 长文本评测（训练后接着跑"):source.index("# 清理 barrier 目录（rank 0 负责）")]
    config = tmp_path / "train.yaml"
    config.write_text(f"save_path: /ckpt\ncontext_length: {context_length}\n")
    stub = f'''fakepython() {{ if [ "$1" = "-m" ]; then printf 'CALL'; printf ' <%s>' "$@"; printf '\\n'; else "{sys.executable}" "$@"; fi; }}
python() {{ "{sys.executable}" "$@"; }}
PYTHON_BIN=fakepython
CONFIG_FILE={config}
SAVE_DIR=/ckpt
EVAL_OUTPUT_DIR=/ckpt/evaluate
NODE_RANK=0; NUM_NODES=1; GPUS_PER_NODE=8; MASTER_ADDR=localhost; EVAL_MASTER_PORT=6001; NIAH_MASTER_PORT=6002
EVAL_LOG_KV_ARGS="--log_kv_B 128"
BENCHMARKS="{main}"
NIAH_BENCHMARKS="{niah}"
EVAL_MAX_SEQ_LENGTHS='[1024, 2048, 4096, 8192, 16384, 32768]'
'''
    environment = {k: v for k, v in os.environ.items()
                   if k not in ("EVAL_LENGTHS", "EVAL_SUITES", "YARN_MODE", "NIAH_ONLY", "LONG_PPL_DATA", "LONG_PPL_BOOKS")}
    done = subprocess.run(["bash", "-c", stub + block + 'echo "OPTIONAL=${EVAL_OPTIONAL_TASKS:-}|BOOKS=${LONG_PPL_BOOKS:-}"'],
                          capture_output=True, text=True, cwd=ROOT, env={**environment, **(env or {})})
    calls = []
    for line in done.stdout.splitlines():
        if line.startswith("CALL"):
            args = line[len("CALL <"):-1].split("> <")
            call = {k: args[args.index(k) + 1] for k in ("--benchmark", "--output_path", "--config_overrides",
                                                         "--limit", "--metadata")}
            call["--master_port"] = next(a.split("=", 1)[1] for a in args if a.startswith("--master_port="))
            calls.append(call)
    return done, calls


def test_majob_runs_the_long_passes_after_training(tmp_path):
    done, calls = _majob_long_eval(tmp_path, 32768, env=dict(LONG_PPL_BOOKS="/books"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert [c["--output_path"] for c in calls] == ["/ckpt/evaluate/long32k"] * 2 + [
        f"/ckpt/evaluate/long{n}" for n in ("64k", "128k", "256k", "512k", "1m") for _ in range(2)]
    # 32K: only what the main line did not measure (its main stage ran the turns and the book curve, its NIAH
    # stage the eight needles at 32768).
    assert calls[0]["--benchmark"] == "babilong_32k,long_ppl_32k,longbench2_32k,infinitebench_32k"
    assert calls[1]["--benchmark"] == "ruler_vt,ruler_cwe,ruler_fwe,ruler_qa_squad,ruler_qa_hotpot"
    assert calls[2]["--benchmark"] == ("babilong_64k,long_ppl_64k,long_ppl_books_64k,niah_turns_64k,longbench2_64k,"
                                       "infinitebench_64k")
    assert len(calls[7]["--benchmark"].split(",")) == 12 and "ruler_qa_squad" not in calls[7]["--benchmark"]
    for length, call in zip(("512k", "1m"), calls[8::2]):
        assert call["--benchmark"] == (f"babilong_{length},long_ppl_{length},long_ppl_books_{length},"
                                       f"niah_turns_{length},longbench2_{length}")
    overrides = [json.loads(c["--config_overrides"]) for c in calls[::2]]
    assert [o["block_size"] for o in overrides] == [33792, 66560, 132096, 263168, 525312, 1049600]
    assert [o.get("rope_adjustments", {}).get("factor") for o in overrides] == [None, 2., 4., 8., 16., 32.]
    assert all(c["--limit"] == "100" for c in calls)
    assert [json.loads(c["--metadata"])["max_seq_lengths"] for c in calls[1::2]] == [
        [32768], [65536], [131072], [262144], [524288], [1048576],
    ]
    assert [c["--master_port"] for c in calls[:2]] == ["6001", "6002"]
    assert "BOOKS=/books" in done.stdout

    done, calls = _majob_long_eval(tmp_path, 4096)
    assert done.returncode == 0 and not calls and "训练长度 4096 不到 32K" in done.stdout
    done, calls = _majob_long_eval(tmp_path, 32768, env=dict(EVAL_LENGTHS="none"))
    assert done.returncode == 0 and not calls and "跳过长文本评测" in done.stdout
    done, calls = _majob_long_eval(tmp_path, 32768, env=dict(NIAH_ONLY="1", EVAL_LENGTHS="64k"), main="none")
    assert [c["--benchmark"].split(",")[0] for c in calls] == ["niah_single_1"]
    done, calls = _majob_long_eval(tmp_path, 32768, env=dict(EVAL_LENGTHS="128k", YARN_MODE="fixed",
                                                             EVAL_SUITES="turns"))
    assert [c["--output_path"] for c in calls] == ["/ckpt/evaluate/yarn4/long128k"]
