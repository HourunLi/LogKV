"""Million-token data protocols and launch configuration, without loading a language model."""
import ast
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_passes_have_the_right_windows_factors_and_tasks():
    plan = load("ultra_plan", "long_eval_plan.py")
    passes = plan.plan("512k,1m")
    assert [p["length"] for p in passes] == [524288, 1048576]
    assert [p["factor"] for p in passes] == [16., 32.]
    assert [p["config_overrides"]["block_size"] for p in passes] == [525312, 1049600]
    for p in passes:
        assert len(p["niah"]) == 12 and "ruler_qa_squad" not in p["niah"]
        assert p["main"] == [f"{stem}_{p['name']}" for stem in
                              ("babilong", "long_ppl", "long_ppl_books", "niah_turns", "longbench2")]
    assert plan.plan("32k,64k,128k,256k")[-1]["main"][-1] == "infinitebench_256k"
    mixed = plan.plan("256k,512k,1m", suites="infinitebench,longbench2")
    assert [p["main"] for p in mixed] == [
        ["longbench2_256k", "infinitebench_256k"], ["longbench2_512k"], ["longbench2_1m"],
    ]
    ultra = plan.plan("512k,1m", suites="infinitebench,longbench2")
    assert [p["main"] for p in ultra] == [["longbench2_512k"], ["longbench2_1m"]]
    with pytest.raises(ValueError, match="InfiniteBench"):
        plan.plan("1m", suites="infinitebench")


@pytest.mark.parametrize(("config", "lengths"), [
    ("eval_ulysses_copy_pool_k12_p1024_per_token.yaml", "1m"),
    ("eval_ulysses_k12_checkpoint_k24_p1024_hybrid.yaml", "512k,1m"),
    ("eval_ablation_a2_single_cluster.yaml", "512k,1m"),
])
def test_ultra_only_launch_filters_inherited_infinitebench(tmp_path, config, lengths):
    from test_long_eval_plan import _launcher

    path = ROOT / "exp" / "qwen8b-32k" / config
    done, passes = _launcher(tmp_path, path, env={"EVAL_LENGTHS": lengths, "EVAL_MAIN": "0"})
    assert done.returncode == 0, done.stderr
    assert "InfiniteBench" in done.stderr
    assert [Path(p[0]).name for p in passes] == [f"long{length}" for length in lengths.split(",")]
    for length, entry in zip(lengths.split(","), passes):
        assert entry[2] == (f"babilong_{length},long_ppl_{length},long_ppl_books_{length},"
                            f"niah_turns_{length},longbench2_{length}")
        assert len(entry[3].split(",")) == 12 and "ruler_qa_squad" not in entry[3]


def test_both_models_have_the_same_evaluation_entries():
    def config(path):
        data = yaml.safe_load(path.read_text())
        base = config(path.parent / data.pop("config")) if data.get("config") else {}
        return {**base, **data}

    folders = [ROOT / "exp" / model for model in ("qwen1.7b-32k", "qwen8b-32k")]
    # These two 8B subsets inherit full recipes but intentionally select fewer passes.
    subsets = {"eval_full_cpt_dense_subset.yaml": ["128k"], "eval_full_word_first_subset.yaml": ["128k", "1m"]}
    for pattern in ("eval_full_*.yaml", "eval_long_*.yaml"):
        shared = {p.name for p in folders[0].glob(pattern)}
        extra = set(subsets) if pattern == "eval_full_*.yaml" else set()
        assert shared.isdisjoint(extra)
        assert {p.name for p in folders[1].glob(pattern)} == shared | extra
    for folder in folders:
        assert not list(folder.glob("eval_512k_1m_*.yaml"))
        assert not list(folder.glob("eval_long[0-9]*.yaml"))
        source = config(folder / "arc_gamma_k12_b128_p1024_2k.yaml")
        for path in folder.glob("eval_full_*.yaml"):
            data = config(path)
            if path.name == "eval_full_dense.yaml":
                assert data["checkpoint_dir"] == source["ckpt_dir"]
            else:
                assert data["save_path"] == source["save_path"]
            dense = path.stem.removesuffix("_subset") in {"eval_full_dense", "eval_full_cpt_dense"}
            assert bool(data.get("log_kv_dense_mode")) == dense
            if path.name in subsets:
                assert data["eval_lengths"] == subsets[path.name]
                assert data["eval_main"] is False and data["long_limit"] == 50
                continue
            assert data["eval_lengths"] == ["32k", "64k", "128k", "256k", "512k", "1m"]
            assert data["eval_main"] is True and data["long_limit"] == 100


@pytest.mark.parametrize("model", ["qwen1.7b-32k", "qwen8b-32k"])
def test_eval_shell_selects_only_the_requested_long_lengths(tmp_path, model):
    from test_long_eval_plan import _launcher

    path = ROOT / "exp" / model / "eval_full_word_first_query.yaml"
    done, passes = _launcher(tmp_path, path)
    assert done.returncode == 0, done.stderr
    assert [Path(p[0]).name for p in passes] == [
        "full_word_first_query", "long32k", "long64k", "long128k", "long256k", "long512k", "long1m",
    ]
    for length, entry in zip(("512k", "1m"), passes[-2:]):
        assert entry[2] == (f"babilong_{length},long_ppl_{length},long_ppl_books_{length},"
                            f"niah_turns_{length},longbench2_{length}")

    done, passes = _launcher(tmp_path, path, env={"EVAL_LENGTHS": "512k,1m"})
    assert done.returncode == 0, done.stderr
    assert [Path(p[0]).name for p in passes] == ["long512k", "long1m"]
    for length, entry in zip(("512k", "1m"), passes):
        assert Path(entry[0]).parent.name == "full_word_first_query"
        assert entry[1].endswith("--limit 100")
        assert entry[2] == f"babilong_{length},long_ppl_books_{length},longbench2_{length}"
        assert len(entry[3].split(",")) == 12 and "ruler_qa_hotpot" in entry[3]

    done, passes = _launcher(tmp_path, path, env={"EVAL_LENGTHS": "1M, 512K", "EVAL_SUITES": "ppl,turns"})
    assert done.returncode == 0, done.stderr
    assert [p[2] for p in passes] == ["long_ppl_512k,niah_turns_512k", "long_ppl_1m,niah_turns_1m"]

    done, passes = _launcher(tmp_path, path, env={"EVAL_LENGTHS": "512k", "EVAL_MAIN": "1"})
    assert done.returncode == 0, done.stderr
    assert [Path(p[0]).name for p in passes] == ["full_word_first_query", "long512k"]


def test_named_million_token_tasks_are_checked_against_the_window():
    source = ast.parse((ROOT / "eval.py").read_text())
    nodes = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "_check_task_lengths"
             or isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_LENGTH_NAMED_TASK" for t in node.targets)]
    scope = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "eval.py", "exec"), scope)
    check = scope["_check_task_lengths"]
    check(["babilong_1m", "long_ppl_books_1m_1m", "longbench2_1m", "niah_turns_1m"], 1049600)
    with pytest.raises(ValueError, match="1048576"):
        check(["long_ppl_books_1m_8k"], 525312)
    with pytest.raises(ValueError, match="longbench2_512k"):
        check(["longbench2_512k"], 1049600)


def test_babilong_ordinary_arrow_is_offline_and_requires_no_links_or_renames(tmp_path, monkeypatch):
    import datasets
    import requests
    from unused import long_eval_download as prep

    monkeypatch.setenv("BABILONG_DIR", str(tmp_path / "babilong"))
    rows = [dict(input=f"Mary went to the kitchen. {i}", question="Where is Mary?", target="kitchen") for i in range(100)]
    raw = json.dumps(rows).encode()
    names = [f"data/qa{i}/{length}.json" for i in range(1, 6) for length in ("512k", "1M")]
    monkeypatch.setattr(prep, "hub_info", lambda repo: SimpleNamespace(sha="pinned", siblings=[
        SimpleNamespace(rfilename=n, size=len(raw), lfs={"sha256": hashlib.sha256(raw).hexdigest()}) for n in names]))
    calls = []

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_content(self, **kwargs): yield raw

    def get(url, **kwargs):
        calls.append(url)
        assert "/resolve/pinned/" in url
        return Response()

    monkeypatch.setattr(requests, "get", get)
    forbidden = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no links, renames, or dataset builders"))
    monkeypatch.setattr(os, "symlink", forbidden)
    monkeypatch.setattr(os, "rename", forbidden)
    monkeypatch.setattr(os, "replace", forbidden)
    monkeypatch.setattr(datasets, "load_dataset", forbidden)
    for length in ("512k", "1m"):
        lines = []
        prep.prepare_babilong(length, lines)
        assert sum("offline reload: ok" in line for line in lines) == 5
        data = prep.babi_utils().load_dataset(length=length, qa_split="qa1")["qa1"]
        assert len(data) == 100 and data[0]["target"] == "kitchen"
        assert data.cache_files  # memory-mapped ordinary Arrow, not a per-rank in-memory copy
        assert all(not Path(item["filename"]).is_symlink() for item in data.cache_files)
    assert len(calls) == 10
    prep.prepare_babilong("1m", [])
    assert len(calls) == 10  # complete ordinary files are reusable
    path = prep.babi_utils().plain_paths("1m", "qa1")[0]
    path.write_bytes(b"/a/flattened/link\0")
    with pytest.raises(ValueError, match="unreadable ordinary"):
        prep.babi_utils().load_plain("1m", "qa1")


def test_bad_download_cannot_be_used_as_babilong(tmp_path, monkeypatch):
    import requests
    from unused import long_eval_download as prep
    monkeypatch.setattr(prep, "hub_info", lambda repo: SimpleNamespace(sha="revision", siblings=[
        SimpleNamespace(rfilename="data/qa1/1M.json", size=4, lfs={"sha256": "f" * 64})]))

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def raise_for_status(self): pass
        def iter_content(self, **kwargs): yield b"oops"

    monkeypatch.setattr(requests, "get", lambda *a, **kw: Response())
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prep.download_plain("someone/data", "data/qa1/1M.json", tmp_path, [])


def test_ruler_extension_caps_only_new_lengths_and_marks_the_protocol(monkeypatch):
    from litgpt import ruler_patch as patch

    monkeypatch.setattr(patch, "LONG_RULER_MIN", 64)
    monkeypatch.setenv("RULER_LONG_SAMPLES", "2")
    calls = []

    def generate(haystack, TOKENIZER=None, *, max_seq_length, type_haystack, num_samples=500):
        calls.append((len(haystack), num_samples, max_seq_length))
        return [dict(length=max_seq_length) for _ in range(num_samples)]

    module = SimpleNamespace(__name__="lm_eval.tasks.ruler.niah_utils", generate_samples=generate)
    patch._patch_long_ruler_module(module)
    tok = lambda text, **kw: {"input_ids": text.split()}
    short = module.generate_samples(["a", "b"], TOKENIZER=tok, max_seq_length=32, type_haystack="essay")
    assert calls[-1] == (2, 500, 32) and "logkv_ruler_protocol" not in short[0]
    long = module.generate_samples(["a", "b"], TOKENIZER=tok, max_seq_length=128, type_haystack="essay")
    assert calls[-1][0] > 128 and calls[-1][1:] == (2, 128)
    assert long[0]["logkv_ruler_protocol"] == "extended-v1" and long[0]["logkv_haystack_repeats"] > 1


def test_ruler_bare_yaml_modules_receive_the_same_patch(monkeypatch):
    import lm_eval.utils as utils
    from litgpt import ruler_patch as patch

    monkeypatch.setattr(utils, "import_function", utils.import_function)
    patch._patch_yaml_function_imports()
    folder = Path(utils.__file__).parent / "tasks/ruler"
    for name, entry in (("vt", "sys_vartrack_w_noise_random"), ("cwe", "sys_word_pair_random"),
                        ("fwe", "sys_kwext"), ("qa_hotpot", "generate_samples")):
        config = utils.load_yaml_config(str(folder / f"{name}.yaml"))
        fn = inspect.unwrap(config["custom_dataset"])
        assert getattr(fn.__globals__[entry], "_logkv_long_ruler", False), name


def test_ruler_arrow_cache_reuses_full_rows_and_rejects_an_incomplete_copy(tmp_path, monkeypatch):
    import datasets

    from litgpt import ruler_dataset_cache as cache

    monkeypatch.setenv("RULER_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("RULER_LONG_SAMPLES", "4")
    monkeypatch.delenv("RULER_DATASET_CACHE_DIR", raising=False)
    monkeypatch.delenv("RULER_DATASET_PREPARE", raising=False)
    monkeypatch.setattr(cache.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(cache, "_generator_version", lambda: ["test"])
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("first vocabulary")
    calls = []

    def niah_single_1(**kwargs):
        count = int(os.environ["RULER_LONG_SAMPLES"])
        calls.append(count)
        rows = [{"input": f"prompt {i}", "outputs": [str(i)], "max_length": 1048576} for i in range(count)]
        return {"test": datasets.Dataset.from_list(rows)}

    build = cache.cached_builder(niah_single_1, "/lm_eval/tasks/ruler/niah_utils.py")
    kwargs = dict(pretrained=str(tmp_path), max_seq_lengths=[1048576])
    with cache.evaluation_sample_limit(2):
        assert list(build(**kwargs)["test"]["input"]) == ["prompt 0", "prompt 1"]
        assert len(build(**kwargs)["test"]) == 2
    assert calls == [2]

    monkeypatch.setenv("RULER_DATASET_PREPARE", "1")
    assert len(build(**kwargs)["test"]) == 4
    monkeypatch.delenv("RULER_DATASET_PREPARE")
    shared = cache.shared_cache_dir()
    monkeypatch.setenv("RULER_DATASET_CACHE_DIR", str(shared))
    with cache.evaluation_sample_limit(1):
        assert list(build(**kwargs)["test"]["input"]) == ["prompt 0"]
    assert calls == [2, 4]

    tokenizer.write_text("different vocabulary")
    with pytest.raises(FileNotFoundError, match="No matching RULER dataset"):
        build(**kwargs)
    tokenizer.write_text("first vocabulary")
    [published] = shared.glob("*.arrow")
    published.write_bytes(published.read_bytes()[:20])
    with pytest.raises(FileNotFoundError, match="No matching RULER dataset"):
        build(**kwargs)
    assert calls == [2, 4]


def test_long_niah_uses_a_bounded_number_of_probes_and_preserves_turns(monkeypatch):
    from lm_eval.tasks.ruler import niah_utils, prepare_niah
    from transformers import BatchEncoding

    from eval_tasks.niah_turns.niah_turns_utils import SEPARATOR, turns_of
    from litgpt import ruler_patch as patch

    monkeypatch.setattr(patch, "LONG_RULER_MIN", 32768)
    monkeypatch.setenv("RULER_LONG_SAMPLES", "2")
    monkeypatch.setattr(prepare_niah, "cached_sent_tokenize", lambda text: text.split(". "))
    module = SimpleNamespace(**vars(prepare_niah))
    patch._patch_long_ruler_module(module)
    tokenizations = []

    def tokenizer(text, **kwargs):
        tokenizations.append(text.count(" "))
        return BatchEncoding({"input_ids": text.split()})

    haystack = ("A short sentence ends here. " * 8000).split()
    args = dict(TOKENIZER=tokenizer, max_seq_length=32768, template=niah_utils.TEMPLATE,
                type_haystack="essay", type_needle_k="words", type_needle_v="numbers",
                num_needle_q=4, tokens_to_generate=384)
    initial_state = random.getstate()
    rows = module.generate_samples(haystack, **args)
    assert random.getstate() == initial_state
    assert len(tokenizations) <= 8 and len(rows) == 2
    for row in rows:
        assert row["logkv_ruler_protocol"] == "extended-niah-fit-v1"
        prompt = row["input"] + " " + row["gen_prefix"]
        assert 31744 <= row["length"] == len(prompt.split()) + 384 <= 32768
        sample = turns_of(row)
        context, *questions = sample["input"].split(SEPARATOR)
        assert len(questions) == len(sample["outputs"]) == 4
        assert all(answer in context for answer in sample["outputs"])


def test_long_vt_fits_the_rendered_prompt_with_its_fewshot_example(monkeypatch):
    import lm_eval.utils as utils
    from transformers import BatchEncoding

    from litgpt import ruler_patch as patch

    monkeypatch.setattr(patch, "LONG_RULER_MIN", 32768)
    monkeypatch.setenv("RULER_LONG_SAMPLES", "2")
    monkeypatch.setattr(utils, "import_function", utils.import_function)
    patch._patch_yaml_function_imports()
    folder = Path(utils.__file__).parent / "tasks/ruler"
    fn = inspect.unwrap(utils.load_yaml_config(str(folder / "vt.yaml"))["custom_dataset"])
    tokenizations = []

    def tokenizer(text, **kwargs):
        tokenizations.append(text.count(" "))
        return BatchEncoding({"input_ids": text.split()})

    monkeypatch.setitem(fn.__globals__, "get_tokenizer", lambda *args: tokenizer)
    rows = list(fn(pretrained="unused", max_seq_lengths=[32768])["test"])
    assert len(rows) == 2
    # The small upstream few-shot example uses its original increment. The long
    # examples need only a short probe and a few full-size tokenizations.
    assert sum(n > 15000 for n in tokenizations) <= 8
    for row in rows:
        assert row["logkv_ruler_protocol"] == "extended-vt-fit-v1"
        assert row["input"].count("Memorize and track") == 2
        prompt = row["input"] + " " + row["gen_prefix"]
        assert 31744 <= row["length"] == len(prompt.split()) + 30 <= 32768
        assert all(answer in row["input"] for answer in row["outputs"])


def test_long_hotpot_fits_each_question_through_yaml(monkeypatch):
    import lm_eval.utils as utils
    from litgpt import ruler_patch as patch

    monkeypatch.setenv("RULER_LONG_SAMPLES", "2")
    monkeypatch.setattr(patch, "LONG_RULER_MIN", 8192)
    monkeypatch.setattr(utils, "import_function", utils.import_function)
    patch._patch_yaml_function_imports()
    folder = Path(utils.__file__).parent / "tasks/ruler"
    load_hotpot = inspect.unwrap(utils.load_yaml_config(str(folder / "qa_hotpot.yaml"))["custom_dataset"])
    docs = [f"id{i} " + "word " * (1 + i % 64) for i in range(512)]
    qas = [dict(query=f"Question {i}?", outputs=[f"Answer {i}"], context=[i, i + 500],
                more_context=[i, i + 10]) for i in range(2)]

    def tokenizer(text, *, truncation=False):
        assert not truncation
        return SimpleNamespace(input_ids=text.split())

    monkeypatch.setitem(load_hotpot.__globals__, "read_hotpotqa", lambda: (qas, docs))
    monkeypatch.setitem(load_hotpot.__globals__, "get_tokenizer", lambda *args: tokenizer)
    kwargs = dict(pretrained="unused", max_seq_lengths=[8192])
    rows = list(load_hotpot(**kwargs)["test"])
    assert len(rows) == 2
    for index, row in enumerate(rows):
        assert row["index"] == index and row["max_length"] == 8192
        assert row["logkv_ruler_protocol"] == "extended-qa-fit-v1"
        assert row["gen_prefix"] == "Answer:"
        assert row["outputs"] == qas[index]["outputs"]
        assert row["input"].endswith(qas[index]["query"])
        prompt = row["input"] + " " + row["gen_prefix"]
        assert 8192 - 1024 <= row["length"] == len(tokenizer(prompt).input_ids) + 32 <= 8192
        selected = [int(doc_id) for doc_id in re.findall(r"\nid(\d+) ", row["input"])]
        assert set(qas[index]["context"] + qas[index]["more_context"]) <= set(selected)
        assert len(selected) == len(set(selected))

    random_state = random.getstate()
    try:
        random.seed(123)
        assert list(load_hotpot(**kwargs)["test"]) == rows
    finally:
        random.setstate(random_state)

    generate = load_hotpot.__globals__["generate_samples"]
    short_rows = generate(tokenizer, docs, qas, 4096, num_samples=2)
    assert len(short_rows) == 2 and all("logkv_ruler_protocol" not in row for row in short_rows)
    with pytest.raises(ValueError, match=r"QA sample 0 could not fit 8192 tokens"):
        generate(tokenizer, docs[:3], [dict(qas[0], context=[0], more_context=[])], 8192, num_samples=1)


@pytest.mark.parametrize("length", [524288, 1048576])
def test_long_cwe_retains_ten_answers_and_fits_the_budget(monkeypatch, length):
    import lm_eval.utils as utils
    from litgpt import ruler_patch as patch

    monkeypatch.setenv("RULER_LONG_SAMPLES", "1")
    vocab = tuple(f"word{i:06d}" for i in range(180_000))
    monkeypatch.setattr(patch, "_cwe_vocabulary", lambda path: vocab)
    monkeypatch.setattr(utils, "import_function", utils.import_function)
    patch._patch_yaml_function_imports()
    folder = Path(utils.__file__).parent / "tasks/ruler"
    fn = inspect.unwrap(utils.load_yaml_config(str(folder / "cwe.yaml"))["custom_dataset"])
    generate = fn.__globals__["sys_word_pair_random"]

    def tokenizer(text, *, truncation=False):
        assert not truncation
        return SimpleNamespace(input_ids=text.split())

    [row] = generate(2, length, tokenizer=tokenizer)
    prompt = row["input"] + "\n\n" + row["gen_prefix"]
    assert length - 4096 <= row["length"] == len(tokenizer(prompt).input_ids) + 120 <= length
    assert row["max_length"] == length
    assert row["logkv_ruler_protocol"] == "extended-cwe-nvidia-v1"
    words = re.findall(r"\b\d+\. (.*?)(?= \d+\. |\nQuestion:)", row["input"])
    counts = Counter(words)
    answers = set(row["outputs"])
    assert len(answers) == 10
    assert counts.keys() <= set(vocab)
    assert {counts.pop(word) for word in answers} == {30}
    assert set(counts.values()) == {3}
    assert generate(2, length, tokenizer=tokenizer) == [row]


def test_long_fwe_fits_the_rendered_prompt_and_preserves_the_ranked_words(monkeypatch):
    import lm_eval.utils as utils
    from litgpt import ruler_patch as patch

    monkeypatch.setenv("RULER_LONG_SAMPLES", "1")
    monkeypatch.setattr(patch, "LONG_RULER_MIN", 8192)
    monkeypatch.setattr(utils, "import_function", utils.import_function)
    patch._patch_yaml_function_imports()
    folder = Path(utils.__file__).parent / "tasks/ruler"
    fn = inspect.unwrap(utils.load_yaml_config(str(folder / "fwe.yaml"))["custom_dataset"])
    generate = fn.__globals__["sys_kwext"]
    config = fn.__globals__["CONFIG"]

    def tokenizer(text, *, truncation=False):
        assert not truncation
        return SimpleNamespace(input_ids=text.split())

    [row] = generate(tokenizer, 8192, num_samples=2)
    prompt = row["input"] + " " + row["gen_prefix"]
    assert 8192 - 1024 <= row["length"] == len(tokenizer(prompt).input_ids) + 50 <= 8192
    assert row["logkv_ruler_protocol"] == "extended-fwe-fit-v1"
    opening, question = config["template"].split("{context}")
    counts = Counter(row["input"].removeprefix(opening).removesuffix(question).split())
    assert counts.pop("...") > counts[row["outputs"][0]]
    assert row["outputs"] == [word for word, count in counts.most_common(3)]
    assert generate(tokenizer, 8192, num_samples=2) == [row]


@pytest.mark.parametrize("entry", ["sys_word_pair_random", "sys_kwext"])
def test_word_tasks_keep_the_upstream_generator_at_256k(monkeypatch, entry):
    from litgpt import ruler_patch as patch

    monkeypatch.setenv("RULER_LONG_SAMPLES", "1")

    def generate(max_seq_length, num_samples=500):
        return [{"length": 197521, "max_length": max_seq_length, "num_samples": num_samples}]

    module = SimpleNamespace(**{entry: generate})
    patch._patch_long_ruler_module(module)
    assert getattr(module, entry)(262144) == generate(262144)


def test_ruler_cwe_download_verifies_and_reuses_the_pinned_payload(tmp_path, monkeypatch):
    import requests
    from litgpt import ruler_patch as patch
    from unused import long_eval_download as prep

    payload = b'{"0":"apple","1":"pear"}'
    monkeypatch.setenv("RULER_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(patch, "RULER_CWE_WORDS_SHA256", hashlib.sha256(payload).hexdigest())
    target = patch._cwe_wordlist_file()
    fetches = []
    response = SimpleNamespace(content=b"git-lfs pointer", raise_for_status=lambda: None)

    def get(url, timeout):
        fetches.append(url)
        return response

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prep.prepare_ruler_cwe([])
    assert not target.exists()
    response.content = payload
    assert prep.prepare_ruler_cwe([]) == target
    assert patch._cwe_vocabulary(target) == ("apple", "pear")
    assert prep.prepare_ruler_cwe([]) == target
    assert fetches == [patch.RULER_CWE_WORDS_URL] * 2


def test_long_ppl_curves_select_the_same_longer_documents(tmp_path, monkeypatch):
    utils = load("ultra_ppl", "eval_tasks/long_ppl/long_ppl_utils.py")
    monkeypatch.setenv("LONG_PPL_BOOKS", str(tmp_path / "books.jsonl"))
    monkeypatch.setenv("LONG_PPL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LONG_PPL_DOCS", "2")
    (tmp_path / "books.jsonl").write_text("\n".join(json.dumps({"text": " ".join([word] * n)})
                                                   for word, n in (("short", 40), ("long", 100), ("second", 80))))

    class Tokenizer:
        def __call__(self, text, **kw): return {"input_ids": text.split()}
        def decode(self, ids): return " ".join(ids)

    monkeypatch.setattr(utils, "TAIL", 4)
    monkeypatch.setattr(utils, "_tokenizer", lambda kw: ("word-tokenizer", Tokenizer()))
    calls = []
    original = utils._documents

    def docs(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(utils, "_documents", docs)
    a = utils.long_ppl_books(point=32, min_length=64)["test"]
    b = utils.long_ppl_books(point=64, min_length=64)["test"]
    assert calls[0] == calls[1] and len(calls[0]) == 2
    assert a[0]["context"].split()[0] == b[0]["context"].split()[0] == "long"
    assert a[0]["tail_tokens"] == b[0]["tail_tokens"] == 4
    assert [row["length"] for row in b] == [64, 64]
    for point in ("512k", "1m"):
        config = yaml.safe_load((ROOT / f"eval_tasks/long_ppl/long_ppl_books_{point}_{point}.yaml").read_text())
        assert config["dataset_kwargs"]["min_length"] == 1048576


def test_all_new_task_groups_are_registered():
    from lm_eval.tasks import TaskManager
    manager = TaskManager(include_path=str(ROOT / "eval_tasks"), metadata={"pretrained": "unused"})
    for length in ("512k", "1m"):
        assert {f"babilong_qa{i}_{length}" for i in range(1, 6)} <= set(manager.all_tasks)
        assert {f"long_ppl_{length}", f"niah_turns_{length}"} <= set(manager.all_tasks)
        assert {f"babilong_{length}", f"long_ppl_books_{length}", f"longbench2_{length}"} <= set(manager.all_groups)


def test_book_downloader_scans_until_the_shared_million_token_selection_is_full(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    import transformers
    from unused import long_eval_download as prep
    fetch = load("ultra_fetch_books", "unused/fetch_long_eval_data.py")
    utils = load("ultra_download_ppl", "eval_tasks/long_ppl/long_ppl_utils.py")
    monkeypatch.setattr(utils, "LONGEST_1M", 64)  # exercise threshold logic with small real files
    monkeypatch.setattr(fetch, "_long_ppl_utils", lambda: utils)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("LONG_PPL_BOOKS", raising=False)
    monkeypatch.setenv("LONG_PPL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("LONG_PPL_DOCS", "2")
    names = ["data/train-0.parquet", "data/train-1.parquet", "data/train-2.parquet"]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_repo_files", lambda *a, **kw: names)

    class Tokenizer:
        def __call__(self, text, **kw): return {"input_ids": [1 if w == "first" else 2 for w in text.split()]}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    calls = []

    def download(repo, name, folder, lines):
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"text": ["short", " ".join(["first" if name == names[0] else "second"] * 80)]}), path)
        calls.append(name)
        return path

    monkeypatch.setattr(prep, "download_plain", download)
    forbidden = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("no hub links or renames"))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    monkeypatch.setattr(os, "rename", forbidden)
    monkeypatch.setattr(os, "replace", forbidden)
    lines = []
    root = fetch.fetch_ppl_books("someone/books", "local-tokenizer", lines, longest=64)
    assert calls == names[:2]
    assert root == str(tmp_path / "long_ppl_books_1m/someone--books")
    fetch.cache_ppl_books(root, "local-tokenizer", lines, longest=64)
    docs = utils._documents({"pretrained": "local-tokenizer"}, 64, env="LONG_PPL_BOOKS")
    assert docs == [[1] * 64, [2] * 64]
