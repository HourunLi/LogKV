"""D19 CPU checks for local re-selection, paired inference, sampling and D13 isolation."""

import functools
import itertools
import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from litgpt import alpha_log_kv as alpha
from unused import niah_d19 as d19
from unused import niah_needle_trace as trace
from test_niah_d15 import F_CONFIG, make_reports, tiny_lm

CONFIG = F_CONFIG.replace("span32.yaml", "span32_p3.yaml")


def test_p3_joint_reconsiders_accepted_victims_and_refill():
    cut = alpha.cut_spans(
        [[(10, True)]], [list(range(10))], [list(range(10, 20))], [[False] * 5 + [True] + [False] * 3 + [True]], 10, 10
    )
    scores = [1.0, 1.15, 0.8]
    assert alpha.choose_spans(cut, scores, 10, swap_policy="p3").positions == [list(range(10, 20))]
    # 6*1.15 + 4*.8 < 10*1.1. A higher value refill makes the new combination win.
    joint = alpha.choose_spans(cut, scores, 10, swap_policy="p3_joint")
    assert joint.positions == [list(range(10))]
    assert joint.archive == [list(range(10, 20))]
    for refill in (1.025, 1.05):
        assert alpha.choose_spans(cut, [1.0, 1.15, refill], 10, swap_policy="p3_joint").positions == [
            list(range(10, 20))
        ]


def test_joint_matches_exhaustive_local_sets_from_p3_attempts():
    rng = random.Random(19)
    changes = 0
    for _ in range(180):
        old = [(rng.randint(1, 5), True) for _ in range(3)]
        width = sum(n for n, _ in old)
        ends = [b for _ in range(5) for b in [False] * rng.randrange(4) + [True]] + [False]
        cut = alpha.cut_spans([old], [list(range(width))], [list(range(width, width + len(ends)))], [ends], width, 5)
        scores = [rng.random() for _ in cut.length_rows[0]]
        budget = width + rng.randint(0, 4)
        diagnostics = []
        p3 = alpha.choose_spans(cut, scores, budget, sink_tokens=1, swap_policy="p3", diagnostics=diagnostics)
        result = alpha.choose_spans(cut, scores, budget, sink_tokens=1, swap_policy="p3_joint")
        changes += p3.positions != result.positions
        sizes = cut.length_rows[0].tolist()
        starts = list(itertools.accumulate([0] + sizes[:-1]))
        values = [s * n for s, n in zip(diagnostics[0]["densities"], sizes)]
        local = set()
        for i, attempt in diagnostics[0]["attempts"].items():
            if attempt["accepted"] and (attempt["victims"] or local):
                local.update([i, *attempt["victims"]])
        base, got = [{i for i, x in enumerate(starts) if x in a.positions[0]} for a in (p3, result)]
        locked = base - local
        assert got - local == locked and {0, len(sizes) - 1} <= locked
        assert sorted(result.keep[0] + result.archive[0]) == list(range(width + len(ends)))
        assert len(result.keep[0]) <= budget
        best = max(
            sum(values[i] for i in subset)
            for n in range(len(local) + 1)
            for subset in itertools.combinations(local, n)
            if sum(sizes[i] for i in locked | set(subset)) <= budget
        )
        assert sum(values[i] for i in got & local) == pytest.approx(best)
    assert changes > 0


def test_d19_p3_checkpoint_and_settings(tmp_path, monkeypatch):
    import eval as ev

    _, report = make_reports(tmp_path)
    _, (ckpt, settings, tok), hashes = d19.archive(report)
    assert len(hashes) == 200
    args = SimpleNamespace(
        config=CONFIG,
        d19_from=report,
        checkpoint=ckpt,
        d15_settings=settings,
        d15_tokenizer=tok,
        device="cpu",
        length=131072,
        hf_tokenizer=None,
    )

    class Capture:
        @functools.wraps(ev.LogKVLM.__init__)
        def __init__(self, path, **kwargs):
            self.path = path
            self.opts = kwargs

    monkeypatch.setattr(ev, "LogKVLM", Capture)
    monkeypatch.setattr(trace, "_probe_model_paths", lambda ev, cfg, ckpt: (ckpt, "saved"))
    _, lm = trace.build_lm(args)
    opts = lm.opts
    assert lm.path == ckpt and opts["log_kv_alpha_swap_policy"] == "p3"
    assert opts["log_kv_sink_tokens"] == 0
    assert opts["log_kv_B_prime"] == 356 and opts["eval_prefill_chunk"] == 32768
    assert opts["config_overrides"]["rope_adjustments"]["factor"] == 4
    assert opts["config_overrides"]["block_size"] == 132096
    args.d19_from = None
    assert trace.build_lm(args)[1].opts["log_kv_sink_tokens"] == 16
    args.d19_from = report
    args.config = F_CONFIG
    with pytest.raises(ValueError, match="swap_policy"):
        trace.build_lm(args)
    bad = json.loads(report.read_text())
    bad["results"]["samples"]["niah_multiquery"][0]["prompt_hash"] = "bad"
    report.write_text(json.dumps(bad, indent=2))
    with pytest.raises(ValueError, match="invalid or duplicate"):
        d19.archive(report)


def docs(spec, tokenizer):
    return [
        dict(
            input=f"{spec.seed} {i} 1111111 2222222 3333333 4444444",
            gen_prefix="Answers",
            outputs=["1111111", "2222222", "3333333", "4444444"],
        )
        for i in range(spec.samples)
    ]


def test_d19_four_value_and_four_query_generators(monkeypatch):
    def generate(haystack, *, random_seed, num_needle_v=1, num_needle_q=1, **options):
        assert haystack == "essay" and options["max_seq_length"] == 131072
        assert options["num_samples"] == 32 and options["type_needle_v"] == "numbers"
        return random_seed, num_needle_v, num_needle_q

    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ruler.niah_utils", SimpleNamespace(TEMPLATE="template"))
    monkeypatch.setitem(
        sys.modules,
        "lm_eval.tasks.ruler.prepare_niah",
        SimpleNamespace(generate_samples=generate, get_haystack=lambda type_haystack: type_haystack),
    )
    for task, expected in (("niah_multivalue", (1901, 4, 1)), ("niah_multiquery", (1902, 1, 4))):
        args = SimpleNamespace(seed=expected[0], task=task, length=131072, samples=32)
        assert trace.ruler_samples(args, None) == expected


def test_reject_old_and_repeated_prompts():
    args = SimpleNamespace(seed=1234, samples=2, length=131072)
    fresh = d19.fresh_samples(args, None, set(), docs, trace.render_prompt)
    assert len({r["prompt_hash"] for r in fresh}) == 4
    assert [r["seed"] for r in fresh] == [1234, 1234, 1235, 1235]
    with pytest.raises(ValueError, match="repeated"):
        d19.fresh_samples(args, None, {fresh[-1]["prompt_hash"]}, docs, trace.render_prompt)
    with pytest.raises(ValueError, match="repeated"):
        d19.fresh_samples(args, None, set(), lambda s, t: [docs(s, t)[0]] * 2, trace.render_prompt)


def test_real_chunked_generation_uses_live_policies(monkeypatch):
    import eval as ev

    lm = tiny_lm("p3")
    lm.tokenizer.encode = lambda prompt: torch.tensor(([1, 2, 0, 2] * 12))
    lm.tokenizer.eos_id = None
    lm.tokenizer.decode = lambda out: str(out.tolist())
    lm._prefill_chunk = lambda: 16
    lm._forward = lambda *a: ev.LogKVLM._forward_chunks(lm, *a)
    lm._generate_chunked = lambda *a, **kw: ev.LogKVLM._generate_chunked(lm, *a, **kw)
    calls = []
    original = alpha.choose_spans

    def spy(*args, **kwargs):
        calls.append(kwargs["swap_policy"])
        return original(*args, **kwargs)

    monkeypatch.setattr(alpha, "choose_spans", spy)
    sample = dict(prompt="fixture", prompt_hash="x", target=["123"], length=48)
    row = d19.paired(lm, sample, 5, 0, 0)
    assert row["order"] == ["P3", "D18"] and calls.count("p3_joint") > 2
    assert calls == sorted(calls)
    for arm in row["order"]:
        assert row[arm]["generated_tokens"] == 5
        assert 0 < row[arm]["prefill_time_s"] <= row[arm]["ttft_ms"] / 1000
    reverse = d19.paired(lm, sample, 5, 0, 1)
    assert reverse["order"] == ["D18", "P3"]
    assert all(row[a]["generated"] == reverse[a]["generated"] for a in row["order"])


def test_d19_cli_and_paired_summary(monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    _, report = make_reports(tmp_path)
    header = dict(benchmark="niah_multivalue,niah_multiquery", **json.loads(report.read_text()))
    (tmp_path / "eval_results_1.json").write_text(json.dumps(header, indent=2))
    out = tmp_path / "d19.jsonl"
    cache = SimpleNamespace()
    model = SimpleNamespace(
        max_seq_length=132096, transformer=SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(kv_cache=cache))])
    )

    def generate(ids, limit, **kw):
        assert kw["temperature"] == kw["top_p"] == 0 and limit == len(ids) + 128
        base = cache.alpha_swap_policy == "p3"
        kw["timing"].update(prefill_forward_s=2.0 if base else 2.5, prefill_time_s=3.0, generated_tokens=1)
        return torch.cat([ids, torch.tensor([int(base)])])

    lm = SimpleNamespace(
        _device="cpu",
        model=model,
        checkpoint_dir="original",
        tokenizer_dir="stored",
        tokenizer=SimpleNamespace(
            encode=lambda text: torch.zeros(130000, dtype=torch.long),
            decode=lambda y: "1111111 2222222" if y.item() else "2222222 3333333 4444444",
        ),
        _set_eval_cache=lambda: None,
        _reset_eval_cache=lambda: None,
        _prefill_chunk=lambda: 32768,
        _forward=lambda *a: None,
        _generate_chunked=generate,
        log_kv_alpha_score="novelty_tok",
        log_kv_cluster_k_max=24,
        log_kv_B_prime=356,
        log_kv_alpha_exact_tokens=2048,
        log_kv_alpha_span_max_tokens=32,
        log_kv_recent_size=2048,
        log_kv_semantic_flush_granularity=2048,
    )
    monkeypatch.setattr(trace, "build_lm", lambda args: (None, lm))
    monkeypatch.setattr(trace, "ruler_samples", docs)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a: None)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(
        sys, "argv", ["trace", "--d19-from", str(tmp_path), "--config", CONFIG, "--seed", "1901", "--out", str(out)]
    )
    trace.main()
    rows = trace.read_jsonl(out)
    assert len(rows) == 64 and len({r["prompt_hash"] for r in rows}) == 64
    assert all(d19.fingerprint(r["prompt"]) == r["prompt_hash"] for r in rows)
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["all"]["rescued"] == 128 and summary["all"]["regressed"] == 64
    assert summary["all"]["prefill_change"] == 0.25 and summary["all"]["net"] == 64
    for task in d19.TASKS:
        assert summary[task]["P3"]["recall"] == 0.5
        assert summary[task]["D18"]["hits_0_to_4"] == [0, 0, 0, 32, 0]

    # Equal counts can hide both a rescue and a regression on the same prompt.
    lm.tokenizer.decode = lambda y: "1111111 2222222" if y.item() else "2222222 3333333"
    pair = d19.paired(lm, rows[0], 128, 0, 1)
    assert pair["rescued"] == ["3333333"] and pair["regressed"] == ["1111111"]
    assert pair["net"] == 0 and d19.summarize([pair])["changed_at_tie"] == 1
