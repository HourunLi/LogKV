"""CPU checks for the paired Oracle Admission and Answer NLL diagnostic."""
import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from unused import niah_needle_trace as trace


def test_admission_only_waits_for_closure_then_allows_native_eviction(monkeypatch):
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.admission_score = "admission_only"
    tracer.evidence_positions = {1, 2}
    scores = iter([[.5], [.5, .9], [.5, .53], [.5, .7]])
    monkeypatch.setattr(trace.al, "score_spans", lambda *a, **kw: torch.tensor(next(scores)))

    def update(pool, positions, ends):
        old = pool.positions if pool else [[]]
        width = len(old[0])
        k = torch.ones(1, 1, width + len(positions), 2)
        return tracer.select(k, k, pool.spans if pool else [[]], old, [positions], [ends], width, 2, 2)

    pending = update(None, [1], [False])
    assert pending.spans == [[(1, False)]] and tracer.first_admissions == 0
    first = update(pending, [2, 3, 4], [True, False, True])
    assert first.positions == [[1, 2]] and tracer.first_admissions == 1
    kept = update(first, [5, 6], [False, True])
    assert kept.positions == [[1, 2]]  # native 1.1 incumbent bonus
    evicted = update(kept, [7, 8], [False, True])
    assert evicted.positions == [[7, 8]] and evicted.archive_positions[0].tolist() == [1, 2]
    assert tracer.first_admissions == 1


def test_d3_selects_cache_errors_even_when_persistent_oracle_failed(capsys):
    def arm(correct, nll):
        return dict(correct=correct, answer_nll=nll, value_full_layers=[], value_exact_per_layer=[0],
                    evidence_per_layer=[dict(full=False, pool_tokens=0, extra_tokens=0)])

    def row(i, correct):
        text = str(i)
        return dict(index=i, prompt=text, prompt_hash=sha256(text.encode()).hexdigest(), target=["42"],
                    second_arm="oracle", oracle_scope="key_value_spans", cache=arm(correct, 2), oracle=arm(False, 1))

    rows = [row(9, True), row(4, False)]
    sample, = trace.oracle_misses(rows, 1)
    assert sample["index"] == 4
    with pytest.raises(ValueError, match="cache mistakes"):
        trace.oracle_misses(rows, 2)
    with pytest.raises(ValueError, match="prompt_hash"):
        trace.oracle_misses([dict(rows[0], prompt="changed"), rows[1]], 1)
    trace.summarize_admission_ab([dict(rows[1], second_arm="admission_only", admission_only=arm(True, .5),
                                       answer_nll_delta=-1.5)])
    output = capsys.readouterr().out
    assert "cache -> admission_only\nanswers rescued=1 [4]" in output
    assert "Answer NLL (admission_only - cache) mean=-1.500000" in output
    assert "admission_only -> oracle\nanswers rescued=0 [] regressed=1 [4]" in output


def test_oracle_keeps_only_key_and_answer_spans_across_flushes():
    prompt = "One of the special magic numbers for Alice is: 73. Query Alice"
    offsets = [(i, i + 1) for i in range(len(prompt))]
    _, key, value, _, _ = trace.locate(prompt, offsets)
    assert "".join(prompt[i] for i in key) == "Alice"
    assert "".join(prompt[i] for i in value) == "73"
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.admission_score = "oracle"
    tracer.evidence_positions = set(key + value)
    # Sink, key with one neighbor, unrelated filler, and answer.
    positions = [0, key[0] - 1, *key, key[-1] + 1, key[-1] + 2, *value]
    ends = [[True] + [False] * 5 + [True, False, True, False, True]]
    k = torch.ones(1, 1, len(positions), 2)
    args = (k, k, [[]], [[]], [positions], ends, 0)
    assert trace.al.select_spans(*args, 9, 6, sink_tokens=1).positions == [positions[:9]]
    first = tracer.select(*args, 9, 6, sink_tokens=1)
    assert first.positions == [[0, key[0] - 1, *key, *value]]
    assert first.archive == [[7, 8]]
    with pytest.raises(RuntimeError, match="P8"):
        tracer.select(*args, 8, 6, sink_tokens=1)

    # New high-variance span cannot displace the old protected spans.
    k = torch.ones(1, 1, 12, 2)
    k[:, :, -1] *= -1
    second = tracer.select(k, k, first.spans, first.positions, [[60, 61]], [[False, True]], 10, 9, 6, sink_tokens=1)
    assert second.positions == first.positions
    assert second.archive == [[10, 11]]
    cache = SimpleNamespace(_alpha_positions=second.positions, _alpha_spans=second.spans,
                            _recent_pos_host=[[]], recent_count=0)
    assert trace.evidence_stats(cache, tracer.evidence_positions) == dict(full=True, pool_tokens=8, extra_tokens=1)


def test_answer_nll_replays_gold_prefix_only_when_needed():
    def tokenizer(text, **kwargs):
        return dict(input_ids=list(map(int, text.replace(" ", "0"))),
                    offset_mapping=[(i, i + 1) for i in range(len(text))])

    suffix = trace.answer_suffix(tokenizer, "Answer:", "12")
    assert suffix == ([0, 1, 2], 1)
    assert trace.answer_suffix(tokenizer, "Answer: ", "12") == ([1, 2], 0)
    prompt = torch.tensor([4, 5])
    logits = torch.tensor([[0., 1., 2.], [1., 3., 0.], [2., 1., 0.]], dtype=torch.bfloat16)
    expected = -logits.float().log_softmax(-1).diagonal()[1:]
    calls = []

    def model(x, pos, *, input_pos_maxp1, lm_head_start):
        calls.append((x.tolist(), pos.tolist(), input_pos_maxp1, lm_head_start))
        return logits[len(calls) - 1].view(1, 1, -1)

    def reset():
        calls.append("reset")

    match = trace.answer_nll(model, prompt, suffix, torch.tensor([0, 1, 0]), list(logits), reset)
    assert not calls
    assert match["answer_token_nll"] == pytest.approx(expected.tolist())
    assert match["answer_nll"] == pytest.approx(expected.mean().item())
    wrong = trace.answer_nll(model, prompt, suffix, torch.tensor([0, 2, 1]), list(logits * 0), reset)
    assert wrong == match
    assert calls == [([[4, 5]], [0, 1], 2, 1), ([[0]], [2], 3, 0), ([[1]], [3], 4, 0), "reset"]


def test_oracle_summary_separates_generation_and_nll(capsys):
    def arm(correct, nll):
        return dict(correct=correct, answer_nll=nll, value_full_layers=[0], value_exact_per_layer=[2],
                    evidence_per_layer=[dict(full=True, pool_tokens=5, extra_tokens=1)])

    trace.summarize_admission_ab([
        dict(index=4, second_arm="oracle", cache=arm(False, 2), oracle=arm(True, 1), answer_nll_delta=-1),
        dict(index=9, second_arm="oracle", cache=arm(True, 1), oracle=arm(False, 1.5), answer_nll_delta=.5),
        dict(index=3, second_arm="oracle", cache=arm(False, 3), oracle=arm(False, 2), answer_nll_delta=-1),
    ])
    output = capsys.readouterr().out
    assert "answers rescued=1 [4] regressed=1 [9] net=+0" in output
    assert "oracle: mean_answer_nll=1.500000" in output
    assert "mean=-0.500000 median=-1.000000 improved=2 tied=0 worse=1" in output


def test_d4_keeps_native_selection_and_prices_only_consumed_slots():
    # A(32, .55) and B(16, .66) fill P48. C(16, .9) fails the full price
    # of A but passes P3. Neither replay can change the returned live pool.
    old = list(range(48))
    cut = trace.al.cut_spans([[(32, True), (16, True)]], [old], [list(range(48, 64))],
                             [[False] * 15 + [True]], 48, 32)
    cache = object()
    tracer = SimpleNamespace(current=cache, layer_of={id(cache): 0}, d4=[[]],
                             evidence_positions={48, 49}, answer_positions={49})
    k = torch.ones(1, 2, 64, 4)
    c = torch.zeros(1, 2, 2, 4)
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    native = trace.d4_flush(tracer, cut, k, k, [.5, .6, .9], 48, 0, c, valid, 63, old)
    assert native.positions == [old]
    event, = tracer.d4[0]
    target, = event["targets"]
    assert target["reason"] == "whole_span_threshold"
    assert target["cache"]["score_margin"] == pytest.approx(-3.2)
    assert target["cache"]["consumed_margin"] == pytest.approx(5.6)
    assert target["p3"]["effective_threshold"] == pytest.approx(8.8)
    assert target["p3"]["kept"] and not target["cache"]["kept"]
    assert event["effects"]["p3"]["displaced_old_positions"] == list(range(32))
    assert target["key_positions"] == [48] and target["answer_positions"] == [49]
    assert target["beta_novelty"] == pytest.approx(.5)
    assert "predict_key" in target and "novelty_tok" in target
    assert trace.al.consumed_swap_cost(8., 7, 5, [0, 1], [1., 2.]) == 4.
    with pytest.raises(ValueError, match="swap discounts"):
        trace.al.choose_spans(cut, [.5, .6, .9], 48, swap_policy="p3", swap_cost_factors=[1., 1., .9])


def test_d4_separates_weak_scores_capacity_and_eviction_timing():
    assert trace.d4_reason(dict(kept=False, accepted=False, capacity_ok=True,
                                consumed_margin=0.), False) == "score_insufficient"
    assert trace.d4_reason(dict(kept=False, accepted=False, capacity_ok=False), False) == "capacity"
    assert trace.d4_reason(dict(kept=False, accepted=True), False) == "same_flush_eviction"
    assert trace.d4_reason(dict(kept=False), True) == "later_eviction"
    assert trace.d4_reason(dict(kept=True), False) == "kept"


def test_d4_novelty_skips_cold_start_and_ignores_empty_groups():
    keys = torch.ones(2, 2, 4)
    centers = torch.zeros(1, 2, 1, 4)
    valid = torch.zeros(1, 2, 1, dtype=torch.bool)
    assert trace._novelty_tok_scores(keys, [2], centers, valid) is None
    valid[0, 1, 0] = True
    assert trace._novelty_tok_scores(keys, [2], centers, valid).tolist() == [1.]


def test_d5_uses_pure_novelty_for_new_and_old_spans(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("D5 must not use native or predictive scoring")

    monkeypatch.setattr(trace.al, "score_spans", unexpected)
    monkeypatch.setattr(trace, "_predict_key_span_scores", unexpected)
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.admission_score = "novelty_tok"
    tracer.evidence_positions = {0}
    k = torch.tensor([1., 1., -1., 1.]).view(1, 1, 4, 1)
    centers = torch.ones(1, 1, 1, 1)
    valid = torch.zeros(1, 1, 1, dtype=torch.bool)
    args = (k, k, [[]], [[]], [[0, 1, 2, 3]], [[False, True, False, True]], 0, 2, 2)
    cold = tracer.select(*args, centroids=centers, centroid_valid=valid)
    assert cold.positions == [[0, 1]] and tracer.cold_flushes == 1
    valid.fill_(True)
    first = tracer.select(*args, centroids=centers, centroid_valid=valid)
    assert first.positions == [[2, 3]]  # the outlier wins as a whole span, despite the gold label
    next_k = torch.tensor([-1., 1., -1., -1.]).view(1, 1, 4, 1)
    second = tracer.select(next_k, next_k, first.spans, first.positions, [[4, 5]], [[False, True]],
                           2, 2, 2, centroids=centers, centroid_valid=valid)
    assert second.positions == [[2, 3]]  # same novelty, native incumbent bonus
    assert tracer.cold_flushes == 1


def test_d5_reuses_both_archived_arms_and_splits_by_cache_correctness(capsys):
    def arm(correct, nll):
        return dict(correct=correct, answer_nll=nll, value_full_layers=[], value_exact_per_layer=[0],
                    evidence_per_layer=[dict(full=False, pool_tokens=0, extra_tokens=0)])

    rows = [dict(index=i, prompt=str(i), prompt_hash=sha256(str(i).encode()).hexdigest(), target=["7"],
                 second_arm="oracle", oracle_scope="key_value_spans", cache=arm(i == 6, 2),
                 oracle=arm(True, 0)) for i in (6, 3, 1)]
    samples = trace.oracle_archive_samples(rows)
    assert [s["index"] for s in samples] == [6, 3, 1]
    trace.summarize_admission_ab([
        dict(r, second_arm="novelty_tok", novelty_tok=arm(r["index"] == 3, 3 if r["cache"]["correct"] else 1))
        for r in rows
    ])
    out = capsys.readouterr().out
    assert "answers rescued=1 [3] regressed=1 [6] net=+0" in out
    assert "cache wrong: rescued=1/2 (50.00%) [3]" in out
    assert "cache correct: regressed=1/1 (100.00%) [6]" in out
    assert "Oracle NLL gain recovered=50.00%" in out
    assert "Answer NLL (novelty_tok - cache) mean=+1.000000" in out


def test_d6_rejects_repeated_prompts_and_indices():
    sample = dict(index=0, input="text", gen_prefix="Q")
    digest = sha256(b"text Q").hexdigest()
    assert trace.fresh_prompt_pairs([sample], set()) == {(0, digest)}
    with pytest.raises(ValueError, match="overlaps"):
        trace.fresh_prompt_pairs([sample], {digest})
    for other in (dict(sample, index=1), dict(sample, input="other")):
        with pytest.raises(ValueError, match="distinct"):
            trace.fresh_prompt_pairs([sample, other], set())


def test_d7_locates_the_queried_binding_not_the_first_key():
    prompt = ("One of the special magic numbers for first is: 1234567. "
              "One of the special magic numbers for quiet-contact lens is: 7654321. "
              "What is the special magic number for quiet-contact lens?")
    offsets = [(i, i + 1) for i in range(len(prompt))]
    _, key, value, answer, depth = trace.locate(prompt, offsets, ["7654321"])
    assert "".join(prompt[i] for i in key) == "quiet-contact lens"
    assert "".join(prompt[i] for i in value) == answer == "7654321"
    assert depth == prompt.index("One of", 1) / len(prompt)
    with pytest.raises(RuntimeError, match="found 2"):
        trace.locate(prompt.replace("1234567", "7654321"), offsets, ["7654321"])


@pytest.mark.parametrize("d7", [False, True], ids=["D6", "D7"])
def test_fresh_novelty_runs_both_arms_without_oracle(monkeypatch, tmp_path, capsys, d7):
    archive = tmp_path / "previous.jsonl"
    output = tmp_path / "fresh.jsonl"
    archive.write_text(json.dumps(dict(
        index=0, prompt="old", prompt_hash=sha256(b"old").hexdigest(), target=["1"],
        task="niah_single_2", length=32768, checkpoint="original", alpha_exact_tokens=1024,
        cluster_k_max=24, recent_size=2048, second_arm="novelty_tok", cache={}, novelty_tok={},
        **({} if d7 else {"oracle": {}}),
    )))
    monkeypatch.setenv("WORLD_SIZE", "1")
    flags = ["--d7-from"] if d7 else ["--admission-ab", "--admission-score", "novelty_tok", "--held-out-from"]
    monkeypatch.setattr(sys, "argv", ["trace", "--config", "test", "--device", "cpu", "--seed", "123",
                        "--samples", "2", *flags, str(archive), "--out", str(output)])

    loads = []
    resizes = []

    def resize(lm, length):
        resizes.append(length)
        lm.model.max_seq_length = length + 1024

    def build(args):
        assert args.checkpoint == "original"
        loads.append(args.length)
        tok = SimpleNamespace(vocab_size=128, alpha_span_boundary_ids=[], alpha_line_end_ids=[],
                              encode=lambda text: torch.tensor(list(text.encode())), decode=None)
        return None, SimpleNamespace(model=SimpleNamespace(max_seq_length=args.length + 1024),
                                     tokenizer=tok, tokenizer_dir="", _reset_eval_cache=None,
                                     config=SimpleNamespace(padded_vocab_size=128), checkpoint_dir=args.checkpoint,
                                     log_kv_alpha_exact_tokens=1024, log_kv_cluster_k_max=24, log_kv_recent_size=2048,
                                     log_kv_dense_mode=False, log_kv_group_budgets_path=None,
                                     log_kv_gamma_query_pool_tokens=0, log_kv_gamma_surprisal=False)

    def tokenizer(text, **kwargs):
        return dict(input_ids=list(text.encode()), offset_mapping=[(i, i + 1) for i in range(len(text))])

    draws = []

    def draw(haystack, *, num_samples, random_seed=42, **kwargs):
        assert (random_seed, num_samples) == (123, 2)
        draws.append((kwargs["max_seq_length"], kwargs["type_needle_v"], kwargs.get("num_needle_k", 1)))
        return [dict(index=i, prompt=f"group{len(draws)} new{i}", outputs=["7"]) for i in range(num_samples)]

    calls = []

    def run(model, tracer, ids, offsets, prompt, *args, gold_suffix):
        assert gold_suffix == ([32, 55], 1)
        calls.append((prompt, tracer.admission_score))
        correct = prompt.endswith("new0") == (tracer.admission_score == "novelty_tok")
        return dict(correct=correct, answer_nll=0.5 if correct else 2, value_full_layers=[], value_exact_per_layer=[0],
                    evidence_per_layer=[dict(full=False, pool_tokens=0, extra_tokens=0)])

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda _: tokenizer)))
    monkeypatch.setattr(trace, "build_lm", build)
    monkeypatch.setattr(trace, "resize_d7_window", resize)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ruler.niah_utils", SimpleNamespace(TEMPLATE="test"))
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ruler.prepare_niah",
                        SimpleNamespace(generate_samples=draw, get_haystack=lambda **kw: "essay"))
    monkeypatch.setattr(trace, "trace_sample", run)
    trace.main()
    assert loads == [32768]
    assert resizes == ([65536, 131072] if d7 else [])
    assert draws == ([(32768, "uuids", 1), (32768, "numbers", 4), (65536, "numbers", 1),
                      (131072, "numbers", 1)] if d7 else [(32768, "numbers", 1)])
    assert calls == [(f"group{i + 1} new{j}", arm) for i in range(len(draws)) for j in range(2)
                     for arm in ("cache", "novelty_tok")]
    rows = trace.read_jsonl(output)
    assert [r["answer_nll_delta"] for r in rows] == [-1.5, 1.5] * len(draws)
    assert all(r["seed"] == 123 and "oracle" not in r and "oracle_scope" not in r for r in rows)
    report = capsys.readouterr().out
    assert report.count("answers rescued=1 [0] regressed=1 [1] net=+0") == len(draws)
    if d7:
        assert [(r["task"], r["length"]) for r in rows] == [g for g in trace.D7_GROUPS for _ in range(2)]
        assert [r["max_new"] for r in rows] == [64, 64] + [32] * 6
        assert "niah_single_2 128K" in report
    assert "cache wrong: rescued=1/1" in report and "cache correct: regressed=1/1" in report
    assert "improved=1 tied=0 worse=1" in report and "Oracle" not in report
    if not d7:
        return

    # Simulate the old run failing while loading the second group.
    complete = output.read_bytes()
    first = b"".join(complete.splitlines(keepends=True)[:2])
    output.write_bytes(first)
    sys.argv.append("--resume-d7")
    del draws[1:]
    loads.clear()
    resizes.clear()
    calls.clear()
    trace.main()
    assert loads == [32768] and resizes == [65536, 131072]
    assert len(calls) == 12 and all("group1" not in p for p, _ in calls)
    assert output.read_bytes() == complete
    loads.clear()
    trace.main()
    assert not loads and output.read_bytes() == complete

    for bad in (first.splitlines(keepends=True)[0], first.replace(b"group1", b"broken"),
                first.replace(b'"seed": 123', b'"seed": 999')):
        output.write_bytes(bad)
        with pytest.raises(ValueError):
            trace.main()
        assert not loads and output.read_bytes() == bad


def test_d7_resize_preserves_weights_and_matches_fresh_yarn():
    from litgpt.config import Config
    from litgpt.model import GPT

    def tiny(length):
        return GPT(Config(n_layer=1, n_embd=32, n_head=4, vocab_size=128, rotary_percentage=1.0,
                          **trace.overrides_for(length, length / 32768, {}))).bfloat16()

    model = tiny(32768)
    weight = next(model.parameters())
    lm = SimpleNamespace(model=model, cache_budget={"old": 1}, _eval_cache_ready=True)
    for length in (65536, 131072):
        model.transformer.h[0].attn.kv_cache = torch.nn.Identity()
        trace.resize_d7_window(lm, length)
        fresh = tiny(length)
        assert model.max_seq_length == length + 1024
        assert model.config.rope_adjustments == fresh.config.rope_adjustments
        assert model.cos.dtype == model.sin.dtype == weight.dtype
        assert torch.equal(model.cos, fresh.cos) and torch.equal(model.sin, fresh.sin)
        assert next(model.parameters()) is weight
        assert model.transformer.h[0].attn.kv_cache is None
        assert not lm._eval_cache_ready and not lm.cache_budget
