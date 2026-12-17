"""CPU regression coverage for prompt pairing and live Alpha F diagnostics."""
import functools
import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from unused import niah_needle_trace as trace


F_CONFIG = "exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml"


def source(i):
    text = "x" * i + "One of the special magic numbers for Alice is: 7."
    _, key, value, _, depth = trace.locate(text, [(j, j + 1) for j in range(len(text))])
    return dict(index=i, task="niah_single_2", length=131072, prompt=text, tokens=len(text),
                target=["7"], prompt_hash=sha256(text.encode()).hexdigest(), evidence_positions=key + value,
                answer_suffix_ids=[32, 55], answer_start=1, checkpoint="original", max_new=32,
                alpha_exact_tokens=1024, cluster_k_max=24, recent_size=2048, second_arm="novelty_tok",
                novelty_tok=dict(depth=round(depth, 4), correct=True))


def write_archive(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_d8_interleaves_verified_depth_strata(tmp_path):
    path = tmp_path / "D7.jsonl"
    rows = [source(i) for i in reversed(range(64))]
    write_archive(path, [dict(rows[0], length=65536), *rows])
    order = [s["index"] for s in trace.d8_prompts(path)]
    assert order[:8] == list(range(0, 64, 8))
    assert sorted(order) == list(range(64))
    for start in range(0, 64, 8):
        assert {i // 8 for i in order[start:start+8]} == set(range(8))
    for changed in (rows[:-1], rows[:-1] + [rows[0]], rows[:-1] + [dict(rows[-1], prompt="tampered")],
                    rows[:-1] + [dict(rows[-1], checkpoint="other")]):
        write_archive(path, changed)
        with pytest.raises(ValueError):
            trace.d8_prompts(path)


@pytest.mark.parametrize("archive", ["d8_from", "d9_from", "d11_from", "d12_from"])
def test_alpha_f_resolves_actual_width_and_yarn(monkeypatch, archive):
    import eval as ev

    @functools.wraps(ev.LogKVLM.__init__)
    def capture(self, checkpoint, **kw):
        assert checkpoint == "original"
        assert kw["log_kv_B_prime"] == 356 and kw["log_kv_alpha_score"] == "novelty_tok"
        assert kw["config_overrides"]["block_size"] == 132096
        assert kw["config_overrides"]["rope_adjustments"]["factor"] == 4

    monkeypatch.setattr(ev.LogKVLM, "__init__", capture)
    monkeypatch.setattr(trace, "_probe_model_paths", lambda *a: ("original", "tokenizer"))
    args = SimpleNamespace(config=F_CONFIG, length=131072, device="cpu", checkpoint="original", **{archive: "source"})
    trace.build_lm(args)
    args.config = F_CONFIG.replace("novelty_tok", "cache")
    with pytest.raises(ValueError, match="Alpha F"):
        trace.build_lm(args)


def test_d8_screen_and_oracle_preserve_native_scores(monkeypatch, tmp_path, capsys):
    # A tiny real novelty selector. Admit the evidence first, then evict it with
    # an outlier in the next flush. The answer is correct iff evidence survives.
    class Cache:
        alpha_exact_tokens = 16
        _recent_pos_host = [[]]
        recent_count = 0

        def reset(self):
            self._alpha_positions, self._alpha_spans = [[]], [[]]

        def _alpha_route_flush(self, k, v, positions, positions_host, ends, *, record):
            width = len(self._alpha_positions[0])
            picked = trace.al.select_spans(
                k, v, self._alpha_spans, self._alpha_positions, positions_host, ends, width, self.alpha_exact_tokens, 12,
                alpha_score="novelty_tok", beta_novelty=True, centroids=torch.ones(1, 1, 1, 1),
                centroid_valid=torch.ones(1, 1, 1, dtype=torch.bool))
            self._alpha_positions, self._alpha_spans = picked.positions, picked.spans

    cache = Cache()
    monkeypatch.setattr(trace, "LogStructuredKVCache", Cache)
    monkeypatch.setattr(trace.al, "select_spans", trace.al.select_spans)
    monkeypatch.setattr(trace, "_ACTIVE", [None])
    calls = []

    class Decoder(torch.nn.Module):
        max_seq_length = 132096

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.transformer = SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(kv_cache=cache))])

        def forward(self, x, *args, **kwargs):
            if x.size(1) > 1:
                calls.append((x.size(1), trace._ACTIVE[0].admission_score))
                start = x.size(1) - 12
                control = x.size(1) == len(source(16)["prompt"])
                for i in range(2):
                    # Four free slots let a weaker six-token span pay for two
                    # slots under P3. Only D11 and F keep the stronger incumbent.
                    length = 6 if i and control else 12
                    k = torch.full((1, 1, 12*i + length, 1), 2. if control else 1.)
                    if i and not control:
                        k[:, :, 12:] = -1.
                    positions = [list(range(start + 12*i, start + 12*i + length))]
                    cache._alpha_route_flush(k, k, None, positions, [[False] * (length - 1) + [True]], record=False)
            logits = torch.zeros(1, 1, 128)
            logits[0, 0, 55] = 10 if cache._alpha_positions[0][0] == calls[-1][0] - 12 else 0
            return logits

    def generate(model, ids, **kwargs):
        model(ids[None])
        logits = model(torch.tensor([[32]]))
        return torch.cat([ids, torch.tensor([32, 55 if logits.max() else 48])])

    def tokenizer(text, **kw):
        return dict(input_ids=list(text.encode()), offset_mapping=[(i, i + 1) for i in range(len(text))])

    def build(args):
        assert args.checkpoint == "original" and args.length == 131072
        tok = SimpleNamespace(vocab_size=128, alpha_span_boundary_ids=[], alpha_line_end_ids=[], eos_id=0,
                              encode=lambda s: torch.tensor(list(s.encode())), decode=lambda ids: bytes(ids.tolist()).decode())
        lm = SimpleNamespace(model=Decoder(), tokenizer=tok, tokenizer_dir="", config=SimpleNamespace(padded_vocab_size=128),
                             _set_eval_cache=cache.reset, _reset_eval_cache=cache.reset, log_kv_alpha_exact_tokens=2048,
                             log_kv_cluster_k_max=24, log_kv_recent_size=2048, log_kv_alpha_span_max_tokens=32,
                             log_kv_B_prime=356, checkpoint_dir=args.checkpoint)
        return SimpleNamespace(litgpt_generate=generate, _broadcast_obj=lambda x: x), lm

    archive, out = tmp_path / "D7.jsonl", tmp_path / "D8.jsonl"
    write_archive(archive, [source(i) for i in range(64)])
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(trace, "build_lm", build)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=lambda _: tokenizer)))
    monkeypatch.setattr(sys, "argv", ["trace", "--config", F_CONFIG, "--device", "cpu", "--d8-from", str(archive),
                                      "--samples", "2", "--out", str(out)])
    trace.main()
    rows = trace.read_jsonl(out)
    assert [r["index"] for r in rows] == [0, 8]
    assert len(calls) == 6  # two screens, two F gold passes, two Oracle generations
    assert len(trace.read_jsonl(out.with_suffix(".screen.jsonl"))) == 2
    for row in rows:
        assert not row["novelty_tok"]["correct"] and row["oracle"]["correct"]
        assert row["oracle"]["evidence_per_layer"][0]["full"] and row["answer_nll_delta"] < 0
        assert [f["targets"][0]["reason"] for f in row["layers"][0]["flushes"]] == ["kept", "later_eviction"]
    report = capsys.readouterr().out
    assert "rescued=2/2" in report and "later evicted=2/2" in report

    # Reuse D8 negatives without running the baseline or Oracle again. Only
    # one real F success exists, even though every D7 record claims success.
    d9 = tmp_path / "D9.jsonl"
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["trace", "--config", F_CONFIG, "--device", "cpu",
                                      "--d9-from", str(out), "--d7-prompts", str(archive),
                                      "--samples", "2", "--out", str(d9)])
    trace.main()
    pairs = trace.read_jsonl(d9)
    assert [r["index"] for r in pairs] == [0, 8, 16]
    assert [r["answer_change"] for r in pairs] == ["unchanged", "unchanged", "regressed"]
    assert len(calls) == 62 + 3 and not any(arm == "oracle" for _, arm in calls)
    assert [arm for _, arm in calls[-3:]] == ["p3"] * 3
    for i in (0, 1):
        assert pairs[i]["novelty_tok"]["answer_nll"] == rows[i]["novelty_tok"]["answer_nll"]
        assert pairs[i]["novelty_tok"]["layers"] == rows[i]["layers"]
    last = pairs[-1]
    assert last["answer_nll_delta"] > 0
    assert last["novelty_tok"]["admission"]["later_eviction_rate"] == 0
    assert last["p3"]["admission"]["first_admission_rate"] == last["p3"]["admission"]["later_eviction_rate"] == 1
    victim = last["p3"]["layers"][0]["flushes"][1]["targets"][0]["p3"]["evicted_by"]
    assert victim["score_margin"] < 0 < victim["effective_margin"]
    report = capsys.readouterr().out
    assert "rescued=0/2" in report and "regressed=1/1" in report and "net=-1" in report
    assert "[F wrong] n=2" in report and "[F correct] n=1" in report

    write_archive(out, [rows[0], dict(rows[1], B_prime=350)])
    with pytest.raises(ValueError, match="matched Alpha F"):
        trace.main()

    d11 = tmp_path / "D11.jsonl"
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["trace", "--config", F_CONFIG, "--device", "cpu",
                                      "--d11-from", str(d9), "--samples", "3", "--out", str(d11)])
    trace.main()
    guarded = trace.read_jsonl(d11)
    assert [arm for _, arm in calls] == ["p3_guard"] * 3
    assert not d11.with_suffix(".screen.jsonl").exists()
    for original, row in zip(pairs, guarded, strict=True):
        for field in ("index", "prompt_hash", "novelty_tok", "p3"):
            assert row[field] == original[field]
        assert row["second_arm"] == "p3_guard" and row["answer_change"] == "unchanged"
        assert row["answer_nll_delta"] == 0
    assert guarded[-1]["p3_guard"]["correct"]
    assert guarded[-1]["p3_guard"]["admission"]["later_evicted"] == 0
    report = capsys.readouterr().out
    assert "p3 -> p3_guard: rescued=1/3" in report and "novelty_tok -> p3_guard: rescued=0/2" in report
    assert "Answer NLL (p3_guard - p3)" in report
    for changed in (dict(last, prompt="tampered"), dict(last, checkpoint="other"), dict(last, span_max_tokens=64),
                    dict(last, p3=dict(last["p3"], answer_nll=float("nan"))), pairs[0]):
        write_archive(d9, [*pairs[:2], changed])
        with pytest.raises(ValueError):
            trace.main()

    # Reuse the actual three-arm records, in a different order. No generation,
    # teacher forcing or evidence-only filtering is allowed in D12.
    d12 = tmp_path / "D12.jsonl"
    write_archive(d11, guarded[::-1])
    calls.clear()
    monkeypatch.setattr(trace, "answer_nll", lambda *a: pytest.fail("D12 ran NLL"))
    monkeypatch.setattr(sys, "argv", ["trace", "--config", F_CONFIG, "--device", "cpu",
                                      "--d12-from", str(d11), "--samples", "2", "--out", str(d12)])
    trace.main()
    reports = trace.read_jsonl(d12)
    assert [row["index"] for row in reports] == [0, 16]
    assert calls == [(r["tokens"], arm) for r in reports for arm in ("novelty_tok", "p3", "p3_guard")]
    for row in reports:
        for arm in ("novelty_tok", "p3", "p3_guard"):
            assert len(row[arm]["layers"][0]["flushes"]) == 2
            assert ("same_state" in row[arm]["summary"]) == (arm == "novelty_tok")
    assert reports[1]["p3"]["summary"]["first_kept"] == 0
    assert reports[1]["p3_guard"]["summary"]["first_kept"] == 12
    assert reports[1]["novelty_tok"]["summary"]["same_state"]["p3"]["negative"] == 1
    assert "F state, p3_guard - F" in capsys.readouterr().out
    write_archive(d11, [*guarded[:2], dict(guarded[2], prompt="changed")])
    with pytest.raises(ValueError, match="prompt_hash"):
        trace.main()
    guarded[0]["p3_guard"]["value_exact_per_layer"][0] += 1
    write_archive(d11, guarded)
    with pytest.raises(RuntimeError, match="does not reproduce D11"):
        trace.main()


@pytest.mark.parametrize("study,arm,budget,key,kept", [
    ("D9", "p3", 12, 3., True),
    ("D11", "p3_guard", 12, 3., True),
    ("D11", "p3_guard", 16, 2., False),
])
def test_p3_same_swap_with_or_without_evidence_logging(study, arm, budget, key, kept):
    tracer = trace.Tracer("none", admission_ab=True)
    tracer.f_study, tracer.admission_score = study, arm
    tracer.current = object()
    tracer.layer_of = {id(tracer.current): 0}
    tracer.answer_positions = tracer.evidence_positions = {12}
    k = torch.tensor([2.] * 12 + [key] * 6).view(1, 1, 18, 1)
    args = (k, k, [[(12, True)]], [list(range(12))], [list(range(12, 18))], [[False]*5 + [True]], 12, budget, 12)
    kw = dict(centroids=torch.ones(1, 1, 1, 1), centroid_valid=torch.ones(1, 1, 1, dtype=torch.bool),
              beta_novelty=True)
    assert trace.al.select_spans(*args, alpha_score="novelty_tok", **kw).positions == [list(range(12))]
    tracer.d4 = [[]]
    active = tracer.select(*args, **kw)
    production = trace.al.select_spans(*args, alpha_score="novelty_tok", swap_policy=arm, **kw)
    assert production.positions == active.positions and production.archive == active.archive
    assert active.positions == [list(range(12, 18) if kept else range(12))]
    assert sorted(active.keep[0] + active.archive[0]) == list(range(18))
    target = tracer.d4[0][0]["targets"][0]
    assert target["reason"] == ("kept" if kept else "density_guard")
    decision = target[arm]
    assert decision["score_margin"] < 0 < decision["consumed_margin"]
    assert decision["accepted"] == (decision["effective_margin"] > 0) == kept
    tracer.d4 = None
    assert tracer.select(*args, observe=False, **kw).positions == active.positions


@pytest.mark.parametrize("length,density,accepted", [(7, .8, False), (7, 1.1, False), (7, 1.2, True), (10, 1., True)])
def test_d11_discount_requires_strictly_beating_strongest_victim(length, density, accepted):
    # P14 with 2 free slots. Both victims are needed, with effective densities .11 and 1.1.
    # At length 10, density 1.0 already covers the full 9.24 and must still win.
    new = list(range(12, 12 + length))
    cut = trace.al.cut_spans([[(4, True), (8, True)]], [list(range(12))], [new],
                             [[False] * (length - 1) + [True]], 12, 32)
    scores = [.1, 1., density]
    assert trace.al.choose_spans(cut, scores, 14, swap_policy="p3").positions == [new]
    guarded = trace.al.choose_spans(cut, scores, 14, swap_policy="p3_guard")
    assert guarded.positions == [new if accepted else list(range(12))]


def test_d11_stops_a_discounted_same_flush_eviction():
    # The first eight tokens fit. With two free slots P3 would let a weaker
    # four-token candidate replace them by paying for just two tokens.
    ends = [[False] * 7 + [True] + [False] * 3 + [True]]
    cut = trace.al.cut_spans([[]], [[]], [list(range(12))], ends, 0, 32)
    for policy, expected in (("p3", range(8, 12)), ("p3_guard", range(8))):
        selected = trace.al.choose_spans(cut, [1., .9], 10, swap_policy=policy)
        assert selected.positions == [list(expected)]
