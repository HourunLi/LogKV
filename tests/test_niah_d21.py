"""Run D21 against a real CPU LogKV model and independent fresh-cache teacher forcing."""

import functools
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers

from test_niah_d15 import tiny_lm
from unused import niah_d21 as d21
from unused import niah_needle_trace as trace

CONFIG = "exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32_p3.yaml"


def tiny():
    import eval as ev

    lm = tiny_lm("p3")
    words = ["?", "One", ".", "for", "is", ",", " "] + [v for i in "1234" for v in [i, i * 3]]
    tok = Tokenizer(models.WordLevel({v: i for i, v in enumerate(words)}, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Split(Regex(r"\d{3}"), behavior="isolated")]
    )
    lm.tokenizer.processor = tok
    lm.tokenizer.encode = lambda s: torch.tensor(tok.encode(s).ids)
    lm.tokenizer.eos_id = None
    lm.tokenizer.decode = lambda ids: str(ids.tolist())
    lm._prefill_chunk = lambda: 32768
    lm._forward = lambda *a: ev.LogKVLM._forward_chunks(lm, *a)
    return lm


def row(task, index, before, after):
    refs = ["4444444", "2222222", "1111111", "3333333"]
    prompt = (
        f"{task} {index} "
        + " ".join(f"One of the special magic numbers for key is: {v}." for v in sorted(refs))
        + " Answers"
    )
    r = dict(
        d21.SETTINGS,
        task=task,
        index=index,
        prompt=prompt,
        target=refs,
        prompt_hash=d21.fingerprint(prompt),
        checkpoint="original",
        tokens=0,
    )
    for (arm, policy), n in zip(d21.POLICIES.items(), (before, after)):
        r[arm] = dict(hits=refs[:n], generated=", ".join(refs[:n]), generated_tokens=2, swap_policy=policy)
    return r


def archive(lm):
    counts = [(4, 3)] * 6 + [(0, 1)] * 6 + [(3, 1)] * 9 + [(3, 3)] * 11 + [(2, 1)] * 32
    rows = []
    for i, (a, b) in enumerate(counts):
        r = row(d21.TASKS[i % 2], i // 2, a, b)
        r["tokens"] = len(lm.tokenizer.encode(r["prompt"]))
        rows.append(r)
    return rows


def test_d21_selection_and_guardrails(tmp_path):
    path = tmp_path / "d19.jsonl"
    rows = archive(tiny())

    def load(records):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return d21.select_prompts(path)

    chosen = load(rows)
    assert Counter(r["cohort"] for r in chosen) == {"full_loss": 6, "zero_gain": 6, "three_loss": 9}
    for bad in (
        rows[:-1],
        rows + [rows[0]],
        [dict(rows[0], prompt_hash="wrong")] + rows[1:],
        [dict(rows[0], checkpoint="other")] + rows[1:],
        [dict(rows[0], B_prime=350)] + rows[1:],
        [dict(rows[0], P3=rows[1]["D18"])] + rows[1:],
    ):
        with pytest.raises(ValueError):
            load(bad)


def test_d21_build_reuses_p3_yaml_and_step(tmp_path, monkeypatch):
    import eval as ev

    args = SimpleNamespace(
        config=CONFIG,
        checkpoint="original",
        length=131072,
        device="cpu",
        d21_from=tmp_path / "d19.jsonl",
        hf_tokenizer=None,
    )

    @functools.wraps(ev.LogKVLM.__init__)
    def capture(self, path, **kwargs):
        assert path == "original"
        assert kwargs["eval_prefill_chunk"] == 32768
        assert kwargs["log_kv_alpha_swap_policy"] == "p3"
        assert kwargs["log_kv_sink_tokens"] == 0
        assert kwargs["log_kv_B_prime"] == 356
        assert kwargs["config_overrides"]["rope_adjustments"]["factor"] == 4

    monkeypatch.setattr(ev.LogKVLM, "__init__", capture)
    monkeypatch.setattr(trace, "_probe_model_paths", lambda *a: ("original", "base"))
    trace.build_lm(args)
    custom = tmp_path / "custom.yaml"
    custom.write_text(f"config: {Path(CONFIG).resolve()}\nlog_kv_sink_tokens: 16\n")
    args.config = custom
    with pytest.raises(ValueError, match="log_kv_sink_tokens=0"):
        trace.build_lm(args)
    args.config = CONFIG
    monkeypatch.setattr(trace, "_probe_model_paths", lambda *a: ("other", "base"))
    with pytest.raises(ValueError, match="another step"):
        trace.build_lm(args)


@torch.inference_mode()
def reference(lm, source, arm, prefix, trial):
    """Independent prefill followed by direct teacher forcing on a single candidate."""
    d21.select_arm(lm, arm)
    ids = lm.tokenizer.encode(source["prompt"])
    scores = lm._forward(ids, 0, len(ids) - 1)[0, -1]
    losses = []
    for j, token in enumerate(prefix + trial):
        if j >= len(prefix):
            losses.append(-scores.float().log_softmax(-1)[token].item())
        if j + 1 < len(prefix) + len(trial):
            scores = lm._forward(torch.tensor([token]), len(ids) + j, 0)[0, -1]
    return losses


@pytest.mark.parametrize("force_flush", [False, True])
def test_d21_native_reads_and_independent_nll(force_flush):
    lm = tiny()
    source = row("niah_multiquery", 7, 4, 2)
    source["cohort"] = "full_loss"
    source["max_new"] = 2
    # Odd prompt ends in a pending token. Move the 3-token branches up to a flush boundary.
    mod = 1 if force_flush else 7
    source["prompt"] += " ?" * ((mod - len(lm.tokenizer.encode(source["prompt"]))) % 8)
    source["tokens"] = len(lm.tokenizer.encode(source["prompt"]))
    source["prompt_hash"] = d21.fingerprint(source["prompt"])
    native = d21.model_module.log_kv_chunk_attention
    r = d21.replay(lm, source)
    assert d21.model_module.log_kv_chunk_attention is native
    assert [t["value"] for t in r["targets"]] == source["target"]
    assert r["targets"][0]["depth"] > r["targets"][2]["depth"]
    assert [p["status"] for p in r["comparisons"]] == ["kept", "kept", "lost", "lost"]
    for arm in d21.POLICIES:
        assert (r[arm]["prefills"] > 1) == force_flush
        assert r[arm]["greedy"]["matches_d19"] is False
        assert len(r[arm]["greedy"]["key_by_token"]) == 2
        assert r[arm]["greedy"]["mean_read"]["max_relative_error"] < 1e-5
        for i, (spec, step) in enumerate(zip(r["prefixes"], r[arm]["steps"])):
            assert spec["prefix"] == " " + "".join(v + ", " for v in source["target"][:i])
            assert len(step["candidates"]) == 4
            assert sum(c["p_among_four"] for c in step["candidates"]) == pytest.approx(1.0)
            for j, candidate in enumerate(step["candidates"]):
                assert candidate["already_answered"] == (j < i)
                trial = spec["answer_ids"][j]
                assert len(trial) == 3
                expected = reference(lm, source, arm, spec["prefix_ids"], trial)
                assert candidate["answer_token_nll"] == pytest.approx(expected, abs=1e-5)
                assert candidate["answer_nll"] == pytest.approx(sum(expected) / len(expected))
                for read in (step["first_read"], candidate["mean_read"]):
                    assert read["max_relative_error"] < 1e-5
                    for layer in range(2):
                        total = sum(sum(read[k][layer]) for k in ("key", "value", "previous"))
                        assert total + read["ladder"][layer] + read["other"][layer] == pytest.approx(1.0, abs=1e-5)
                        assert not any(read["previous"][layer][i:])
                        assert read["ladder"][layer] > 0
    assert any(sum(a) > 0 for a in r["P3"]["steps"][1]["first_read"]["previous"])


@torch.inference_mode()
def test_real_greedy_and_separate_space_do_not_leak_into_nll():
    import eval as ev

    lm = tiny()
    source = row("niah_multivalue", 6, 0, 3)
    source.update(cohort="zero_gain", max_new=5)
    # A separate whitespace token prefaces the first number, as with Qwen.
    lm.tokenizer.processor.pre_tokenizer = pre_tokenizers.Split(Regex(r" |\d{3}|[^\d ]+"), behavior="isolated")
    ids = lm.tokenizer.encode(source["prompt"])
    source["tokens"] = len(ids)
    for arm in d21.POLICIES:
        d21.select_arm(lm, arm)
        generated = ev.LogKVLM._generate_chunked(lm, ids, len(ids) + 5, 0.0, None, 0.0)[len(ids) :]
        source[arm].update(generated=lm.tokenizer.decode(generated), generated_tokens=len(generated))
    r = d21.replay(lm, source)
    spec = r["prefixes"][0]
    assert spec["prefix_ids"] == [6]
    for arm in d21.POLICIES:
        assert r[arm]["greedy"]["matches_d19"]
        assert len(r[arm]["greedy"]["value_by_token"]) == 5
        candidate = r[arm]["steps"][0]["candidates"][0]
        assert candidate["answer_token_nll"] == pytest.approx(
            reference(lm, source, arm, [6], spec["answer_ids"][0]), abs=1e-5
        )


def test_d21_cli_summary_and_no_mutation(tmp_path, monkeypatch):
    lm = tiny()
    path, out = tmp_path / "d19.jsonl", tmp_path / "d21.jsonl"
    monkeypatch.setitem(d21.SETTINGS, "max_new", 2)
    rows = archive(lm)
    rows[1]["P3"]["hits"] = rows[1]["target"][:3]
    rows[1]["P3"]["generated"] = ", ".join(rows[1]["P3"]["hits"])
    # Keep one real pair in each cohort to exercise the CLI writer.
    for x in rows[3:]:
        x["D18"].update(hits=x["P3"]["hits"], generated=x["P3"]["generated"])
    rows[2]["P3"].update(hits=[], generated="")
    rows[1]["D18"].update(hits=[], generated="")
    original = "".join(json.dumps(x) + "\n" for x in rows)
    path.write_text(original)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(sys, "argv", ["trace", "--config", CONFIG, "--d21-from", str(path), "--out", str(out)])
    monkeypatch.setattr(trace, "build_lm", lambda args: (None, lm))
    trace.main()
    assert path.read_text() == original
    result = trace.read_jsonl(out)
    assert len(result) == 3
    assert [r["cohort"] for r in result] == list(d21.COHORTS)
    summary = json.loads(out.with_suffix(".summary.json").read_text())["all"]
    assert summary["targets"] == 12
    assert summary["lost"]["n"] == 4 and summary["rescued"]["n"] == 3
    assert summary["lost"]["greedy_pairs"] == 0
    assert summary["lost"]["P3"]["greedy_key_mass"] is None


@torch.inference_mode()
def test_gqa_read_uses_full_mass_and_distinguishes_the_current_tail():
    from litgpt.log_kv_cache import append_exact_tokens, log_kv_chunk_attention

    lm = tiny()
    ids = torch.tensor([1, 3, 0, 2] * 14)
    lm._forward(ids, 0, len(ids) - 1)
    cache = lm.model.transformer.h[0].attn.kv_cache
    q = torch.randn(1, 8, 1, 128)
    k, v = torch.randn(1, 2, 2, 128), torch.randn(1, 2, 2, 128)
    scale = 0.087
    y = log_kv_chunk_attention(cache, q, k, v, scale, 0.0, causal_tail=0)
    positions = cache._alpha_positions[0] + cache._recent_pos_host[0][: cache.recent_count] + [len(ids), len(ids) + 1]
    groups = [[positions[0]], [positions[-3]], [positions[-2]], [positions[-1]]] + [[]] * 8
    reading = d21.read_mass(cache, q, k, v, scale, y, groups)
    state = append_exact_tokens(cache.get_attention_state(), k, v)
    logits = q @ state.slot_k.repeat_interleave(4, dim=1).mT * scale
    logits += state.slot_w.log().repeat_interleave(4, dim=1).unsqueeze(2)
    logits[..., : state.slot_valid.size(-1)].masked_fill_(
        ~state.slot_valid.repeat_interleave(4, dim=1).unsqueeze(2), -torch.inf
    )
    expected = logits.softmax(-1).mean((0, 1, 2))
    torch.testing.assert_close(reading[:4], expected[[-len(positions), -3, -2, -1]])
    torch.testing.assert_close(reading[20], expected[: -len(positions)].sum())
    assert reading[22] < 1e-5


def test_matched_attention_uses_only_shared_visible_layers():
    r = dict(target=["7"], targets=[dict(key_positions=[8], value_positions=[11])])
    for arm, full, mass, nll in [("P3", [0, 1, 2], [0.1, 0.4, 0.5], 1.0), ("D18", [0, 2], [0.01, 0, 0.7], 2.0)]:
        read = dict(
            key=[[x / 2] for x in mass],
            value=[[x] for x in mass],
            visible_key=[[1], [1], [1]],
            visible_value=[[1], [1], [0]],
        )
        r[arm] = dict(
            hits=["7"] if arm == "P3" else [],
            greedy=dict(matches_d19=False, mean_read=read),
            layers=[dict(layer=i, targets=[dict(full_binding=i in full)]) for i in range(3)],
            steps=[dict(first_read=read, candidates=[dict(answer_nll=nll)])],
        )
    comparison = d21.compare_target(r, 0)
    assert comparison["common_read_layers"] == [0]
    assert comparison["lost_layers"] == [1]
    assert comparison["P3"]["common_value_mass"] == 0.1
    assert comparison["D18"]["common_value_mass"] == 0.01
    assert comparison["binding_count"] == "fewer" and comparison["matched_value_read"] == "weaker"
    assert comparison["delta_nll"] == 1.0
