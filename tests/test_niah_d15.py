"""D15 checks against deterministic CPU fixtures and the real Alpha selector."""

import functools
import gzip
import hashlib
import io
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from unused import niah_d15 as d15
from unused import niah_needle_trace as trace

F_CONFIG = "exp/qwen8b-32k/eval_ulysses_k12_checkpoint_k24_p2048_alpha_novelty_tok_span32.yaml"


def make_reports(root):
    paths = []
    for arm, policy in d15.ARMS.items():
        samples = {}
        for task in d15.TASKS:
            rows = []
            for i in range(100):
                refs = [str(1000000 + 10 * i + j) for j in range(4)]
                prompt = f"{task} {i} " + " ".join(
                    f"One of the special magic numbers for person{j if task=='niah_multiquery' else 0} is: {v}."
                    for j, v in enumerate(refs)
                )
                hits = refs[:2] if arm == "F" else [refs[:3], refs[:1], refs[:2], refs[2:]][i % 4]
                rows.append(
                    dict(
                        doc_id=i,
                        arguments=[[prompt, {}]],
                        doc={"outputs": refs if arm == "F" else refs[::-1]},
                        prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                        filtered_resps=[", ".join(hits)],
                        **{"131072": len(hits) / 4},
                    )
                )
            samples[task] = rows if arm == "F" else rows[::-1]
        report = dict(
            checkpoint_dir="original",
            log_kv_alpha_swap_policy=policy,
            log_kv_alpha_score="novelty_tok",
            log_kv_alpha_exact_tokens=2048,
            log_kv_alpha_span_max_tokens=32,
            log_kv_B_prime=356,
            log_kv_cluster_k_max=24,
            log_kv_semantic_flush_granularity=2048,
            log_kv_sink_tokens=0,
            log_kv_recent_size=2048,
            eval_prefill_chunk=32768,
            results=dict(samples=samples),
        )
        path = root / f"{arm}.json"
        path.write_text(json.dumps(report, indent=2))
        paths.append(path)
    return paths


def test_archive_pairs_and_rejects_invalid_input(tmp_path):
    paths = make_reports(tmp_path)
    settings, samples = d15.paired_inputs(paths)
    assert settings[0] == "original"
    for chunk in (samples[:8], samples[8:]):
        assert [r["cohort"] for r in chunk] == ["improved"] * 3 + ["regressed"] * 3 + ["unchanged"] * 2
        assert not chunk[-2]["rescued"] and len(chunk[-1]["rescued"]) == 2
    original = paths[1].read_text()
    for error in ("checkpoint", "policy", "duplicate", "missing", "prompt", "target", "score"):
        report = json.loads(original)
        rows = report["results"]["samples"][d15.TASKS[0]]
        if error == "checkpoint":
            report["checkpoint_dir"] = "other"
        elif error == "policy":
            report["log_kv_alpha_swap_policy"] = "p3_guard"
        elif error == "duplicate":
            rows.append(rows[0])
        elif error == "missing":
            rows.pop()
        elif error == "prompt":
            rows[0]["arguments"][0][0] += "!"
        elif error == "target":
            rows[0]["doc"]["outputs"][0] = "7777777"
        elif error == "score":
            rows[0]["131072"] = -1
        paths[1].write_text(json.dumps(report, indent=2))
        with pytest.raises(ValueError):
            d15.paired_inputs(paths)


def test_d15_uses_archived_checkpoint_and_official_prefill(monkeypatch, tmp_path):
    import eval as ev

    paths = make_reports(tmp_path)
    (checkpoint, settings, _), _ = d15.paired_inputs(paths)
    args = SimpleNamespace(
        config=F_CONFIG,
        checkpoint=checkpoint,
        length=131072,
        device="cpu",
        d15_from=paths,
        d15_settings=settings,
        d15_tokenizer="saved",
        hf_tokenizer=None,
    )

    @functools.wraps(ev.LogKVLM.__init__)
    def capture(self, path, **kwargs):
        assert path == "original" and kwargs["tokenizer_dir"] == "saved"
        assert kwargs["config_overrides"]["rope_adjustments"]["factor"] == 4
        assert kwargs["config_overrides"]["block_size"] == 132096
        assert kwargs["eval_prefill_chunk"] == 32768 and kwargs["log_kv_B_prime"] == 356

    monkeypatch.setattr(ev.LogKVLM, "__init__", capture)
    monkeypatch.setattr(trace, "_probe_model_paths", lambda ev, cfg, ckpt: (ckpt, cfg["tokenizer_dir"]))
    trace.build_lm(args)
    settings["log_kv_alpha_hybrid"] = True
    with pytest.raises(ValueError, match="archive log_kv_alpha_hybrid"):
        trace.build_lm(args)


def test_nearest_excludes_self_and_uses_selected_spans_only():
    cut = trace.al.cut_spans([[]], [[]], [[0, 1, 2, 3, 4]], [[False, True, True, True, True]], 0, 4)
    selected = trace.al.choose_spans(cut, [4, 3, 2, 1], 4)
    k = torch.tensor([[[[2.0, 0.0], [0.0, 2.0], [0.0, 1.0], [-1.0, 0.0], [-1.0, 0.0]]]])
    v = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]]])
    near = d15.nearest_spans(k, v, selected)
    assert [i[0] for i in near] == pytest.approx([2**-0.5, 2**-0.5, 0.0])
    assert [i[2] for i in near] == pytest.approx([1.0, -1.0, 1.0])
    assert near[0][1::2] == [1.0, 2.0]


@pytest.mark.parametrize("arm", ["F", "P3"])
def test_live_decisions_and_first_token_accounting(arm):
    stream = io.StringIO()
    targets = [dict(key_positions=[0], value_positions=[1, 2])]
    obs = d15.PoolTrace(arm, targets, stream, "hash", 10)
    cut = trace.al.cut_spans(
        [[(10, True)]], [list(range(10))], [list(range(10, 20))], [[False] * 5 + [True] + [False] * 3 + [True]], 10, 10
    )
    x = torch.ones(1, 1, 20, 2)
    scores = [1.0, 1.15, 0.8]
    live = obs.select(0, cut, x, x, scores, 10, 0, list(range(10, 20)), cold=False)
    expected = trace.al.choose_spans(cut, scores, 10, swap_policy=d15.ARMS[arm])
    assert live.keep == expected.keep and live.archive == expected.archive and live.spans == expected.spans
    event = json.loads(stream.getvalue())
    assert event["first_tokens"] == (10 if arm == "F" else 0)
    if arm == "F":
        assert not event["swaps"]
    else:
        (swap,) = event["swaps"]
        assert swap["victims"][0]["first_tokens"] == 10
        assert swap["discount_only"] and swap["margin"] > 0 > swap["full_margin"]
        assert swap["incoming"]["start"] == 10
        assert [s["start"] for s in swap["refill"]] == [16]
        assert [s["start"] for s in event["pool"]] == [10, 16]
        assert obs.layers[0]["timeline"][0]["events"][0]["reason"] == "later_eviction"


def test_target_rejected_vs_immediately_evicted():
    positions = list(range(10, 22))
    cut = trace.al.cut_spans([[(10, True)]], [list(range(10))], [positions], [([False] * 5 + [True]) * 2], 10, 10)
    x = torch.ones(1, 1, 22, 2)
    targets = [dict(key_positions=[10], value_positions=[11]), dict(key_positions=[16], value_positions=[17])]
    for arm in d15.ARMS:
        obs = d15.PoolTrace(arm, targets, io.StringIO(), "hash", 10)
        obs.select(0, cut, x, x, [0.5, 1.0, 0.9], 10, 0, positions, cold=False)
        events = obs.layers[0]["timeline"][0]["events"]
        if arm == "F":
            assert [e["reason"] for e in events] == ["admitted", "score_threshold"]
        else:
            assert [e["reason"] for e in events] == ["same_flush_eviction", "admitted"]
            assert events[0]["evicted_by_start"] == 16 and events[0]["accepted"]
            assert obs.layers[0]["counts"]["same_flush_victims"] == 1


def test_mandatory_tail_and_forced_eviction_are_separate():
    stream = io.StringIO()
    obs = d15.PoolTrace("P3", [dict(key_positions=[0], value_positions=[10])], stream, "hash", 10)
    cut = trace.al.cut_spans([[(4, True), (6, True)]], [list(range(10))], [[10]], [[False]], 10, 10)
    x = torch.ones(1, 1, 11, 2)
    obs.select(0, cut, x, x, [0.1, 1.0, 0.3], 10, 0, [10], cold=False)
    event = json.loads(stream.getvalue())
    assert event["forced"][0]["length"] == 4 and not event["swaps"]
    events = obs.layers[0]["timeline"][0]["events"]
    assert [e["reason"] for e in events] == ["forced_eviction", "pending"]


def tiny_lm(policy="full"):
    from litgpt.config import Config
    from litgpt.model import GPT

    torch.manual_seed(123)
    cfg = Config(
        block_size=128,
        n_layer=2,
        n_embd=64,
        n_head=2,
        head_size=128,
        n_query_groups=2,
        vocab_size=128,
        padding_multiple=1,
        rotary_percentage=1.0,
    )
    model = GPT(cfg).eval()
    model.set_alpha_span_boundary_ids([2], line_end_ids=[])
    model.set_log_kv_cache(
        batch_size=1,
        B=128,
        recent_size=8,
        prefill_block=8,
        second_order_scale=0.0,
        semantic_clusters=True,
        cluster_k_max=4,
        semantic_flush_granularity=8,
        semantic_anchor_mode="post_rope_mean",
        alpha_exact_tokens=8,
        alpha_span_max_tokens=4,
        budget_mode="direct_int8",
        storage_bits=8,
        shared_tier=True,
        B_prime=4,
        gamma_level_slack=0,
        gamma_level0_reinsert=True,
        gamma_top_merge="lightest",
        beta_novelty=True,
        beta_adaptive_merge=True,
        alpha_score="novelty_tok",
        alpha_swap_policy=policy,
    )
    tok = Tokenizer(models.WordLevel({"?": 0, "One": 1, ".": 2, "for": 3, "is": 4}, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = SimpleNamespace(processor=tok, encode=lambda s: torch.tensor(tok.encode(s).ids))
    return SimpleNamespace(
        model=model,
        tokenizer=tokenizer,
        _device="cpu",
        checkpoint_dir="original",
        log_kv_semantic_flush_granularity=8,
        log_kv_cluster_k_max=4,
        log_kv_B_prime=4,
        log_kv_recent_size=8,
        log_kv_alpha_exact_tokens=8,
        log_kv_alpha_span_max_tokens=4,
        _set_eval_cache=model.reset_log_kv_cache,
        _reset_eval_cache=model.reset_log_kv_cache,
        _prefill_chunk=lambda: 128,
        _forward=lambda ids, start, last: model(
            ids[None], torch.arange(len(ids)), input_pos_maxp1=len(ids), lm_head_start=last
        ),
    )


def test_paired_prefill_only(monkeypatch, tmp_path):
    paths = make_reports(tmp_path)
    expected = {}
    first = d15.paired_inputs(paths)[1][0]
    with torch.inference_mode():
        for arm, policy in d15.ARMS.items():
            native = tiny_lm(policy)
            ids = native.tokenizer.encode(first["prompt"])
            native._forward(ids, 0, len(ids) - 1)
            expected[arm] = [list(b.attn.kv_cache._alpha_positions[0]) for b in native.model.transformer.h]
    lm = tiny_lm()
    calls = []
    monkeypatch.setattr(trace, "_ACTIVE", [None])
    monkeypatch.setattr(trace.al, "select_spans", trace.al.select_spans)
    for name in ("_alpha_route_flush", "_alpha_prefetch_scores"):
        monkeypatch.setattr(trace.LogStructuredKVCache, name, getattr(trace.LogStructuredKVCache, name))
    monkeypatch.setattr(trace.LogStructuredKVCache, "_niah_trace_installed", False, raising=False)
    monkeypatch.setattr(trace, "build_lm", lambda args: (None, lm))
    monkeypatch.setattr(trace, "answer_nll", lambda *a: pytest.fail("D15 ran NLL"))
    monkeypatch.setenv("WORLD_SIZE", "1")
    lm.model.register_forward_pre_hook(lambda m, a: calls.append((a[0].shape[1], trace._ACTIVE[0].d15.arm)))
    out = tmp_path / "summary.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["trace", "--config", F_CONFIG, "--device", "cpu", "--d15-from", *map(str, paths), "--out", str(out)],
    )
    trace.main()
    rows = trace.read_jsonl(out)
    assert len(rows) == 16 and len({r["prompt_hash"] for r in rows}) == 16
    assert calls == [(r["tokens"], a) for r in rows for a in ("F", "P3")]
    for row in rows:
        assert "prompt" not in row and len(row["targets"]) == 4
        with gzip.open(row["swaps_file"], "rt") as stream:
            events = [json.loads(line) for line in stream]
        for arm in d15.ARMS:
            layers = row[arm]["layers"]
            stats = row[arm]["summary"]
            assert sum(stats["full_binding"]["layers_by_count"]) == 2
            assert stats["first_total"] == 16
            assert 0 <= stats["repeated_tokens"] < stats["pool_tokens"] <= 16
            assert all(len(layer["targets"]) == 4 for layer in layers)
            assert sum(len(e["swaps"]) for e in events if e["arm"] == arm) == stats["counts"]["swaps"]
            assert all(e["prompt_hash"] == row["prompt_hash"] for e in events)
            assert all(len(l["timeline"]) >= 2 for l in layers)
            if row["prompt_hash"] == first["prompt_hash"]:
                for i, positions in enumerate(expected[arm]):
                    end = [e for e in events if e["arm"] == arm and e["layer"] == i][-1]
                    assert [s["start"] + j for s in end["pool"] for j in range(s["length"])] == positions
