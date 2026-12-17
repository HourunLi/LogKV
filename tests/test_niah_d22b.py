"""D22-B top-one decoding, branching LogKV state and per-prompt accounting."""

import json
import math
import sys

import pytest
import torch

from test_niah_d21 import CONFIG, archive, tiny
from unused import niah_d22b as d22
from unused import niah_needle_trace as trace


def test_length_normalized_beam_counts_eos_and_replenishes_active_paths():
    # Greedy would emit EOS with p=.55. The less probable longer path has a better mean.
    calls = []

    def advance(children):
        calls.append(children)
        return [torch.tensor([0.98, 0.015, 0.005]).log(), torch.tensor([0.4, 0.35, 0.25]).log()]

    best = d22.beam_search(torch.tensor([0.55, 0.43, 0.02]).log(), 0, 2, advance)
    assert calls == [[(0, 1), (0, 2)]]
    assert best["token_ids"] == [1, 0]
    assert best["logprob"] == pytest.approx(math.log(0.43 * 0.98))
    assert best["mean_logprob"] == pytest.approx(math.log(0.43 * 0.98) / 2)
    assert best["runner_up"]["token_ids"] == [0]
    assert best["logprob"] < best["runner_up"]["logprob"]


def test_global_beam_scores_and_128_token_cap():
    calls = []

    def advance(children):
        calls.append(children)
        for_main = [0.0, -2.0, -3.0]
        # The lower-probability parent's top child still loses to both children of the best parent.
        return [torch.tensor(for_main), torch.tensor([-50.0, -50.0, 2.0])]

    best = d22.beam_search(torch.tensor([0.0, -4.0, -5.0]), None, 128, advance)
    assert len(calls) == 127 and len(best["token_ids"]) == 128 and best["forwards"] == 254
    assert calls[1] == [(0, 0), (0, 1)]
    assert best["mean_logprob"] == pytest.approx(best["logprob"] / 128)


@torch.inference_mode()
@pytest.mark.parametrize("arm,n", [("P3", 39), ("D18", 40), ("D18", 41)])
def test_two_live_tails_match_fresh_prefills_through_reordering_and_flush(arm, n):
    lm, ref = tiny(), tiny()
    ids = torch.arange(n) % 7
    d22.select_arm(lm, arm)
    lm._forward(ids, 0, n - 1)
    branches = d22.BeamCache(lm, n)
    prefixes = [[]]
    # Joint siblings, reversed parents, a duplicated parent and another split.
    # Recent has 8 slots. Both pending-token and full-Recent states occur.
    for step in range(11):
        indices = (0, 0) if step == 0 else (1, 1) if step in (3, 9) else (1, 0)
        children = [(indices[0], 2), (indices[1], 5 + step)]
        prefixes = [prefixes[i] + [tok] for i, tok in children]
        outputs = branches(children)
        for prefix, actual in zip(prefixes, outputs):
            d22.select_arm(ref, arm)
            ref._forward(ids, 0, n - 1)
            for j, tok in enumerate(prefix):
                expected = ref._forward(torch.tensor([tok]), n + j, 0)[0, -1]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("rank,limit", [(0, 3), (1, 12)])
@torch.inference_mode()
def test_greedy_reproduces_d19_and_beam_matches_independent_paths(rank, limit):
    import eval as ev

    lm = tiny()
    source = archive(lm)[0]
    ids = lm.tokenizer.encode(source["prompt"])
    n = len(ids)
    source["max_new"] = limit
    reference = {}
    for arm in d22.POLICIES:
        d22.select_arm(lm, arm)
        generated = ev.LogKVLM._generate_chunked(lm, ids, n + limit, 0.0, None, 0.0)[n:]
        source[arm].update(generated=lm.tokenizer.decode(generated), generated_tokens=len(generated))
        d22.select_arm(lm, arm)
        first = lm._forward(ids, 0, n - 1)[0, -1]
        paths = [([], 0.0)]
        # Full vocabulary expansion, reconstructing each live parent from the prompt.
        for _ in range(limit):
            possible = []
            for prefix, total in paths:
                logits = first
                if prefix:
                    d22.select_arm(lm, arm)
                    lm._forward(ids, 0, n - 1)
                    for j, t in enumerate(prefix):
                        logits = lm._forward(torch.tensor([t]), n + j, 0)[0, -1]
                possible.extend((prefix + [t], total + v) for t, v in enumerate(logits.log_softmax(-1).tolist()))
            paths = sorted(possible, key=lambda pair: -pair[1])[:2]
        reference[arm] = paths
    result = d22.replay(lm, source, rank, 0)
    for arm in d22.POLICIES:
        a = result[arm]
        assert a["greedy"]["matches_d19"]
        assert len(a["prefills"]) == (2 if limit == 12 else 1)
        for actual, (ids, score) in zip([a["beam2"], a["beam2"]["runner_up"]], reference[arm]):
            assert actual["token_ids"] == ids
            assert actual["mean_logprob"] == pytest.approx(score / len(ids), abs=1e-5)
        assert a["beam2"]["decode"]["peak_bytes"] is None
        assert a["greedy"]["forwards"] == limit - 1


def test_cuda_accounting(monkeypatch):
    calls = []
    for key, value in [
        ("synchronize", None),
        ("memory_allocated", 100),
        ("reset_peak_memory_stats", None),
        ("max_memory_allocated", 156),
    ]:
        monkeypatch.setattr(torch.cuda, key, lambda device, k=key, v=value: calls.append(k) or v)
    _, cost = d22.measure(torch.device("cuda:1"), lambda: calls.append("run"))
    assert calls == [
        "synchronize",
        "memory_allocated",
        "reset_peak_memory_stats",
        "run",
        "synchronize",
        "max_memory_allocated",
    ]
    assert cost["peak_bytes"] == 156 and cost["extra_bytes"] == 56


def test_aggregate_counts_different_targets_and_extra_cost():
    def result(hits, seconds, peak, extra):
        return dict(hits=list(hits), decode=dict(time_s=seconds, peak_bytes=peak, extra_bytes=extra))

    pairs = [("abcd", "abc"), ("b", "abcd"), ("bc", "ab")]
    rows = [dict(P3=dict(greedy=result(x, 2, 100, 5), beam2=result(y, 3, 120, 23))) for x, y in pairs]
    s = d22._compare(rows, ("P3", "greedy"), ("P3", "beam2"))
    assert (s["rescued"], s["regressed"], s["net"]) == (4, 2, 2)
    assert (s["improved"], s["worse"], s["tied"]) == (1, 1, 1)
    assert s["all_four_gained"] == s["all_four_lost"] == 1
    assert s["mean_decode_delta_s"] == 1 and s["decode_change"] == 0.5
    assert s["max_decode_peak_delta_bytes"] == s["mean_decode_peak_delta_bytes"] == 20
    assert s["mean_decode_extra_delta_bytes"] == 18


def test_cli_runs_all_64_without_cohort_filtering(tmp_path, monkeypatch):
    lm = tiny()
    monkeypatch.setitem(d22.SETTINGS, "max_new", 3)
    rows = archive(lm)
    path, out = tmp_path / "d19.jsonl", tmp_path / "d22b.jsonl"
    original = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(original)
    argv = ["trace", "--config", CONFIG, "--d22b-from", str(path), "--out", str(out)]
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(sys, "argv", argv + ["--checkpoint", "another"])
    with pytest.raises(SystemExit):
        trace.main()

    def build(args):
        assert args.length == 131072 and args.checkpoint == "original"
        return None, lm

    monkeypatch.setattr(trace, "build_lm", build)
    monkeypatch.setattr(sys, "argv", argv)
    trace.main()
    assert path.read_text() == original
    result = trace.read_jsonl(out)
    assert [s["prompt_hash"] for s in result] == [r["prompt_hash"] for r in rows]
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["all"]["targets"] == 256
    for task in d22.TASKS:
        assert summary[task]["prompts"] == 32
        for arm in d22.POLICIES:
            for name in d22.DECODERS:
                assert sum(summary[task][f"{arm}_{name}"]["hits_0_to_4"]) == 32
            assert summary[task][f"{arm}_greedy_to_{arm}_beam2"]["max_decode_peak_delta_bytes"] is None
