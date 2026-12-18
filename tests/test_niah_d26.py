"""D26 uses live logits for both searches and archived P3 outputs only for reproduction checks."""

import json
import sys
from collections import Counter

import pytest
import torch

from test_niah_d21 import CONFIG, archive, tiny
from unused import niah_d21 as archives
from unused import niah_d22b as decoding
from unused import niah_needle_trace as trace


@pytest.mark.parametrize("eos", [None, 5])
def test_anchor_outside_top_four_can_win_without_an_extra_forward(eos):
    # At step two the four best children all descend from token 1. Greedy follows 0 -> 5.
    start = torch.tensor([1.0, 0.95] + [-12.0] * 6)
    diffuse = torch.tensor([0.0] * 5 + [0.25, 0.0, 0.0])
    other = torch.tensor([4.0, 3.85, 3.80, 3.75] + [-9.0] * 4)
    calls = []

    def advance(children):
        calls.append(children)
        if len(calls) == 1:
            return [diffuse, other]
        return [torch.zeros(8) if p else torch.tensor([12.0] + [0.0] * 7) for p, _ in children]

    normal = decoding.beam_search(start, eos, 3, advance)
    assert calls == [[(0, 0), (0, 1)], [(1, 0), (1, 1)]]
    calls.clear()
    anchor = decoding.beam_search(start, eos, 3, advance, keep_greedy=True)
    # A finished anchor releases its slot. The other two paths can keep searching.
    assert calls == [[(0, 0), (0, 1)], [(1, 0), (1, 1) if eos else (0, 5)]]
    assert normal["forwards"] == anchor["forwards"] == 4
    assert normal["token_ids"][0] == 1
    assert anchor["forced_steps"] == [2] and anchor["greedy_complete"]
    assert anchor["token_ids"] == anchor["greedy_token_ids"] == ([0, 5] if eos else [0, 5, 0])
    assert anchor["mean_logprob"] == pytest.approx(anchor["logprob"] / len(anchor["token_ids"]))


def test_unforced_path_preserves_mean_ranking_and_early_stop():
    # Greedy stops immediately. The longer continuation wins on mean score, then the
    # two remaining paths cannot beat even the runner-up at the length cap.
    def advance(children):
        assert children == [(0, 1), (0, 2)]
        return [torch.tensor([10.0, 0.0, -1.0]), torch.tensor([9.0, 0.0, -1.0])]

    first = torch.tensor([0.55, 0.43, 0.02]).log()
    normal = decoding.beam_search(first, 0, 12, advance)
    result = decoding.beam_search(first, 0, 12, advance, keep_greedy=True)
    assert result["forced_steps"] == [] and result["greedy_token_ids"] == [0]
    assert {k: result[k] for k in normal} == normal
    assert normal["token_ids"] == [1, 0] and normal["runner_up"]["token_ids"] == [0]
    assert normal["forwards"] == 2


def test_128_step_budget_tracks_greedy_even_on_ties():
    def advance(children):
        assert len(children) == 2 and len(set(children)) == 2
        return [torch.zeros(8), torch.zeros(8)]

    out = decoding.beam_search(torch.zeros(8), None, 128, advance, keep_greedy=True)
    assert out["forwards"] == 254
    assert out["greedy_token_ids"] == [0] * 128
    assert out["greedy_complete"]


@pytest.mark.parametrize("rank,limit", [(0, 3), (1, 12)])
@torch.inference_mode()
def test_real_p3_matches_independent_d23_through_rewind_and_flush(rank, limit):
    lm = tiny()
    r = archive(lm)[0]
    r["max_new"] = limit
    ids = lm.tokenizer.encode(r["prompt"])
    r["P3"] = decoding.run_arm(lm, ids, r, "P3", ["greedy", "beam2"])
    new = decoding.replay(lm, r, rank, 0, d26=True)
    assert "D18" not in new
    p3 = new["P3"]
    assert len(p3["prefills"]) == (2 if limit == 12 else 1)
    assert p3["beam2"]["matches_d23"] and p3["anchored_beam2"]["matches_d23_greedy"]
    assert p3["beam2"]["runner_up"]["token_ids"] == r["P3"]["beam2"]["runner_up"]["token_ids"]
    # Changing the archived outputs must change the checks, never the generated tokens.
    for method in ("greedy", "beam2"):
        r["P3"][method]["token_ids"] = [-1]
    again = decoding.replay(lm, r, rank, 1, d26=True)["P3"]
    assert p3["order"] == again["order"][::-1]
    assert not again["beam2"]["matches_d23"] and not again["anchored_beam2"]["matches_d23_greedy"]
    for method in decoding.D26_DECODERS:
        assert p3[method]["token_ids"] == again[method]["token_ids"]


def test_cli_pairs_all_prompts_and_reports_cost_and_errors(tmp_path, monkeypatch):
    lm = tiny()
    rows = archive(lm)
    texts = ["1111111 9999999 9999999", "1111111 2222222 3333333 4444444"]
    lm.tokenizer.decode = lambda tokens: texts[tokens.item()]
    length = max(r["tokens"] for r in rows)
    monkeypatch.setitem(archives.SETTINGS, "length", length)
    monkeypatch.setitem(archives.SETTINGS, "max_new", 4)
    for r in rows:
        r.pop("D18")
        r.update(length=length, max_new=4, seed=2301, beam_width=2, length_penalty=1.0)
        r["P3"] = {"swap_policy": "p3"}
        for name in ("beam2", "greedy"):
            r["P3"][name] = dict(token_ids=[0], generated_tokens=1, generated=texts[0], hits=["1111111"])
    path, out = tmp_path / "d23.jsonl", tmp_path / "d26.jsonl"
    data = "".join(json.dumps(r) + "\n" for r in rows)
    for bad in (dict(beam_width=3), dict(length_penalty=0.5), dict(prompt_hash="bad"), dict(checkpoint="later")):
        path.write_text(json.dumps(rows[0] | bad) + "\n" + data.split("\n", 1)[1])
        with pytest.raises(ValueError):
            archives.load_d23(path)
    path.write_text(data)
    argv = ["trace", "--config", CONFIG, "--d26-from", str(path), "--out", str(out)]
    monkeypatch.setenv("WORLD_SIZE", "1")
    for extra in (["--checkpoint", "later"], ["--samples", "3"], ["--seed", "5"], ["--out", str(path)]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            trace.main()

    def build(args):
        assert args.checkpoint == "original" and args.max_new == 128 and args.length == 131072
        return None, lm

    def standard(*args):
        return dict(token_ids=[0], runner_up=dict(token_ids=[1]), forwards=4)

    def anchored(*args):
        return dict(token_ids=[1], runner_up=dict(token_ids=[0]), forwards=6,
                    greedy_token_ids=[0], greedy_complete=True, forced_steps=[1])

    monkeypatch.setattr(trace, "build_lm", build)
    monkeypatch.setitem(decoding.D26_DECODERS, "beam2", standard)
    monkeypatch.setitem(decoding.D26_DECODERS, "anchored_beam2", anchored)
    monkeypatch.setattr(sys, "argv", argv)
    trace.main()
    assert path.read_text() == data
    result = trace.read_jsonl(out)
    assert [r["prompt_hash"] for r in result] == [r["prompt_hash"] for r in rows]
    assert Counter(r["P3"]["order"][0] for r in result) == {"beam2": 32, "anchored_beam2": 32}
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    for task in (*archives.TASKS, "all"):
        n = 64 if task == "all" else 32
        s = summary[task]
        assert s["prompts"] == s["forced_prompts"] == n and not s["d23_beam_mismatches"]
        assert s["P3_beam2"]["recall"] == 0.25 and s["P3_anchored_beam2"]["all_four"] == 1
        change = s["P3_beam2_to_P3_anchored_beam2"]
        assert change["net"] == change["rescued"] == 3 * n and change["regressed"] == 0
        assert change["all_four_gained"] == n and change["all_four_lost"] == 0
        assert change["wrong_7digit_delta"] == change["wrong_numbers_delta"] == -2 * n
        assert change["repeats_delta"] == -n and change["forwards_delta"] == 2 * n
