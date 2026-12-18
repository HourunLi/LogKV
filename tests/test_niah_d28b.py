"""D28-B follows actual paths through branching, EOS submission, stopping and final ranking."""

import json
import sys
from collections import Counter
from copy import deepcopy

import pytest
import torch

from test_niah_d21 import CONFIG, archive, tiny
from unused import niah_d21 as archives
from unused import niah_d22b as beam
from unused import niah_d28b as d28
from unused import niah_needle_trace as cli


def logits_for_step(step, last=None):
    # Step 2: ordinary children [1,0] and [1,1] would prune Greedy [0,5].
    if step == 1:
        return torch.tensor([1.0, 0.95] + [-12.0] * 6)
    if step == 2:
        if last == 0:
            return torch.tensor([0.0] * 5 + [0.25, 0.0, 0.0])
        return torch.tensor([4.0, 3.85, 3.80, 3.75] + [-9.0] * 4)
    return torch.zeros(8) if last == 0 else torch.tensor([12.0] + [0.0] * 7)


@pytest.mark.parametrize("eos", [None, 5])
def test_cost_and_survival_without_changing_search(eos):
    def run(anchored, observer=None):
        calls = []

        def advance(children):
            calls.append(children.copy())
            return [logits_for_step(len(calls) + 1, tok) for _, tok in children]

        out = beam.beam_search(logits_for_step(1), eos, 3, advance, keep_greedy=anchored, observer=observer)
        return out, calls

    a, _ = run(False)
    trace = d28.BeamTrace()
    b, calls = run(True, trace)
    assert (b, calls) == run(True)
    assert a["token_ids"] == [1, 1, 0]
    assert b["forced_steps"] == [2]
    trace.annotate(a["token_ids"], b["token_ids"], b["runner_up"]["token_ids"])
    (e,) = trace.events
    assert e["step"] == 2 and e["protected"]["token_ids"] == [0, 5]
    assert e["first_absent_step"] is None
    expected = logits_for_step(1).log_softmax(0)
    score0 = expected[0] + logits_for_step(2, 0).log_softmax(0)[5]
    score1 = expected[1] + logits_for_step(2, 1).log_softmax(0)[1]
    assert e["protected"]["parent_logprob"] == pytest.approx(expected[0].item())
    assert e["protected"]["token_logprob"] == pytest.approx(logits_for_step(2, 0).log_softmax(0)[5].item())
    path = trace.reference_path(a["token_ids"])
    if eos is None:
        assert e["winner_ancestor"] and not e["runner_up_ancestor"]
        assert path["reason"] == "direct_swap" and path["first_missing_step"] == 2
        assert e["displaced_reference"] and e["displaced"]["token_ids"] == [1, 1]
        assert e["cost"] == pytest.approx((score1 - score0).item())
    else:
        assert not e["winner_ancestor"] and e["runner_up_ancestor"]
        assert path["reason"] == "winner" and path["first_missing_step"] is None
        assert not e["displaced_reference"] and e["cost"] is None and e["displaced"] is None
        assert e["eos_cutoff_gap"] == pytest.approx((score1 - score0).item())


def test_reference_loss_distinguishes_early_stop_pruning_and_finished_slots():
    t = d28.BeamTrace()
    t.proposed([([1], -1), ([2], -2)], [])
    t.selected([([1], -1), ([2], -2)], [])
    done = [dict(token_ids=[1, 0], mean_logprob=-1), dict(token_ids=[2, 0], mean_logprob=-2)]
    t.proposed([([1, 3], -3), ([2, 4], -4)], done)
    t.selected([], done)
    assert t.reference_path([1, 3, 4])["reason"] == "early_stop"
    assert t.reference_path([1, 4])["reason"] == "ordinary_prune"
    assert t.reference_path([1, 0])["reason"] == "winner"
    assert t.reference_path([2, 0])["reason"] == "runner_up"


@pytest.mark.parametrize("force", [True, False])
def test_completed_reference_can_be_displaced_by_protected_or_regular_eos(force):
    trace = d28.BeamTrace()
    done = [dict(token_ids=[0], mean_logprob=-1.5)]
    live = [([1], -0.6), ([2], -1.6)]
    trace.proposed(live, done)
    trace.selected(live, done)
    done.append(dict(token_ids=[1, 0], mean_logprob=-2))
    live = [([1, 2], -1), ([2, 3], -2)]
    trace.proposed(live, done)
    trace.selected(live, done)
    new = dict(token_ids=[2, 3, 0], mean_logprob=-1)
    trace.proposed([], done if force else done + [new])
    trace.selected([], [new, done[0]])
    path = trace.reference_path([1, 0])
    assert path["reason"] == ("forced_eos" if force else "finished_pruned")
    assert path["first_missing_step"] == 3


def test_one_record_per_target_and_no_credit_after_first_hit():
    events = [dict(step=i, winner_ancestor=True, runner_up_ancestor=i <= 3) for i in (2, 3, 5, 6)]
    a = dict(hits=["X", "Z"], first_hit_step={"X": 2, "Z": 3})
    b = dict(hits=["X", "Y"], first_hit_step={"X": 1, "Y": 5})
    runner = dict(first_hit_step={"Y": 6, "Z": 4})
    x, y, z, w = d28.contributions("XYZW", a, b, runner, events)
    assert x["status"] == "kept" and x["winner"]["interventions"] == 0
    assert y["status"] == "rescued"
    assert y["winner"] == dict(hit_step=5, first_intervention=2, last_intervention=5, interventions=3)
    assert y["runner_up"]["last_intervention"] == 3
    assert z["status"] == "regressed" and z["winner"]["hit_step"] is None
    assert z["runner_up"]["first_intervention"] == 2
    assert w["status"] == "missed"


def test_wrong_number_is_timed_at_its_first_complete_occurrence(monkeypatch):
    lm = tiny()
    text = "99999999 9999999 9999999"
    monkeypatch.setattr(lm.tokenizer, "decode", lambda ids: text[: len(ids)])
    out = dict(token_ids=list(range(len(text))), generated=text, mean_logprob=-1.0)
    result = d28.candidate(lm.tokenizer, out, [])
    assert result["wrong7"] == ["9999999", "9999999"]
    assert result["first_wrong7_step"] == {"9999999": 16}


@torch.inference_mode()
def test_actual_cpu_logkv_replays_only_one_prefill_and_unchanged_beams():
    lm = tiny()
    src = archive(lm)[1]
    src.update(seed=2301, max_new=12, cohort="control")
    ids = lm.tokenizer.encode(src["prompt"])
    src["P3"] = beam.run_arm(lm, ids, src, "P3", list(beam.D26_DECODERS), beam.D26_DECODERS)
    out = d28.replay(lm, src, 0)
    b = src["P3"][d28.ANCHORED]
    assert out["prefill_runs"] == 1 and out["matches_d26"]
    assert out["winner"]["mean_logprob"] == b["mean_logprob"]
    assert out["runner_up"]["mean_logprob"] == b["runner_up"]["mean_logprob"]
    assert [e["step"] for e in out["interventions"]] == b["forced_steps"]


def controlled_lm():
    """Use real CPU P3 cache forwards with controlled logits to exercise both branches."""
    lm = tiny()
    native = lm._forward
    step = 0

    def forward(ids, pos, last):
        nonlocal step
        native(ids, pos, last)
        if not pos:
            step = len(ids)
        return logits_for_step(pos - step + 2 if pos else 1, ids[-1].item())[None, None]

    def decode(ids):
        path = ids.tolist()
        if path[:2] == [1, 1]:
            return "1111111"
        if path[:2] == [0, 5]:
            return "2222222 9999999"
        return ""

    lm._forward = forward
    lm.tokenizer.decode = decode
    return lm


@torch.inference_mode()
def d26_rows(lm):
    rows = archive(lm)
    for r in rows:
        r.pop("D18")
        r["prompt"] += " 5555555 6666666"
        r["prompt_hash"] = archives.fingerprint(r["prompt"])
        r["tokens"] = len(lm.tokenizer.encode(r["prompt"]))
        r.update(length=r["tokens"], max_new=3, seed=2301, beam_width=2, length_penalty=1.0)
    src = rows[0]
    ids = lm.tokenizer.encode(src["prompt"])
    pair = beam.run_arm(lm, ids, src, "P3", list(beam.D26_DECODERS), beam.D26_DECODERS)
    pair["beam2"]["matches_d23"] = pair[d28.ANCHORED]["matches_d23_greedy"] = True
    for i, r in enumerate(rows):
        r["P3"] = deepcopy(pair)
        value = "2222222" if i < 10 else "1111111" if i < 16 else "6666666"
        r["target"] = [value, "3333333", "4444444", "5555555"]
        for name in beam.D26_DECODERS:
            o = r["P3"][name]
            o.update(d28.score_generation(o["generated"], r["target"]))
    return rows


def test_archive_cli_and_summary(tmp_path, monkeypatch):
    lm = controlled_lm()
    rows = d26_rows(lm)
    monkeypatch.setitem(archives.SETTINGS, "length", rows[0]["length"])
    monkeypatch.setitem(archives.SETTINGS, "max_new", 3)
    src, out = tmp_path / "d26.jsonl", tmp_path / "trace.jsonl"
    data = "".join(json.dumps(r) + "\n" for r in reversed(rows))
    for bad in (dict(beam_width=3), dict(prompt_hash="bad"), dict(checkpoint="other"), dict(B_prime=123)):
        src.write_text(json.dumps(rows[-1] | bad) + "\n" + data.split("\n", 1)[1])
        with pytest.raises(ValueError):
            d28.select_prompts(src)
    src.write_text(data)
    chosen = d28.select_prompts(src)
    assert Counter(r["cohort"] for r in chosen) == d28.COHORTS
    assert {r["index"] for r in chosen if r["cohort"] == "control"} == {12, 30}
    argv = ["diag", "--config", CONFIG, "--d28b-from", str(src), "--out", str(out)]
    monkeypatch.setenv("WORLD_SIZE", "1")
    for extra in (["--checkpoint", "later"], ["--samples", "8"], ["--seed", "42"], ["--out", str(src)]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            cli.main()

    def build(args):
        assert args.checkpoint == "original" and args.length == 131072 and args.max_new == 128
        return None, lm

    monkeypatch.setattr(cli, "build_lm", build)
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    results = cli.read_jsonl(out)
    assert src.read_text() == data
    assert [r["prompt_hash"] for r in results] == [r["prompt_hash"] for r in chosen]
    assert all(r["matches_d26"] and r["prefill_runs"] == 1 and r["forwards"] == 4 for r in results)
    assert all(r["reference_path"]["first_missing_step"] == 2 for r in results)
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["improved"]["linked_rescues"] == 10
    assert summary["regressed"]["targets"]["regressed"] == 6
    assert summary["all"]["winner_ancestors"] == summary["all"]["live_swaps"] == 18
    assert summary["control"]["linked_new_wrong7"] == 4

    bad = deepcopy(chosen[0])
    bad["P3"][d28.ANCHORED]["forced_steps"] = []
    replayed = d28.replay(lm, bad, 0)
    assert replayed["mismatches"] == ["forced_steps"]
    assert d28.summarize([replayed])["all"]["matched"] == 0
