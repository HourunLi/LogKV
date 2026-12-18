"""D23 uses the D22-B policies on fresh prompts, without an old decoding reference."""

import functools
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from test_niah_d15 import make_reports
from test_niah_d19 import CONFIG, docs
from test_niah_d21 import row
from unused import niah_d19 as d19
from unused import niah_d22b as d22
from unused import niah_needle_trace as trace


@pytest.fixture
def archives(tmp_path):
    _, p3 = make_reports(tmp_path)
    report = dict(benchmark=",".join(d19.TASKS), **json.loads(p3.read_text()))
    path = tmp_path / "eval_results_1.json"
    path.write_text(json.dumps(report, indent=2))
    (tmp_path / "eval_results_2.json").write_text(json.dumps({"benchmark": "long_ppl"}, indent=2))
    (tmp_path / "eval_results_4.json").write_text(json.dumps({"benchmark": "niah_single_2"}, indent=2))
    old = tmp_path / "d19.jsonl"
    old.write_text("".join(json.dumps(row(t, i, 0, 0)) + "\n" for t in d19.TASKS for i in range(32)))
    return old, path, tmp_path / "d23.jsonl"


def test_exclude_both_archives_even_if_directory_has_a_newer_report(archives):
    old, path, out = archives
    report = json.loads(path.read_text())
    entry = report["results"]["samples"][d19.TASKS[0]][0]
    original = entry["arguments"][0][0]
    entry["arguments"][0][0] = "other " + original
    entry["prompt_hash"] = d19.fingerprint("other " + original)
    (path.parent / "eval_results_3.json").write_text(json.dumps(report, indent=2))
    checkpoint, excluded, info = d19.d23_inputs(old, path.parent, out)
    assert checkpoint == "original" and len(excluded) == 265
    assert info["excluded_d13"] == 201 and info["excluded_d19"] == 64
    for prompt in (original, "other " + original, row(d19.TASKS[1], 31, 0, 0)["prompt"]):
        args = SimpleNamespace(seed=2301, length=131072, samples=1)
        with pytest.raises(ValueError, match="repeated prompt"):
            d19.fresh_samples(args, None, excluded, lambda *_: [dict(prompt=prompt)], trace.render_prompt)


def test_d23_rejects_damaged_or_mismatched_sources(archives):
    old, path, out = archives
    with pytest.raises(ValueError, match="distinct"):
        d19.d23_inputs(old, path, path)
    report = json.loads(path.read_text())
    report["checkpoint_dir"] = "other"
    path.write_text(json.dumps(report, indent=2))
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        d19.d23_inputs(old, path, out)
    old.write_text(old.read_text().replace('"prompt_hash": "', '"prompt_hash": "bad', 1))
    with pytest.raises(ValueError, match="prompt_hash mismatch"):
        d19.d23_inputs(old, path, out)


def test_d23_requires_full_length_even_without_archived_token_count():
    lm = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda _: torch.zeros(64)), _device="cpu")
    with pytest.raises(ValueError, match="Unexpected D23 prompt length"):
        d22.replay(lm, dict(prompt="short", prompt_hash="hash", length=131072), 0, 0, fresh=True)


def test_d23_cli_four_way_summary(archives, monkeypatch):
    import eval as ev
    from transformers import AutoTokenizer

    old, path, out = archives
    argv = ["trace", "--config", CONFIG, "--d23-from", str(old), str(path.parent), "--out", str(out)]
    monkeypatch.setenv("WORLD_SIZE", "1")
    for flags in (["--samples", "8"], ["--checkpoint", "latest"], ["--max-new", "64"], ["--length", "32768"]):
        monkeypatch.setattr(sys, "argv", argv + flags)
        with pytest.raises(SystemExit):
            trace.main()

    class Model:
        @functools.wraps(ev.LogKVLM.__init__)
        def __init__(self, checkpoint, **kwargs):
            assert checkpoint == "original" and kwargs["log_kv_alpha_swap_policy"] == "p3"
            self.__dict__.update(kwargs)
            self._device = "cpu"
            self.checkpoint_dir = checkpoint
            self._prefill_chunk = lambda: self.eval_prefill_chunk
            self._set_eval_cache = self._reset_eval_cache = lambda: None
            attn = SimpleNamespace(kv_cache=SimpleNamespace(token_count=0, recent_count=0), _log_kv_pending=None)
            self.model = SimpleNamespace(
                max_seq_length=132096, transformer=SimpleNamespace(h=[SimpleNamespace(attn=attn)])
            )
            self._forward = lambda *_: torch.tensor([[[1.0, 0.0]]])
            texts = ["1111111 1234567 1234567", "1111111 2222222", "1111111 2222222 3333333 4444444"]
            self.tokenizer = SimpleNamespace(
                encode=lambda _: torch.zeros(130000, dtype=torch.long), decode=lambda y: texts[y.item()], eos_id=0
            )

    def beam(lm, first, pos, limit):
        assert (pos, limit) == (130000, 128)
        joint = lm.model.transformer.h[0].attn.kv_cache.alpha_swap_policy == "p3_joint"
        return dict(token_ids=[2 if joint else 1], runner_up=dict(token_ids=[2]), forwards=2)

    monkeypatch.setattr(ev, "LogKVLM", Model)
    monkeypatch.setattr(trace, "_probe_model_paths", lambda ev, cfg, ckpt: (ckpt, "saved"))
    monkeypatch.setattr(trace, "ruler_samples", docs)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: None)
    monkeypatch.setitem(d22.DECODERS, "beam2", beam)
    monkeypatch.setattr(sys, "argv", argv)
    trace.main()

    rows = trace.read_jsonl(out)
    assert len(rows) == len({r["prompt_hash"] for r in rows}) == 64
    assert all(d19.fingerprint(r["prompt"]) == r["prompt_hash"] and r["tokens"] == 130000 for r in rows)
    assert all("matches_d19" not in r[a]["greedy"] for r in rows for a in d19.POLICIES)
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["excluded"] == 264 and summary["overlap"] == 0
    assert summary["seeds"] == dict(zip(d19.TASKS, (2301, 2302)))
    for task in d19.TASKS:
        s = summary[task]
        assert s["prompts"] == 32 and s["targets"] == 128
        assert s["P3_greedy"]["wrong_7digit"] == 64 and s["P3_greedy"]["repeats"] == 32
        assert "d19_mismatches" not in s["P3_greedy"]
        assert s["P3_beam2"]["hits_0_to_4"] == [0, 0, 32, 0, 0]
        assert s["D18_beam2"]["all_four"] == 1
        assert s["P3_beam2_to_D18_beam2"]["net"] == 64
        assert s["D18_greedy_to_D18_beam2"]["rescued"] == 96
        assert s["D18_greedy_to_D18_beam2"]["mean_decode_peak_delta_bytes"] is None
    assert summary["all"]["D18_beam2"]["hits"] == 256
