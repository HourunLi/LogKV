import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from unused import babilong_prefix as bp


IDS = {name: i for i, name in enumerate(bp.LOCATIONS)}


@pytest.mark.parametrize(
    "task, question, prefix",
    [
        ("babilong_qa1_32k", "Where is John?", " The most recent location of John is"),
        ("babilong_qa2_32k", "Where is the milk?", " The milk is in the"),
    ],
)
def test_only_prefix_added_and_one_forward(task, question, prefix):
    prompt = "examples\n\nstory\n" + question
    req = SimpleNamespace(task_name=task, doc_id=0, args=(prompt,), doc={"question": question, "target": "hallway"})
    tokens = torch.tensor([7, 8, 9])
    lm = Mock(device="cpu", max_length=4)
    lm.tokenizer.encode.return_value = tokens
    lm.tokenizer.decode.return_value = " hallway"
    lm._forward.return_value = torch.tensor([[[0, 0, 0, 7, 0, 0]]])
    row = bp.evaluate_one(lm, req, IDS)
    lm.tokenizer.encode.assert_called_once_with(prompt + prefix, device="cpu")
    lm._set_eval_cache.assert_called_once_with()
    lm._forward.assert_called_once_with(tokens, 0, 2)
    assert row["free_correct"] and row["gold_rank"] == 1
    assert row["prompt_hash"] != row["prefixed_prompt_hash"]
    for field in ("prefixed_prompt_hash", "gold", "doc_id", "input_tokens"):
        with pytest.raises(ValueError, match=field):
            bp.evaluate_one(lm, req, IDS, {**row, field: None})
    lm.max_length = 3
    with pytest.raises(ValueError, match="refusing to truncate"):
        bp.evaluate_one(lm, req, IDS)
    assert lm._forward.call_count == 1


def test_full_vocab_mass_and_ranking_are_separate():
    logits = torch.tensor([1, 2, 3, 4, 5, 6, 9]).log()
    result = bp.score(logits, IDS, "office")
    assert result["free_token_id"] == 6 and not result["free_correct"]
    assert result["p_location"] == pytest.approx(21 / 30)
    assert result["location_probs"]["office"] == pytest.approx(6 / 30)
    assert result["candidate_prediction"] == "office" and result["gold_rank"] == 1
    assert bp.score(logits, IDS, "kitchen")["gold_rank"] == 2


def test_ties_follow_greedy_token_id():
    result = bp.score(torch.zeros(6), dict(reversed(list(IDS.items()))), "bathroom")
    assert result["free_correct"] and result["gold_rank"] == 1


@pytest.mark.parametrize("encoding", [[1, 2], [1]])
def test_reject_split_or_shared_location_ids(encoding):
    with pytest.raises(ValueError, match="distinct single token"):
        bp.location_ids(SimpleNamespace(encode=lambda text: torch.tensor(encoding)))


def test_summary_requires_exactly_100_unique_samples_per_task():
    rows = [
        dict(task=task, doc_id=i, free_correct=i < 10, p_location=0.6, gold_rank=1 if i < cutoff else 3)
        for task, cutoff in zip(bp.TASKS, (30, 50))
        for i in range(100)
    ]
    summary = bp.summarize(rows)
    assert summary[bp.TASKS[0]]["candidate_acc"] == 0.3
    assert summary[bp.TASKS[1]]["candidate_acc"] == 0.5
    assert summary["overall"] == dict(
        n=200, free_acc=0.1, p_location=0.6, candidate_acc=0.4, mean_gold_rank=2.2, rank_counts=[80, 0, 120, 0, 0, 0]
    )
    for invalid in (rows[:-1], rows[:-1] + [rows[0]]):
        with pytest.raises(ValueError, match="Missing, duplicated"):
            bp.summarize(invalid)


def test_model_selection_and_separate_reports(tmp_path):
    base = tmp_path / "Qwen3-8B-Base"
    root = tmp_path / "qwen8b_dense_niah_base_eval"
    cfg = dict(checkpoint_dir=str(base), tokenizer_dir=str(base), output_path=str(root))
    ckpt, out = bp.diagnostic_paths(cfg, bp.BASE)
    assert ckpt == base and out == root / "diagnostics/babilong_prefix_32k"
    other, other_out = bp.diagnostic_paths(cfg, bp.POSTTRAINED)
    assert other == tmp_path / "Qwen3-8B"
    assert other_out == tmp_path / "qwen3_8b_posttrained_dense_eval/diagnostics/babilong_prefix_32k"


def test_reject_alias_to_base_weights(tmp_path, monkeypatch):
    for name in (bp.BASE, bp.POSTTRAINED):
        (tmp_path / name).mkdir()
    base = tmp_path / bp.BASE
    (base / "lit_model.pth").write_bytes(b"weights")
    (tmp_path / bp.POSTTRAINED / "lit_model.pth").symlink_to(base / "lit_model.pth")
    (tmp_path / bp.POSTTRAINED / "tokenizer.json").touch()
    config = tmp_path / "cfg.yaml"
    config.write_text(f"checkpoint_dir: {base}\ntokenizer_dir: {base}\noutput_path: {tmp_path}/out\n")
    monkeypatch.setattr(bp, "CONFIG", config)
    monkeypatch.setitem(sys.modules, "eval", SimpleNamespace(_checkpoint_file_for_loading=lambda p: p.resolve()))
    with pytest.raises(ValueError, match="same checkpoint"):
        bp.run("cpu", bp.POSTTRAINED)


def test_paired_results_distinguish_candidate_and_free_changes():
    before = [
        dict(task=task, doc_id=i, free_correct=i == 1, gold_rank=1, p_location=0.2)
        for task in bp.TASKS for i in range(2)
    ]
    after = [dict(r) for r in before]
    after[0].update(free_correct=True, p_location=0.6)
    after[3].update(free_correct=False, gold_rank=2)
    changes = bp.paired_summary(before, after)
    assert changes[bp.TASKS[0]]["free_acc"]["gained_ids"] == [0]
    assert changes[bp.TASKS[1]]["candidate_acc"]["lost_ids"] == [1]
    assert changes["overall"]["free_acc"] == dict(gained=1, lost=1, net=0)
    assert changes["overall"]["candidate_acc"] == dict(gained=0, lost=1, net=-1)
    assert changes["overall"]["p_location_delta"] == pytest.approx(0.1)
