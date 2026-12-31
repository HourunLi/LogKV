import csv
import json

import numpy as np
import pytest
import torch
import yaml

import analyze_logkv_figure4 as fig4


def test_512k_plan_and_layer_selection(capsys, monkeypatch):
    pytest.importorskip("lm_eval")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    fig4.main(["--plan", "--documents", "2"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["length"] == 524288 and plan["prefills"] == 4
    assert plan["layers"] == list(range(36)) and plan["kv_groups"] == 8
    assert plan["overrides"]["block_size"] == 525312
    assert plan["overrides"]["rope_adjustments"]["factor"] == 16
    assert plan["trace_array_bytes"] == 845319168
    assert plan["arms"]["LogKV"]["log_kv_B_prime"] == 358
    assert plan["arms"]["Single"]["log_kv_B_prime"] == 8592
    fig4.main(["--plan", "--layers", "0,17,35", "--panel", "b"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["trace_array_bytes"] == 3 * 23481088 and plan["prefills"] == 1
    fig4.main(["--plan", "--panel", "a"])
    assert json.loads(capsys.readouterr().out)["trace_array_bytes"] == 0
    for value in ("-1", "1,1", "36"):
        with pytest.raises(ValueError, match="layers"):
            fig4.layer_indices(value, 36)


def test_two_documents_one_checkpoint_and_paired_cache_switch(tmp_path, monkeypatch):
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    import eval as ev
    from litgpt import Config, GPT

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    cfg = dict(
        name="tiny-figure4",
        block_size=192,
        n_layer=1,
        n_embd=64,
        n_head=2,
        n_query_groups=2,
        head_size=128,
        vocab_size=32,
        padding_multiple=1,
        rotary_percentage=1.0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        torch.save(GPT(Config(**cfg)).state_dict(), tmp_path / "lit_model.pth")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(cfg))
    vocab = ["<unk>", "<eos>", "."] + [f"x{i}" for i in range(29)]
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>").save_pretrained(tmp_path)
    books = tmp_path / "books.jsonl"
    docs = np.random.default_rng(27).choice(vocab[2:], size=(2, 200))
    books.write_text("".join(json.dumps({"text": " ".join(tokens)}) + "\n" for tokens in docs))

    # Exercise the real tokenizer, model, multi-chunk prefill and cache reset at small capacities.
    source, configs = fig4.settings("32k")
    for series, config in configs.items():
        config.update(
            config_overrides={"block_size": 192},
            eval_prefill_chunk=64,
            log_kv_B_prime=4 if series == "LogKV" else 16,
            log_kv_cluster_k_max=4 if series == "LogKV" else 1,
            log_kv_recent_size=8,
            log_kv_prefill_block=8,
            log_kv_semantic_flush_granularity=8,
            log_kv_alpha_exact_tokens=8,
            log_kv_alpha_span_max_tokens=4,
        )
    monkeypatch.setitem(fig4.LENGTHS, "32k", 192)
    monkeypatch.setattr(fig4, "settings", lambda _: (source, configs))
    loads = []
    load = ev._load_lit_model_checkpoint

    def counted_load(path, **kwargs):
        loads.append(path)
        return load(path, **kwargs)

    monkeypatch.setattr(ev, "_load_lit_model_checkpoint", counted_load)
    dest = tmp_path / "stats"
    args = [
        "--checkpoint",
        str(tmp_path),
        "--books",
        str(books),
        "--length",
        "32k",
        "--device",
        "cpu",
        "--documents",
        "2",
        "--output",
        str(dest),
    ]
    fig4.main(args)
    assert loads == [str(tmp_path)]
    report = json.loads((dest / "run.json").read_text())
    assert len(set(report["document_sha256"])) == 2
    rows = report["measurements"]
    assert [(r["series"], r["document"]) for r in rows] == [("LogKV", 0), ("LogKV", 1), ("Single", 0), ("Single", 1)]
    assert [r["trace_array_bytes"] > 0 for r in rows] == [True, True, False, False]
    assert [(r["cluster_k_max"], r["effective_B"]) for r in rows] == [(4, 4)] * 2 + [(1, 16)] * 2
    assert all(r["persistent_cache_bytes"] > 0 and r["peak_memory_allocated_bytes"] is None for r in rows)
    with (dest / "fig4a.csv").open() as f:
        assert any(int(row["matched"]) for row in csv.DictReader(f))
    with (dest / "fig4b.csv").open() as f:
        (point,) = csv.DictReader(f)
        assert int(point["groups"]) > 0 and point["documents"] == "2"
    with pytest.raises(SystemExit):
        fig4.main(args)
    # Turning membership tracing off must not affect the empirical span distribution.
    only_a = tmp_path / "only_a"
    fig4.main([*args[:-1], str(only_a), "--panel", "a"])
    assert (only_a / "fig4a.csv").read_bytes() == (dest / "fig4a.csv").read_bytes()
    assert not (only_a / "fig4b.csv").exists()
    only_b = tmp_path / "only_b"
    fig4.main([*args[:-1], str(only_b), "--panel", "b"])
    assert (only_b / "fig4b.csv").read_bytes() == (dest / "fig4b.csv").read_bytes()
    assert not (only_b / "fig4a.csv").exists()
    assert len(json.loads((only_b / "run.json").read_text())["measurements"]) == 2
