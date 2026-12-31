import numpy as np
import pytest
import torch
import yaml


@torch.inference_mode()
def test_stages_match_logkvlm_across_chunks_and_documents(tmp_path, monkeypatch):
    pytest.importorskip("lm_eval")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    import eval as ev
    from analyze_logkv_figure4 import settings
    from litgpt import GPT, Config
    from litgpt.log_kv_figure4_stage import Figure4Stage
    from litgpt.log_kv_figure4_trace import snapshot

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    cfg = dict(
        name="tiny-figure4",
        block_size=96,
        n_layer=3,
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
        torch.save({"model": GPT(Config(**cfg)).state_dict()}, tmp_path / "weights.pth")
        docs = torch.randint(2, 32, (2, 96))
        docs[:, 2::7] = 2
    (tmp_path / "lit_model.pth").write_text("weights.pth")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(cfg))
    vocab = ["<unk>", "<eos>", "."] + [f"x{i}" for i in range(29)]
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(vocab)}, unk_token="<unk>"))
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>").save_pretrained(tmp_path)

    for series, config in settings("512k")[1].items():
        config.update(
            config_overrides={**config["config_overrides"], "block_size": 96},
            eval_prefill_chunk=32,
            log_kv_B_prime=4 if series == "LogKV" else 16,
            log_kv_cluster_k_max=4 if series == "LogKV" else 1,
            log_kv_recent_size=8,
            log_kv_prefill_block=8,
            log_kv_semantic_flush_granularity=8,
            log_kv_alpha_exact_tokens=8,
            log_kv_sink_tokens=2,
            log_kv_alpha_span_max_tokens=4,
        )
        ref = ev.LogKVLM(str(tmp_path), tokenizer_dir=str(tmp_path), device="cpu", **config)
        stages = [Figure4Stage(tmp_path, tmp_path, config, "cpu", a, b) for a, b in [(0, 1), (1, 3)]]
        blocks = [block for stage in stages for block in stage.model.transformer.h]
        assert [block.attn.block_idx for block in blocks] == [0, 1, 2]
        expected = []
        ref.model.transformer.h[-1].register_forward_hook(lambda module, inputs, output: expected.append(output))
        for ids in docs:
            for lm in [ref, *stages]:
                lm._set_eval_cache()
            stage_bytes = sum(s.cache_budget["persistent_cache_bytes"] for s in stages)
            assert stage_bytes == ref.cache_budget["persistent_cache_bytes"]
            ref._forward(ids, 0, len(ids) - 1)
            for offset in range(0, len(ids), 32):
                hidden = None
                for stage in stages:
                    hidden = stage.forward_chunk(ids[offset : offset + 32], offset, hidden)
                assert hidden.dtype == torch.bfloat16 and torch.equal(hidden, expected.pop(0))
            for block, original in zip(blocks, ref.model.transformer.h, strict=True):
                cache = block.attn.kv_cache
                assert cache.token_count == len(ids) and block.attn._log_kv_pending is None
                reference = original.attn.kv_cache
                assert cache.alpha_valid.any() and torch.equal(cache.alpha_valid, reference.alpha_valid)
                positions = cache.alpha_pos[cache.alpha_valid]
                assert {0, 1} <= set(positions.tolist())
                assert torch.equal(positions, reference.alpha_pos[cache.alpha_valid])
                for name in ("alpha_k_raw", "alpha_v"):
                    valid = cache.alpha_valid[:, None, :].expand(-1, cache.n_groups, -1)
                    assert torch.equal(getattr(cache, name)[valid], getattr(reference, name)[valid])
                for actual, target in zip(snapshot(cache), snapshot(reference), strict=True):
                    assert actual[0].sum() > 0
                    for x, y in zip(actual, target, strict=True):
                        np.testing.assert_array_equal(x, y)
