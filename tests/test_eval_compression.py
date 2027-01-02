"""Exercise cache byte reporting and eval request methods on CPU."""

import ast
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import litgpt.model as model_module
from litgpt.config import Config
from litgpt.generate.base import generate
from litgpt.model import GPT


def test_eval_fast_cli_is_opt_in_and_preserves_overrides():
    source = Path(__file__).resolve().parents[1] / "eval.py"
    tree = ast.parse(source.read_text())
    flags = next(node for node in tree.body if isinstance(node, ast.Assign)
                 and getattr(node.targets[0], "id", None) == "_LOGKV_EVAL_FAST_FLAGS")
    entry = compile(ast.Module(body=[flags, tree.body[-1]], type_ignores=[]), str(source), "exec")
    for enabled in (False, True):
        env = {"LOGKV_EVAL_FAST": "1", "LOGKV_DECODE_GQA": "0"} if enabled else {}
        scope = dict(__name__="__main__", os=SimpleNamespace(environ=env, getenv=env.get),
                     run_cli=lambda fn: fn(), main=lambda: None)
        exec(entry, scope)
        if not enabled:
            assert not env
        else:
            for flag in scope["_LOGKV_EVAL_FAST_FLAGS"]:
                assert env[flag] == ("0" if flag == "LOGKV_DECODE_GQA" else "1")
            assert "LOGKV_COMPACT_RECENT" not in env and "LOGKV_EVAL_TOKEN_HASH" not in env


class Tokenizer:
    bos_id = 1
    eos_id = None

    def encode(self, text, device="cpu", bos=False):
        return torch.tensor([int(token) for token in text.split()], device=device)

    def decode(self, tokens):
        return " ".join(str(token) for token in tokens.tolist())


@pytest.fixture(scope="module")
def wrapper_class():
    # Import just the real methods, avoiding eval.py's GPU/HF runtime setup.
    source = Path(__file__).resolve().parents[1] / "eval.py"
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "LogKVLM")
    names = {"_score_tokens", "_score_continuations", "loglikelihood", "_loglikelihood_shared",
             "generate_until", "loglikelihood_rolling", "_reset_eval_cache", "_warn_truncation",
             "_prefill_chunk", "_forward", "_forward_chunks", "_generate_chunked", "_score_dense_256k", "_set_eval_cache",
             "_cache_storage_bytes", "_report_cache_budget", "_group_peak_memory", "_request_shard", "_gather_requests"}
    cls.bases, cls.decorator_list = [], []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = dict(
        os=os, torch=torch, time=time, litgpt_generate=generate,
        _is_main=lambda: False,
        _eval_progress=lambda items, desc: items, _eval_verbose=lambda: False,
        _global_rank=lambda: 0, _world_size=lambda: 1, _local_rank=lambda: 0,
        _rank_label=lambda: "CPU",
        _request_sample_id=lambda req, **kwargs: kwargs["global_request_index"],
        LOG_KV_DIAG=SimpleNamespace(enabled=False),
    )
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {
        "_synchronize_inference_device", "_reset_inference_peak_memory", "_inference_peak_memory",
        "_score_continuation_logits", "_before_stop",
    }]
    exec(compile(ast.Module(body=helpers + [cls], type_ignores=[]), str(source), "exec"), scope)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield scope["LogKVLM"]
    torch.set_num_threads(old_threads)


def make_lm(wrapper_class, backend, block_size=32):
    torch.manual_seed(17)
    config = Config(block_size=block_size, n_layer=2, n_embd=16, n_head=2,
                    n_query_groups=1, padded_vocab_size=32)
    lm = wrapper_class()
    lm.model = GPT(config).eval()
    lm._device, lm.tokenizer = "cpu", Tokenizer()
    lm.log_kv_dense_mode, lm.swa_window_size = backend == "dense", None
    if lm.log_kv_dense_mode:
        lm.model.set_kv_cache(batch_size=1)
    else:
        lm.model.set_log_kv_cache(batch_size=1, B=2, recent_size=8, prefill_block=2,
                                 second_order_scale=0.)
    lm._set_eval_cache = lm._reset_eval_cache
    lm.all_gather_results = lambda items, tag: items
    lm.cache_budget, lm.ppl_metrics, lm.gen_metrics = {}, [], []
    lm._truncation_counts = {}
    lm.max_gen_toks = 3
    return lm


def assert_cache_reset(lm):
    for block in lm.model.transformer.h:
        cache = block.attn.kv_cache
        if lm.log_kv_dense_mode:
            assert not cache.k.any()
        else:
            assert cache.token_count == cache.recent_count == 0
            assert block.attn._log_kv_pending is None


@torch.no_grad()
@pytest.mark.parametrize("context_length", [0, 8, 34])
def test_shared_prefill_matches_each_choice_and_gathers_in_request_order(wrapper_class, monkeypatch, context_length):
    lm = make_lm(wrapper_class, "logkv")
    lm.eval_prefill_chunk = 8
    context_ids = [i % 31 + 1 for i in range(context_length)]
    first_context = " ".join(map(str, context_ids))
    kept_ids = context_ids[-31:] or [lm.tokenizer.bos_id]
    row = lm._forward(torch.tensor(kept_ids + [2]), 0, len(kept_ids) - 1)[0, 0]
    best = int(row.argmax())
    alternatives = [(best + i) % row.numel() for i in range(1, 4)]
    rows = [
        (first_context, str(alternatives[0])),
        ("10 11", "13"),
        (first_context, str(best)),
        ("19", "20"),
        (first_context, str(alternatives[1])),
        ("10 11", "14"),
        (first_context, "9 10"),
        (first_context, str(alternatives[2])),
    ]
    requests = [SimpleNamespace(args=row) for row in rows]
    lm._reset_eval_cache()
    monkeypatch.setenv("LOGKV_EVAL_SHARED_PREFILL", "0")
    baseline = lm.loglikelihood(requests)
    assert baseline[2][1] and not baseline[0][1]
    assert len(lm.ppl_metrics) == len(requests)

    monkeypatch.delenv("LOGKV_EVAL_SHARED_PREFILL")
    local_indices = ({0, 2, 4, 7}, {1, 5}, {3}, {6}, set())
    for rank, indices in enumerate(local_indices):
        lm._request_shard = lambda: (rank, len(local_indices))
        lm.ppl_metrics.clear()

        def gather(local, tag):
            assert tag == "loglikelihood"
            assert {i for i, _ in local} == indices
            remote = [(i, expected) for i, expected in enumerate(baseline) if i not in indices]
            return list(reversed(local)) + remote

        lm.all_gather_results = gather
        actual = lm.loglikelihood(requests)
        assert [score for score, _ in actual] == pytest.approx([score for score, _ in baseline], abs=1e-6)
        assert [greedy for _, greedy in actual] == [greedy for _, greedy in baseline]
        counts = sorted(record["scored_continuations"] for record in lm.ppl_metrics)
        assert counts == ([4], [2], [1], [1], [])[rank]
        assert_cache_reset(lm)


@pytest.mark.parametrize(("copy_pool_tokens", "policy"), [(0, "per_token"), (2, "per_token"), (2, "span")])
def test_skip_empty_shared_tier_matches_choice_scores(wrapper_class, monkeypatch, copy_pool_tokens, policy):
    from test_log_kv_copy_pool import make_model

    monkeypatch.setenv("LOGKV_EVAL_SHARED_PREFILL", "1")
    context = " ".join(str(i % 32) for i in range(94))
    requests = [SimpleNamespace(args=(context, str(i))) for i in range(32)]
    results = []
    for skip in (0, 1):
        monkeypatch.setenv("LOGKV_SKIP_EMPTY_SHARED_TIER", str(skip))
        lm = make_lm(wrapper_class, "logkv", block_size=96)
        lm.model = make_model("cpu", copy_pool_tokens, policy)
        lm.eval_prefill_chunk = 32
        cache = lm.model.transformer.h[0].attn.kv_cache
        states = []

        def snapshot(_model, _args, _output):
            states.append({name: tensor.clone() for name, tensor in cache.named_buffers()})

        with lm.model.register_forward_hook(snapshot):
            scores, greedy = zip(*lm.loglikelihood(requests))
        assert len(states) == 3
        assert states[-1]["tier_cluster"].ge(0).any()
        assert sum(greedy) == 1
        assert lm.ppl_metrics[0]["scored_continuations"] == len(requests)
        assert_cache_reset(lm)
        assert not cache._shared_tier_started
        assert not cache._copy_spans
        results.append((scores, greedy, states))

    baseline, optimized = results
    assert optimized[0] == pytest.approx(baseline[0], abs=2e-6, rel=0)
    assert optimized[1] == baseline[1]
    torch.testing.assert_close(optimized[2], baseline[2], rtol=0, atol=0)


@torch.no_grad()
@pytest.mark.parametrize("backend", ["dense", "logkv"])
def test_cache_compression_uses_allocated_bytes_and_full_window(wrapper_class, backend):
    lm = make_lm(wrapper_class, backend, block_size=128)
    lm.model = lm.model.bfloat16()
    lm._report_cache_budget()

    dense = make_lm(wrapper_class, "dense", block_size=128)
    dense.model = dense.model.bfloat16()
    budget = lm.cache_budget.copy()
    actual_bytes = lm._cache_storage_bytes()
    reference_bytes = dense._cache_storage_bytes()
    assert (actual_bytes == reference_bytes) == (backend == "dense")
    assert budget["persistent_cache_bytes"] == actual_bytes
    assert budget["dense_persistent_cache_bytes"] == reference_bytes
    assert budget["dense_reference_window_tokens"] == 128
    assert budget["kv_byte_retention_ratio"] == actual_bytes / reference_bytes
    assert budget["kv_byte_saving_ratio"] == 1 - actual_bytes / reference_bytes
    assert budget["kv_byte_compression_factor"] == reference_bytes / actual_bytes
    lm._score_tokens([1, 2], [3, 4])
    assert lm.cache_budget == budget


@torch.no_grad()
@pytest.mark.parametrize("backend,seq_len", [("dense", 5), ("logkv", 5), ("logkv", 28)])
def test_scoring_preserves_score_and_resets_cache(wrapper_class, backend, seq_len):
    lm = make_lm(wrapper_class, backend)
    tokens = torch.arange(1, seq_len + 1).unsqueeze(0)
    logits = lm.model(tokens, input_pos=torch.arange(seq_len))
    expected_logits = logits[0, 1:-1].float()
    targets = tokens[0, 2:]
    expected_score = expected_logits.log_softmax(-1).gather(-1, targets[:, None]).sum().item()
    expected_greedy = bool((expected_logits.argmax(-1) == targets).all())

    score, greedy = lm._score_tokens(tokens[0, :2].tolist(), targets.tolist())

    assert score == pytest.approx(expected_score, abs=1e-5)
    assert greedy == expected_greedy
    speed, = lm.ppl_metrics
    assert speed["request_type"] == "loglikelihood"
    assert speed["total_seq_len"] == seq_len
    assert speed["forward_time_s"] > 0
    assert speed["forward_tokens_per_sec"] == pytest.approx(seq_len / speed["forward_time_s"])
    assert_cache_reset(lm)


@torch.no_grad()
def test_generation_hashes_truncated_prompt_and_all_tokens_before_text_stop(wrapper_class, monkeypatch):
    monkeypatch.delenv("LOGKV_EVAL_TOKEN_HASH", raising=False)
    lm = make_lm(wrapper_class, "dense", block_size=6)
    lm.model.lm_head.weight.zero_()
    request = SimpleNamespace(args=("1 2 3 4", {"max_gen_toks": 3, "until": ["0"]}))
    assert lm.generate_until([request]) == [""]
    assert "prompt_token_sha256" not in lm.gen_metrics[-1]
    assert "generated_token_sha256" not in lm.gen_metrics[-1]

    monkeypatch.setenv("LOGKV_EVAL_TOKEN_HASH", "1")
    for eos_id, count in [(0, 1), (None, 3)]:
        lm.tokenizer.eos_id = eos_id
        assert lm.generate_until([request]) == [""]
        row = json.loads(json.dumps(lm.gen_metrics[-1]))
        assert row["prompt_token_sha256"] == hashlib.sha256(struct.pack("<3q", 2, 3, 4)).hexdigest()
        assert row["generated_token_sha256"] == hashlib.sha256(struct.pack("<q", 0) * count).hexdigest()


@torch.no_grad()
@pytest.mark.parametrize("chunk", ["0", "2"])
@pytest.mark.parametrize("backend", ["dense", "logkv"])
@pytest.mark.parametrize("eos_id,generated_count", [(0, 1), (None, 3)])
def test_generation_preserves_output_and_counts_decode_tokens(wrapper_class, monkeypatch, chunk, backend, eos_id, generated_count):
    monkeypatch.setenv("LOGKV_EVAL_PREFILL_CHUNK", chunk)
    lm = make_lm(wrapper_class, backend)
    lm.model.lm_head.weight.zero_()  # Greedy generation deterministically returns token 0.
    lm.tokenizer.eos_id = eos_id
    prompt = torch.tensor([1, 2, 3])
    expected = generate(lm.model, prompt, max_returned_tokens=6,
                        temperature=0., top_p=0., eos_id=eos_id)
    request = SimpleNamespace(args=("1 2 3", {"max_gen_toks": 3}))

    result = lm.generate_until([request])

    assert result == [lm.tokenizer.decode(expected[3:])]
    speed, = lm.gen_metrics
    assert speed["generated_tokens"] == generated_count
    assert speed["decode_tokens"] == generated_count - 1
    assert speed["total_time_s"] == pytest.approx(speed["prefill_time_s"] + speed["decode_time_s"])
    assert speed["ttft_ms"] > 0
    assert speed["peak_memory_allocated_bytes"] is None
    if generated_count == 1:
        assert speed["decode_time_s"] == 0
        assert speed["decode_tokens_per_sec"] is speed["decode_ms_per_token"] is None
    else:
        assert speed["decode_tokens_per_sec"] == pytest.approx((generated_count - 1) / speed["decode_time_s"])
    assert_cache_reset(lm)


def test_rolling_reports_each_window_with_rolling_request_type(wrapper_class):
    lm = make_lm(wrapper_class, "dense", block_size=8)
    request = SimpleNamespace(args=(" ".join(str(token) for token in range(2, 21)),))

    score, = lm.loglikelihood_rolling([request])

    assert math.isfinite(score)
    assert [record["total_seq_len"] for record in lm.ppl_metrics] == [8, 8, 6]
    assert all(record["request_type"] == "loglikelihood_rolling" for record in lm.ppl_metrics)
    assert_cache_reset(lm)


@torch.no_grad()
def test_dense_256k_streaming_preserves_full_attention_and_scores(wrapper_class, monkeypatch):
    lm = make_lm(wrapper_class, "dense")
    lm.model = GPT(Config(block_size=32, n_layer=2, n_embd=32, n_head=4, n_query_groups=2,
                          padded_vocab_size=32)).eval()
    lm.model.set_kv_cache(batch_size=1)
    context = list(range(1, 12))
    continuation = list(range(12, 25))
    request = SimpleNamespace(args=(" ".join(map(str, context)), {"max_gen_toks": 3}))
    expected_score, expected_greedy = lm._score_tokens(context, continuation)
    expected_generation = lm.generate_until([request])

    lm._dense_256k_eval = True
    lm._eval_cache_ready = False
    del lm._set_eval_cache  # Exercise the actual dense eval cache setup.
    assert lm._prefill_chunk() == 2048
    lm._prefill_chunk = lambda: 5  # Use a tiny chunk to exercise multiple calls on CPU.
    original_attention = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append((q.size(2), k.size(2)))
        assert kwargs.get("enable_gqa") and q.size(1) == 4 and k.size(1) == v.size(1) == 2
        return original_attention(q, k, v, **kwargs)

    functional = SimpleNamespace(**vars(torch.nn.functional))
    functional.scaled_dot_product_attention = attention
    monkeypatch.setattr(model_module, "F", functional)
    score, greedy = lm._score_tokens(context, continuation)
    assert score == pytest.approx(expected_score, abs=1e-5)
    assert greedy == expected_greedy
    assert lm.generate_until([request]) == expected_generation
    assert (5, 20) in calls and (1, 12) in calls
    assert max(query for query, _ in calls) == 5
    assert lm.cache_budget["kv_byte_retention_ratio"] == 1
    assert_cache_reset(lm)


def test_speed_summary_weights_tokens_by_time_and_handles_empty_decode():
    source = Path(__file__).resolve().parents[1] / "eval.py"
    helper = next(node for node in ast.parse(source.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name == "summarize_inference_metrics")
    scope = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), "exec"), scope)
    summarize = scope["summarize_inference_metrics"]
    memory = dict(peak_memory_allocated_bytes=None, peak_memory_reserved_bytes=None)
    rows = [
        dict(prompt_len=100, generated_tokens=1, decode_tokens=0,
             prefill_time_s=1., decode_time_s=0., total_time_s=1., **memory),
        dict(prompt_len=900, generated_tokens=11, decode_tokens=10,
             prefill_time_s=3., decode_time_s=2., total_time_s=5., **memory),
    ]
    summary = summarize(rows, [dict(total_seq_len=40, forward_time_s=2., **memory)])
    gen = summary["generation"]
    assert gen["prefill_tokens_per_sec"] == 250  # Not mean(100, 300).
    assert gen["decode_tokens_per_sec"] == 5
    assert gen["gen_tokens_per_sec"] == 2
    assert gen["decode_ms_per_token"] == 200
    assert gen["avg_ttft_ms"] == 2000
    assert summary["scoring"]["forward_tokens_per_sec"] == 20
    assert summarize(rows[:1], [])["generation"]["decode_tokens_per_sec"] is None
    assert summarize([], [])["generation"]["prefill_tokens_per_sec"] is None
    assert summarize([], [])["scoring"]["requests"] == 0


@pytest.mark.parametrize("eos_id,expected_count", [(0, 1), (None, 3)])
@pytest.mark.parametrize("chunked", [False, True])
def test_generation_timing_has_exact_stage_boundaries(wrapper_class, monkeypatch, eos_id, expected_count, chunked):
    import litgpt.generate.base as generation

    clock = [10.]

    def next_token(model, input_pos, x, **kwargs):
        clock[0] += 4. if x.numel() > 1 else 2.
        return torch.tensor([0])

    monkeypatch.setattr(generation, "next_token", next_token)
    monkeypatch.setattr(generation.time, "perf_counter", lambda: clock[0])
    model = SimpleNamespace(max_seq_length=8, modules=lambda: [])
    timing = {"old": "discarded"}
    if chunked:
        lm = wrapper_class()
        lm._device, lm.tokenizer = "cpu", SimpleNamespace(eos_id=eos_id)
        lm._forward = lambda tokens, *args: next_token(None, None, tokens)
        lm.model = lambda tokens, **kwargs: next_token(None, None, tokens)
        monkeypatch.setattr(generation, "sample", lambda *args, **kwargs: torch.tensor([0]))
        out = lm._generate_chunked(torch.tensor([1, 2]), 5, 0., None, 0., timing=timing)
    else:
        out = generation.generate(model, torch.tensor([1, 2]), 5, eos_id=eos_id, timing=timing)
    assert out.tolist() == [1, 2] + [0] * expected_count
    assert timing == dict(prefill_time_s=4., decode_time_s=2. * (expected_count - 1),
                          total_time_s=4. + 2. * (expected_count - 1),
                          generated_tokens=expected_count, decode_tokens=expected_count - 1)


@torch.no_grad()
@pytest.mark.parametrize("request_type", ["loglikelihood", "generate_until"])
def test_long_inputs_enter_the_logkv_cache_in_chunks_with_the_same_result(wrapper_class, monkeypatch, request_type):
    """A long input is prefilled in chunks (LOGKV_EVAL_PREFILL_CHUNK; one forward of 256K tokens overflows an 80 GB
    card): the cache streams, so scores and generated tokens equal one forward's while it compresses."""
    results = []
    for chunk in ("0", "5"):
        monkeypatch.setenv("LOGKV_EVAL_PREFILL_CHUNK", chunk)
        lm = make_lm(wrapper_class, "logkv")
        if request_type == "loglikelihood":
            tokens = torch.arange(1, 29) % 31 + 1
            results.append(lm._score_tokens(tokens[:20].tolist(), tokens[20:].tolist()))
        else:
            lm.tokenizer.eos_id = None
            prompt = " ".join(str(t % 31 + 1) for t in range(2, 27))
            results.append(lm.generate_until([SimpleNamespace(args=(prompt, {"max_gen_toks": 3}))]))
        metrics = lm.ppl_metrics if request_type == "loglikelihood" else lm.gen_metrics
        record, = metrics
        results.append(record["total_seq_len"] if request_type == "loglikelihood"
                       else record["prompt_len"] + record["decode_tokens"])
    assert results[0] == pytest.approx(results[2], abs=5e-6) and results[1] == results[3]
    monkeypatch.setenv("LOGKV_EVAL_PREFILL_CHUNK", "5")
    lm = make_lm(wrapper_class, "dense")
    assert lm._prefill_chunk() == 0  # dense keeps one forward


def test_logkv_prefill_defaults_to_one_forward_and_prefers_config_over_environment(wrapper_class, monkeypatch):
    monkeypatch.delenv("LOGKV_EVAL_PREFILL_CHUNK", raising=False)
    lm = wrapper_class()
    assert lm._prefill_chunk() == 0
    lm.ulysses = object()
    assert lm._prefill_chunk() == 0
    lm.eval_prefill_chunk = 32768
    assert lm._prefill_chunk() == 32768
    lm.eval_prefill_chunk = 0
    assert lm._prefill_chunk() == 0
    monkeypatch.setenv("LOGKV_EVAL_PREFILL_CHUNK", "2048")
    assert lm._prefill_chunk() == 0
    lm.eval_prefill_chunk = None
    assert lm._prefill_chunk() == 2048
