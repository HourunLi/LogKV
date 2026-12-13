import json
import math
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing
from torch.nn.attention.bias import causal_lower_right

from litgpt.config import Config
from litgpt.log_kv_checkpoint import enable_logkv_checkpoint_replay
from litgpt.log_kv_cache import log_kv_chunk_attention
from litgpt.log_kv_copy_pool import commit_candidates, gather_candidate_kv
from litgpt.log_kv_int8 import copy_pool_ladder_width, read_exact_attention
from litgpt.log_kv_pack import pack_mid_kv
from litgpt.log_kv_shared import _tier
from litgpt.model import Block, GPT
from test_beta_log_kv import entry_block


def make_model(device, slots, policy="per_token", dtype=torch.float32, *,
               block_size=96, B=128, B_prime=16):
    config = Config(block_size=block_size, n_layer=1, n_embd=256, n_head=2, n_query_groups=2, padded_vocab_size=32)
    model = GPT(config).to(device).eval()
    model.set_log_kv_cache(
        1, device=device, dtype=dtype, B=B, B_prime=B_prime, recent_size=8, prefill_block=8, second_order_scale=0.,
        semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
        semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
        gamma_level_slack=0, budget_mode="direct_int8", storage_bits=8, shared_tier=True, semantic_replay_updates=True,
        copy_pool_tokens=slots, copy_pool_policy=policy,
    )
    return model


def allocated_bytes(cache):
    storages = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                for name, x in cache.named_buffers() if name not in ("cos_cache", "sin_cache")}
    return sum(storages.values())


def test_copy_pool_uses_the_zero_pool_persistent_byte_budget():
    caches = [make_model("cpu", slots).transformer.h[0].attn.kv_cache for slots in (0, 2)]
    baseline, copy = caches
    assert copy.B_prime < baseline.B_prime
    assert allocated_bytes(copy) <= allocated_bytes(baseline)
    assert copy.pool_offsets.tolist() == [0, 2, 4]
    # A narrower width can add a level. The Ulysses 32K geometry uses three.
    assert copy_pool_ladder_width(33792 - 2048, 12, 740, 8, 1, 256) == 733
    assert copy_pool_ladder_width(33792 - 2048, 12, 740, 8, 1, 1024) == 712
    with pytest.raises(ValueError, match="does not fit"):
        make_model("cpu", 1024)


def test_copy_pool_matches_the_simulated_training_byte_budget():
    caches = []
    for slots in (0, 2):
        model = GPT(Config(block_size=96, n_layer=1, n_embd=256, n_head=2, n_query_groups=2, padded_vocab_size=32))
        model.enable_log_kv_training(
            1, dtype=torch.bfloat16, B=128, B_prime=16, recent_size=8, train_block=8, second_order_scale=0.,
            semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
            semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
            gamma_level_slack=0, budget_mode="direct", storage_bits=8, shared_tier=True,
            copy_pool_tokens=slots, allocate_second_order=False, semantic_replay_updates=True,
        )
        caches.append(model.transformer.h[0].attn.kv_cache)
    baseline, copy = caches
    assert copy.alpha_k_raw.dtype == torch.bfloat16
    assert allocated_bytes(copy) <= allocated_bytes(baseline)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
@torch.no_grad()
def test_copy_pool_is_read_once_and_keeps_summary_mass(device):
    cache = make_model(device, 2).transformer.h[0].attn.kv_cache
    cache._count_tokens(8)
    cache.level_w[:, :, 0, -1, 0] = 2
    cache.level_v[:, :, 0, -1, 0] = 2
    cache.level_v_scale[:, :, 0, -1, 0] = 1
    cache._shared_tier_started = True  # This fixture seeds the shared tier directly.
    k = torch.zeros((1, 128), device=device)
    k[0, 0] = 1
    v = torch.full_like(k, 8)
    slot, pos = (torch.tensor([i], device=device) for i in (1, 5))
    score = torch.tensor([0.75], device=device)
    with pytest.raises(ValueError, match="committed positions"):
        cache.write_copy_pool(0, slot, pos + 3, k, v, score)
    cache.write_copy_pool(0, slot, pos, k, v, score)
    keys, values, valid = read_exact_attention(cache, 2)
    assert valid.tolist() == [[[False, True], [False, False]]]
    torch.testing.assert_close(keys[0, 0, 1], k[0], atol=0.004, rtol=0)
    assert cache.copy_pool_scores[0, 1] == 0.75
    assert cache.total_tokens_covered == 8
    assert cache.level_w.sum() == 4

    current = torch.zeros((1, 2, 1, 128), device=device)
    plan = cache._semantic_attention_plan()
    packed = pack_mid_kv(cache, plan, current, current, 136, backend="torch")
    pooled = plan[0].size(-1)
    torch.testing.assert_close(packed[0][..., pooled:pooled + 2, :128], keys)
    assert packed[0][0, 0, pooled + 1, 128] == 0
    assert packed[0][0, 1, pooled + 1, 128] == -10000
    q = current.clone()
    q[..., 0] = 1
    cache.semantic_pack_backend = "torch"
    result = log_kv_chunk_attention(cache, q, current, current, 1., second_order_scale=0.)
    weight = keys[0, 0, 1, 0].exp()
    torch.testing.assert_close(result[0, 0, 0], (4 + weight * values[0, 0, 1]) / (3 + weight))
    torch.testing.assert_close(result[0, 1, 0], torch.full_like(v[0], 4 / 3))
    if device == "cuda":
        pytest.importorskip("triton")
        fast = pack_mid_kv(cache, plan, current, current, 136, backend="triton")
        for actual, expected in zip(fast, packed):
            torch.testing.assert_close(actual, expected)
        cache.semantic_pack_backend = "triton"
        fused = log_kv_chunk_attention(cache, q, current, current, 1., second_order_scale=0.)
        torch.testing.assert_close(fused, result, rtol=0.008, atol=1e-4)

    cache._mid_decode_state = object()
    cache.write_copy_pool(0, slot, pos + 1, -k, -v, score)
    assert cache._mid_decode_state is None
    assert cache.alpha_pos[0, 1] == 6
    cache.reset_parameters()
    assert cache.alpha_count == 0
    assert not cache.alpha_valid.any()
    assert cache.copy_pool_scores.isneginf().all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
@torch.no_grad()
def test_copy_logit_bias_in_prefill_and_decode(device):
    cache = make_model(device, 2).transformer.h[0].attn.kv_cache
    cache._count_tokens(8)
    top = (slice(None), slice(None), 0, -1, 0)
    cache.level_w[top] = 2
    cache.level_v[top] = 2
    cache.level_v_scale[top] = 1
    cache._shared_tier_started = True
    cache.recent_count = 1
    cache.recent_v[:, :, 0] = 4
    key = torch.zeros((1, 128), device=device)
    key[0, 0] = 1
    slot, pos = (torch.tensor([i], device=device) for i in (1, 5))
    cache.write_copy_pool(0, slot, pos, key, torch.full_like(key, 8), torch.ones_like(key[:, 0]))
    plan = cache._semantic_attention_plan()
    copies = plan[0].size(-1)
    keys, values, _ = read_exact_attention(cache, 2)
    scale = 0.125
    if device == "cuda":
        pytest.importorskip("triton")
        from litgpt.log_kv_int8_attention import attention as fused_decode

    for length in (8, 1):
        current = torch.zeros((1, 2, length, 128), device=device)
        current_v = torch.full_like(current, 3)
        q = current.clone()
        q[..., 0] = 1
        packed_q = torch.nn.functional.pad(q, (0, 8))
        packed_q[..., 128] = 1 / scale
        visible = torch.arange(1, length + 1, device=device)
        cache.copy_pool_logit_bias = 0.0
        baseline_k, baseline_v = pack_mid_kv(cache, plan, current, current_v, 136, backend="torch")
        for alpha in (1.0, 0.5, 0.25):
            cache.copy_pool_logit_bias = math.log(alpha)
            expected_k = baseline_k.clone()
            expected_k[0, 0, copies + 1, 128] = math.log(alpha)
            mass = alpha * (keys[0, 0, 1, 0] * scale).exp()
            expected = (8 + 3 * visible[:, None] + mass * values[0, 0, 1]) / (3 + visible[:, None] + mass)
            backends = ("torch", "triton") if device == "cuda" else ("torch",)
            for backend in backends:
                packed_k, packed_v = pack_mid_kv(cache, plan, current, current_v, 136, backend=backend)
                torch.testing.assert_close(packed_k, expected_k)
                torch.testing.assert_close(packed_v, baseline_v)
                out = torch.nn.functional.scaled_dot_product_attention(
                    packed_q, packed_k, packed_v, scale=scale,
                    attn_mask=causal_lower_right(length, packed_k.size(2)),
                )
                torch.testing.assert_close(out[0, 0, :, :128], expected)

            cache.semantic_pack_backend = "torch"
            result = log_kv_chunk_attention(cache, q, current, current_v, scale, second_order_scale=0.)
            torch.testing.assert_close(result[0, 0], expected)
            torch.testing.assert_close(result[0, 1, :, 0], (8 + 3 * visible) / (3 + visible))
            if device == "cuda" and length == 1:
                actual = fused_decode(cache, q, current, current_v, scale, causal=True)
                torch.testing.assert_close(actual, result, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_live_shared_tier_admits_singletons_before_repeated_overwrite(device):
    cache = make_model(device, 2).transformer.h[0].attn.kv_cache
    cap = cache.K_max * cache.B
    lane = (0, 0, 0)
    block = list(entry_block([0., 100.] + [0.] * cap, [1.] * (cap + 2), device=device))
    block[0], block[1] = (x.repeat(1, 16) for x in block[:2])
    cache._copy_candidates = {}
    if device == "cuda":
        from litgpt.log_kv_updates_triton import shared_tier_batch

        steps = torch.empty((cap + 2, 2), dtype=torch.int32, device=device)
        shared_tier_batch(cache, [([lane], [cap + 2], block, steps, False)])
        assert steps[cap:, 0].min() >= 0
    else:
        _tier(cache, lane, block, [], None)
    commit_candidates(cache)
    cache._copy_candidates = None
    assert sorted(cache.alpha_pos[cache.alpha_valid].tolist()) == [0, 1]
    _, values, valid = read_exact_attention(cache, 2)
    assert valid.tolist() == [[[True, True], [False, False]]]
    torch.testing.assert_close(values[0, 0, :, 0].sort().values, torch.tensor([0., 100.], device=device),
                               rtol=0.009, atol=0)
    assert cache.level_w.sum() == cap + 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
@torch.no_grad()
def test_recenter_tracks_tier_migration_and_eviction_in_attention(device):
    from litgpt.log_kv_recenter import CopyPoolRecenter

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    cache = make_model(device, 2, dtype=dtype).transformer.h[0].attn.kv_cache
    if device == "cuda":
        pytest.importorskip("triton")
        from litgpt.log_kv_updates_triton import shared_tier_batch

    budget = allocated_bytes(cache)
    state = cache._copy_recenter = CopyPoolRecenter(cache)
    cache.alpha_pos = cache.alpha_pos.to(torch.int32)
    assert allocated_bytes(cache) + state.owner_lo.nbytes == budget
    cache._copy_recenter_compare = True
    cache.semantic_pack_backend = "torch"

    def flush(positions, values, masses):
        def route():
            block = list(entry_block(values, masses, device=device))
            block[0], block[1] = (block[1].repeat(1, 16) * scale for scale in (0.25, 1.0))
            pos = torch.tensor(positions, device=device)
            block[8:12] = (pos, pos + block[2].long() - 1, pos * block[2].long(), pos)
            if device == "cuda":
                steps = torch.empty((len(pos), 2), dtype=torch.int32, device=device)
                shared_tier_batch(cache, [([(0, 0, 0)], [len(pos)], block, steps, False)])
            else:
                _tier(cache, (0, 0, 0), block, [], None)

        with patch.object(cache, "_route_and_flush_batch", route):
            cache._flush_with_copy_candidates()

    def copies():
        live = cache.alpha_valid
        return dict(zip(cache.alpha_pos[live].tolist(), state.owner_lo[live].tolist()))

    def check_read(owner, expected_w, phase):
        from litgpt.log_kv_int8 import decode

        state.phase = phase
        plan = cache._semantic_attention_plan()
        indices, _, _, valid = plan
        row = ((cache.level_p_lo.flatten(2).gather(2, indices)[0, 0] == owner) & valid[0, 0]).nonzero().item()
        stored = indices[0, 0, row].item()
        mass = cache.level_w.flatten(2)[0, 0, stored].item()
        remove = (state.owner_lo == owner) & cache.alpha_valid
        inputs = torch.zeros((1, 2, 8 if phase == "prefill" else 1, 128), device=device, dtype=dtype)
        outputs = []
        for codes, scales, exact, exact_scale in (
                (cache.level_k, cache.level_k_scale, cache.alpha_k_raw, cache.alpha_k_raw_scale),
                (cache.level_v, cache.level_v_scale, cache.alpha_v, cache.alpha_v_scale)):
            summary = decode(codes.flatten(2, 4)[0, 0, stored], scales.flatten(2, 4)[0, 0, stored], torch.float32)
            summed = decode(exact[remove], exact_scale[remove], torch.float32).sum(0)
            outputs.append(((mass * summary - summed) / expected_w) if expected_w else torch.zeros_like(summary))
        packed_k, packed_v = pack_mid_kv(cache, plan, inputs, inputs, 136, backend="torch")
        torch.testing.assert_close(packed_k[0, 0, row, :128], outputs[0].to(dtype))
        torch.testing.assert_close(packed_v[0, 0, row, :128], outputs[1].to(dtype))
        expected_bias = torch.tensor(math.log(expected_w) if expected_w else -10000, dtype=dtype)
        assert packed_k[0, 0, row, 128].item() == pytest.approx(expected_bias.item())
        # Compare the public attention call to the corrected slots and mask.
        scale = 0.125
        q = torch.full_like(inputs, 0.03)
        packed_q = torch.nn.functional.pad(q, (0, 8))
        packed_q[..., 128] = 1 / scale
        expected = torch.nn.functional.scaled_dot_product_attention(
            packed_q, packed_k, packed_v, scale=scale,
            attn_mask=causal_lower_right(q.size(2), packed_k.size(2)),
        )[..., :128]
        actual = log_kv_chunk_attention(cache, q, inputs, inputs, scale, second_order_scale=0., reuse_prefix=True)
        torch.testing.assert_close(actual, expected)
        assert cache.level_w.flatten(2)[0, 0, stored] == mass

    cap = cache.K_max * cache.B
    flush([20, 30, *range(40, 40 + 4 * (cap - 2), 4), 10],
          [0., 8., *([0.] * (cap - 2)), 4.], [1, 1, *([4] * (cap - 2)), 1])
    assert copies() == {20: 20, 30: 20}
    check_read(20, 0, "prefill")
    cache.copy_pool_scores[cache.alpha_valid] = 100
    flush([5], [16.], [1])
    assert copies() == {20: 10, 30: 10}
    assert state.stats["migrated_copies"] == 2
    check_read(10, 1, "decode")

    cache.copy_pool_scores[cache.alpha_valid] = -1
    flush([4], [24.], [1])
    assert 5 in copies() and len({20, 30} & copies().keys()) == 1
    check_read(5, 2, "decode")  # One evicted token contributes to the residual again.
    cache.copy_pool_scores[cache.alpha_valid & (cache.alpha_pos != 5)] = -1
    cache.copy_pool_scores[cache.alpha_pos == 5] = 100
    flush([3], [32.], [1])
    assert copies() == {4: 4, 5: 4}
    assert state.stats["evicted_copies"] == 2
    check_read(4, 3, "decode")
    assert state.stats["prefill_reads"] >= 2 and state.stats["decode_reads"] >= 2
    cache.reset_parameters()
    assert not copies() and (state.owner_lo == -1).all()


@torch.no_grad()
def test_recenter_reads_live_beta_copies_in_actual_prefill_and_decode():
    from unused.niah_recenter import recenter_probe

    torch.manual_seed(3)
    model = make_model("cpu", 2)
    cache = model.transformer.h[0].attn.kv_cache
    tokens = torch.randint(32, (1, 73))
    # This sequence creates live Beta copies before the shared tier saturates.
    def request(enabled):
        model.reset_log_kv_cache()
        with recenter_probe(model, [cache], 72, enabled=enabled) as stats:
            prefill = model(tokens[:, :72], input_pos=torch.arange(72))
            decode = model(tokens[:, 72:], input_pos=torch.tensor([72]))
        return prefill, decode, stats

    baseline_prefill, baseline_decode, _ = request(False)
    prefill, decode, stats = request(True)
    assert stats["prefill_reads"] > 0 and stats["decode_reads"] > 0
    assert not torch.equal(prefill, baseline_prefill)
    assert not torch.equal(decode, baseline_decode)
    assert cache.alpha_pos.dtype == torch.int64 and cache._copy_recenter is None
    assert not cache._copy_recenter_compare and cache.semantic_pack_backend == "auto"


@torch.no_grad()
def test_pool_replay_matches_native_prefill_commits(tmp_path):
    from unused.niah_pool_replay import pool_replay_probe, summarize
    from unused.niah_recenter import recenter_probe

    torch.manual_seed(3)
    model = make_model("cpu", 2)
    cache = model.transformer.h[0].attn.kv_cache
    tokens = torch.randint(32, (1, 73))
    evidence = {"key": {"positions": [2]}, "value": {"positions": [3]}}
    trace_path = tmp_path / "fixture.npz"
    with recenter_probe(model, [cache], 72, enabled=False):
        baseline = model(tokens[:, :72], input_pos=torch.arange(72))
    model.reset_log_kv_cache()
    with recenter_probe(model, [cache], 72, enabled=False):
        with pool_replay_probe(model, tokens[0, :72].tolist(), evidence, "fixture", trace_path=trace_path) as report:
            prefill = model(tokens[:, :72], input_pos=torch.arange(72))
            model(tokens[:, 72:], input_pos=torch.tensor([72]))
    assert torch.equal(baseline, prefill)
    assert report["stats"]["flushes"] == 8
    assert report["stats"]["checked_layer_groups"] == 16
    assert report["stats"]["candidates"] > 0
    assert report["layer_groups"] == 2
    run = tmp_path / "recenter.jsonl"
    sample = dict(kind="sample", index=0, prompt_hash="fixture", pool_trace=trace_path.name)
    records = [dict(kind="budget", copy_pool_tokens_per_group=2, copy_pool_seed=0),
               sample, dict(kind="summary", samples=1)]
    run.write_text("\n".join(map(json.dumps, records)))
    command = [sys.executable, "-m", "unused.niah_pool_replay", str(run)]
    replayed = json.loads(subprocess.check_output(command, text=True))
    assert replayed == dict(samples=1, **summarize([dict(sample, pool_replay=report)]))
    rescored = json.loads(subprocess.check_output(command + ["--tau", "100", "--reuse-ngram", "3"], text=True))
    assert (rescored["tau_tokens"], rescored["reuse_ngram"]) == (100, 3)
    assert rescored["exact"]["A"] == replayed["exact"]["A"]


def test_pool_replay_refresh_is_causal_and_cannot_restore_evicted_copies():
    import numpy as np

    from unused.niah_pool_replay import replay

    ids = [10, 11, 12, 13, 10, 11]

    def flush(time, candidates, scores, native):
        return time, [(np.array(candidates), np.array(scores, dtype=np.float32), np.array(native))]

    initial = flush(2, [1], [1.00002], [1])
    before_repeat = flush(5, [3], [1.0], [1])
    seen_repeat = flush(6, [3], [1.0], [1])
    after_eviction = flush(6, [], [], [1])
    early, stats = replay({0: [initial, before_repeat, after_eviction]}, ids, 1, 0, prompt_hash="fixture")
    assert early == {(0, 0, "A"): {1}, (0, 0, "B"): {3}, (0, 0, "C"): {3}}
    assert stats["refreshed_copies"] == 0
    late, stats = replay({0: [initial, seen_repeat]}, ids, 1, 0, prompt_hash="fixture")
    assert late == {(0, 0, "A"): {1}, (0, 0, "B"): {3}, (0, 0, "C"): {1}}
    assert stats["refreshed_copies"] == stats["b_c_different_pool_checks"] == 1
    longer, _ = replay({0: [initial, seen_repeat]}, ids, 1, 0, prompt_hash="fixture", reuse_ngram=3)
    assert longer[0, 0, "C"] == longer[0, 0, "B"]
    with pytest.raises(RuntimeError, match="A replay differs"):
        replay({0: [initial, flush(6, [3], [1.0], [3])]}, ids, 1, 0, prompt_hash="fixture")


@pytest.mark.parametrize("policy,kept", [("per_token", 2), ("one_per_pair", 1), ("random", 2)])
def test_pool_policies_on_a_tied_pair(policy, kept):
    cache = make_model("cpu", 2).transformer.h[0].attn.kv_cache
    cache.copy_pool_policy = policy
    positions = torch.tensor([10, 11])
    kv = torch.ones((2, 128))
    cache._copy_candidates = {(0, 0): [(positions, positions.flip(0), torch.ones(2), kv, kv)]}
    commit_candidates(cache)
    assert int(cache.alpha_valid.sum()) == kept


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_gather_selected_beta_and_shared_tier_candidates(device):
    positions = torch.arange(3, device=device)
    beta_rows = torch.tensor([3, 0, 2], device=device)
    beta_keys = torch.arange(8, dtype=torch.bfloat16, device=device).view(4, 2)
    tier_keys = torch.arange(10, 16, dtype=torch.float32, device=device).view(3, 2)
    chunks = [(positions, positions, positions, beta_keys, -beta_keys, beta_rows),
              (positions, positions, positions, tier_keys, -tier_keys)]
    eager_keys = torch.cat((beta_keys[beta_rows], tier_keys))

    for ranked in ([5, -1, 1, 3, 0], [1, -1, 0], [-1, -2]):
        rows = torch.tensor(ranked, device=device)
        expected = rows[rows >= 0]
        selected, keys, values = gather_candidate_kv(chunks, rows)
        torch.testing.assert_close(selected, expected, atol=0, rtol=0)
        if expected.numel():
            torch.testing.assert_close(keys, eager_keys[expected], atol=0, rtol=0)
            torch.testing.assert_close(values, -eager_keys[expected], atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA"))])
def test_layer_major_training_replays_copy_writes_without_reelection(device):
    torch.manual_seed(2)
    config = Config(block_size=96, n_layer=2, n_embd=256, n_head=2, n_query_groups=2, padded_vocab_size=32)
    base = GPT(config).to(device)
    models = [deepcopy(base), deepcopy(base)]
    tokens = torch.randint(32, (1, 80), device=device)
    results = []
    for checkpointed, model in enumerate(models):
        model.enable_log_kv_training(
            1, device=device, B=128, B_prime=16, recent_size=8, train_block=8, second_order_scale=0.,
            semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
            semantic_flush_granularity=8, beta_adaptive_merge=True, gamma_level0_reinsert=True,
            gamma_level_slack=0, budget_mode="direct", storage_bits=8, shared_tier=True,
            copy_pool_tokens=2, allocate_second_order=False, semantic_replay_updates=True,
        )
        caches = [block.attn.kv_cache for block in model.transformer.h]
        if checkpointed:
            apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, Block))
            enable_logkv_checkpoint_replay(model, Block, reuse_attention_output=True)
        logits = model(tokens)
        assert all(cache.alpha_valid.any() for cache in caches)
        positions = [cache.alpha_pos.clone() for cache in caches]
        with patch("litgpt.log_kv_copy_pool.commit_candidates", side_effect=AssertionError("reranked copies")):
            logits.float().square().mean().backward()
        for cache, expected in zip(caches, positions):
            torch.testing.assert_close(cache.alpha_pos, expected, atol=0, rtol=0)
        results.append((logits.detach(), [p.grad for p in model.parameters()]))
    torch.testing.assert_close(results[0][0], results[1][0])
    for first, second in zip(results[0][1], results[1][1]):
        assert first is not None and second is not None
        torch.testing.assert_close(first, second, atol=0, rtol=0)


@torch.no_grad()
def test_span_eval_matches_diagnostic_through_prefill_decode_and_request_reset():
    from unused.niah_span import SpanPool

    torch.manual_seed(17)
    model = make_model("cpu", 4, "span")
    cache = model.transformer.h[0].attn.kv_cache
    tokens = torch.randint(32, (1, 80))

    def run_request():
        outputs = []
        for start, end in ((0, 32), (32, 64), (64, 79), (79, 80)):
            outputs.append(model(tokens[:, start:end], input_pos=torch.arange(start, end)))
        assert cache.alpha_valid.any()
        return torch.cat(outputs, dim=1), cache.alpha_valid.clone(), cache.alpha_pos.clone()

    reference = SpanPool({})
    with patch("litgpt.log_kv_copy_pool.commit_candidates", reference.commit):
        expected = run_request()
    for _ in range(2):
        model.reset_log_kv_cache()
        assert not cache._copy_spans and not cache.alpha_valid.any()
        torch.testing.assert_close(run_request(), expected, rtol=0, atol=0)
        assert cache._copy_spans == reference.residents[cache]


@torch.no_grad()
def test_layer_major_prefill_admits_at_beta_and_keeps_future_tokens_causal():
    torch.manual_seed(3)
    model = make_model("cpu", 2)
    tokens = torch.randint(32, (1, 72))
    scores = model(tokens, input_pos=torch.arange(72))
    cache = model.transformer.h[0].attn.kv_cache
    assert cache.alpha_valid.any()
    assert (cache.alpha_pos[cache.alpha_valid] < 72 - cache.recent_size).all()
    model.reset_log_kv_cache()
    tokens[:, 49:] = (tokens[:, 49:] + 1) % 32
    changed = model(tokens, input_pos=torch.arange(72))
    torch.testing.assert_close(scores[:, :49], changed[:, :49], atol=1e-6, rtol=1e-6)


@torch.no_grad()
def test_gi_diagnostic_changes_live_copy_admission():
    from unused.niah_surprisal import use_gain_priorities

    torch.manual_seed(3)
    model = make_model("cpu", 2)
    cache = model.transformer.h[0].attn.kv_cache
    tokens = torch.randint(32, (1, 72))
    positions = torch.arange(72)
    baseline = model(tokens, input_pos=positions)
    baseline_copies = cache.alpha_pos.clone()
    model.reset_log_kv_cache()
    with use_gain_priorities(SimpleNamespace(model=model)):
        gi = model(tokens, input_pos=positions)
    assert cache.alpha_valid.all()
    assert torch.isfinite(cache.copy_pool_scores).all()
    assert not torch.equal(cache.alpha_pos, baseline_copies)
    assert not torch.equal(gi, baseline)
    model.reset_log_kv_cache()
    torch.testing.assert_close(model(tokens, input_pos=positions), baseline)
