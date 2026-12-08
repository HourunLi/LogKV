import os
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch
import warnings

import pytest
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing

from litgpt.config import Config
from litgpt.log_kv_cache import LogKVStreamTrainingAttention, log_kv_chunk_attention
from litgpt.log_kv_checkpoint import enable_logkv_checkpoint_replay
from litgpt.log_kv_timing import CACHE_PROFILE_STAGES, HOST_STATS, logkv_begin_step, logkv_take_host_stats
from litgpt.model import Block, GPT
from litgpt.ulysses import Ulysses


ZERO_POOL = dict(
    B=128, B_prime=2, recent_size=8, semantic_flush_granularity=8, semantic_clusters=True,
    cluster_k_max=2, semantic_anchor_mode="post_rope_mean", allocate_second_order=False,
    beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0,
    semantic_replay_updates=True, storage_bits=8, budget_mode="direct", shared_tier=True,
)
EVAL_ZERO_POOL = {key: value for key, value in ZERO_POOL.items() if key != "allocate_second_order"}


def small_model(groups=2, q_heads=4):
    return GPT(Config(block_size=512, n_layer=1, n_embd=32, n_head=q_heads, n_query_groups=groups,
                      head_size=128, vocab_size=41, padding_multiple=1, rotary_percentage=1., norm_qk=True))


def test_zero_pool_matches_recorded_replay():
    torch.manual_seed(54)
    model = small_model()
    model.enable_log_kv_training(1, train_block=8, second_order_scale=0., **ZERO_POOL)
    cache = model.transformer.h[0].attn.kv_cache
    inputs = torch.randint(41, (1, 512))
    logits = model(inputs)
    assert cache.alpha_count == 0 and not hasattr(cache, "alpha_k_raw")
    assert cache.level_w[..., :-1, :].sum() > 0
    assert cache.level_w[..., -1, :].max() > 64  # The full tier merged incoming summaries.
    assert (cache.level_w.sum(dim=(-3, -2, -1)) == inputs.size(1) - cache.recent_count).all()
    before = {key: tensor.clone() for key, tensor in cache.named_buffers() if not key.startswith("op_log")}
    with patch.object(cache, "_route_and_flush_batch", side_effect=AssertionError("rerouted")), \
            patch("litgpt.beta_log_kv.select_cuts", side_effect=AssertionError("reselected Beta cut")), \
            patch("litgpt.log_kv_shared._tier_plan", side_effect=AssertionError("reselected shared-tier merge")):
        logits.square().mean().backward()
    for name, tensor in cache.named_buffers():
        if name in before:
            torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
    cache.semantic_replay_updates = False
    q, k, v = (torch.zeros(1, h, 8, 128) for h in (4, 2, 2))
    with pytest.raises(ValueError, match="semantic_replay_updates"):
        LogKVStreamTrainingAttention.apply(q, k, v, cache, 0.1, 8, 0., k)


def test_zero_pool_profile_separates_route_and_replay_with_attention_reuse(monkeypatch):
    from litgpt.log_kv_pack import pack_mid_kv

    torch.manual_seed(54)
    event = Mock()
    event.elapsed_time.return_value = 1.0
    cuda = Mock()
    cuda.Event.return_value = event
    cuda.get_sync_debug_mode.return_value = 0

    def warn_on_sync(mode):
        if mode == "warn":
            warnings.warn("called a synchronizing CUDA operation", stacklevel=1)

    cuda.set_sync_debug_mode.side_effect = warn_on_sync
    monkeypatch.setattr("litgpt.log_kv_timing.torch", Mock(device=torch.device, cuda=cuda))
    monkeypatch.setenv("LOGKV_CACHE_DIAGNOSTICS", "1")
    monkeypatch.setenv("RANK", "0")

    model = small_model()
    model.enable_log_kv_training(1, train_block=8, second_order_scale=0., **ZERO_POOL)
    cache = model.transformer.h[0].attn.kv_cache
    apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, Block))
    enable_logkv_checkpoint_replay(model, Block, reuse_attention_output=True)
    inputs = torch.randint(41, (1, 512))
    logkv_begin_step(profile_cuda=True, device="cuda:0")
    try:
        loss = model(inputs).square().mean()
        forward_calls = {f"{stage}_n": HOST_STATS[f"{stage}_n"]
                         for stage in CACHE_PROFILE_STAGES if stage.startswith("route_")}
        assert HOST_STATS["replay_shared_append_n"] == 0
        loss.backward()
        current = torch.zeros_like(cache.recent_k[:, :, :1])
        packed, _ = pack_mid_kv(cache, cache._semantic_attention_plan(), current, current, 136)
        cuda.synchronize.assert_not_called()
    finally:
        stats = logkv_take_host_stats()

    cuda.synchronize.assert_called_once_with(torch.device("cuda:0"))
    assert {name: stats[name] for name in forward_calls} == forward_calls
    assert stats["route_assign_n"] == stats["route_readback_n"] == stats["route_commit_n"] == stats["route_n"] > 0
    assert min(stats["route_beta_n"], stats["route_shared_append_n"], stats["route_update_record_n"]) > 0
    assert stats["replay_n"] == stats["route_n"]
    assert stats["replay_shared_append_n"] == stats["route_shared_append_n"]
    assert stats["replay_shared_append_s"] > 0
    assert stats["replay_shared_append_cuda_s"] == pytest.approx(stats["replay_shared_append_n"] / 1000)
    diag = stats["cache_diagnostics"]
    assert diag["rows"]["route"] == diag["rows"]["replay"]
    assert diag["rows"]["replay"]["appends"] == stats["replay_shared_append_n"]
    assert min(diag["rows"]["replay"][key] for key in ("computed_rows", "moved_rows")) > 0
    assert diag["packed_prefix_rows_per_block"] == [packed.size(0) * packed.size(1) * (packed.size(2) - 1)]
    assert {warn["phase"]: warn["calls"] for warn in diag["sync_warnings"]} == {
        "route": stats["route_n"], "replay": stats["replay_n"],
    }
    cuda.set_sync_debug_mode.assert_called_with(0)


def test_zero_pool_checkpoint_attention_reuse_matches_loss_and_gradients():
    torch.manual_seed(54)
    initial = small_model()
    inputs = torch.randint(41, (1, 512))
    targets = torch.randint(41, inputs.shape)
    results = []
    for reuse_attention_output in (False, True):
        model = deepcopy(initial)
        model.enable_log_kv_training(1, train_block=8, second_order_scale=0., **ZERO_POOL)
        apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, Block))
        enable_logkv_checkpoint_replay(model, Block, offload_inputs=True, reuse_attention_output=reuse_attention_output)
        logkv_begin_step()
        loss = model(inputs, targets=targets)
        loss.backward()
        results.append((loss.detach(), tuple(p.grad for p in model.parameters()), logkv_take_host_stats()))

    (before_loss, before_grads, before), (after_loss, after_grads, after) = results
    torch.testing.assert_close(after_loss, before_loss, atol=0, rtol=0)
    torch.testing.assert_close(after_grads, before_grads, atol=0, rtol=0)
    assert before["route_n"] == after["route_n"] > 0
    assert before["replay_n"] == 2 * after["replay_n"] == 2 * after["route_n"]
    assert 2 * before["attn_fwd_n"] == 3 * after["attn_fwd_n"]
    assert before["attn_bwd_n"] == after["attn_bwd_n"] > 0


@pytest.mark.parametrize("copy_pool_tokens", [0, 2])
def test_skip_empty_shared_tier_matches_checkpoint_training(monkeypatch, copy_pool_tokens):
    torch.manual_seed(54)
    initial = small_model()
    inputs = torch.randint(41, (1, 512))
    targets = torch.randint(41, inputs.shape)
    results = []
    for skip in (False, True):
        if skip:
            monkeypatch.delenv("LOGKV_SKIP_EMPTY_SHARED_TIER")
        else:
            monkeypatch.setenv("LOGKV_SKIP_EMPTY_SHARED_TIER", "0")
        model = deepcopy(initial)
        options = dict(ZERO_POOL)
        if copy_pool_tokens:
            options.update(B_prime=16, copy_pool_tokens=copy_pool_tokens)
        model.enable_log_kv_training(1, train_block=8, second_order_scale=0., **options)
        cache = model.transformer.h[0].attn.kv_cache
        empty_width = 0 if skip else cache.K_max * cache.B
        assert cache._semantic_attention_plan()[0].size(-1) == empty_width
        apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, Block))
        enable_logkv_checkpoint_replay(model, Block, reuse_attention_output=True)
        loss = model(inputs, targets=targets)
        assert cache.tier_cluster.ge(0).any() and cache._shared_tier_started
        before = {name: tensor.clone() for name, tensor in cache.named_buffers() if not name.startswith("op_log")}
        loss.backward()
        assert cache._shared_tier_started
        for name, tensor in before.items():
            torch.testing.assert_close(getattr(cache, name), tensor, rtol=0, atol=0)
        results.append((loss.detach(), tuple(p.grad for p in model.parameters()), before,
                        cache._semantic_attention_plan()))
        cache.reset_parameters()
        assert cache._semantic_attention_plan()[0].size(-1) == empty_width

    baseline, optimized = results
    torch.testing.assert_close(optimized[0], baseline[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(optimized[1], baseline[1], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(optimized[2:], baseline[2:], rtol=0, atol=0)


def two_ranks(rank, rendezvous, reuse_attention_output, copy_pool_tokens):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        context = Ulysses(2, 8)
        torch.manual_seed(26)
        reference = small_model(groups=8, q_heads=32)
        distributed = deepcopy(reference)
        distributed.set_ulysses(context)
        models = (reference, distributed)
        train_cache = dict(ZERO_POOL)
        eval_cache = dict(EVAL_ZERO_POOL)
        if copy_pool_tokens:
            train_cache.update(B_prime=16, copy_pool_tokens=copy_pool_tokens)
            eval_cache.update(B_prime=16, copy_pool_tokens=copy_pool_tokens, budget_mode="direct_int8")
        for model in models:
            model.enable_log_kv_training(1, train_block=8, second_order_scale=0., **train_cache)
            apply_activation_checkpointing(model, check_fn=lambda module: isinstance(module, Block))
            enable_logkv_checkpoint_replay(model, Block, reuse_attention_output=reuse_attention_output and model is distributed)
        x = torch.randint(41, (1, 128))
        targets = torch.randint(41, x.shape)
        targets[:, 3:17] = -100
        local = slice(rank * 64, (rank + 1) * 64)
        expected = reference(x, targets=targets)
        expected.backward()
        logkv_begin_step()
        loss = distributed(x[:, local], targets=targets[:, local],
                           loss_denominator=(targets != -100).sum() / context.size)
        total = loss.detach().clone()
        dist.all_reduce(total)
        torch.testing.assert_close(total / context.size, expected, rtol=1e-5, atol=1e-6)
        loss.backward()
        stats = logkv_take_host_stats()
        assert stats["route_n"] > 0
        assert stats["replay_n"] == stats["route_n"] * (1 if reuse_attention_output else 2)
        for a, b in zip(reference.parameters(), distributed.parameters()):
            dist.all_reduce(b.grad)
            b.grad.div_(context.size)
            torch.testing.assert_close(b.grad, a.grad, rtol=1e-4, atol=2e-6)
        for model in models:
            torch.optim.SGD(model.parameters(), lr=0.02).step()
            model.eval()
            model.set_log_kv_cache(1, prefill_block=8, second_order_scale=0., **eval_cache)
        for a, b in zip(reference.parameters(), distributed.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-7)
        with torch.no_grad():
            for lo, hi in [(0, 65), (65, 66), (66, 69), (69, 70)]:
                out = [m(x[:, lo:hi], input_pos=torch.arange(lo, hi), lm_head_start=0) for m in models]
                torch.testing.assert_close(out[1], out[0], rtol=1e-4, atol=2e-6)
                full, sharded = (m.transformer.h[0].attn for m in models)
                assert (full._log_kv_pending is None) == (sharded._log_kv_pending is None)
                assert full.kv_cache.recent_count == sharded.kv_cache.recent_count
                for name in ("level_w", "level_p_lo", "level_p_hi", "level_k", "level_v"):
                    part = getattr(full.kv_cache, name)[:, 4 * rank:4 * (rank + 1)]
                    torch.testing.assert_close(getattr(sharded.kv_cache, name), part, rtol=1e-5, atol=2e-6)
                if copy_pool_tokens:
                    for name in ("alpha_pos", "alpha_valid"):
                        part = getattr(full.kv_cache, name).view(1, 8, copy_pool_tokens)[:, 4 * rank:4 * (rank + 1)]
                        torch.testing.assert_close(getattr(sharded.kv_cache, name).view_as(part), part)
            if copy_pool_tokens:
                assert full.kv_cache.alpha_valid.any() and sharded.kv_cache.alpha_valid.any()

            from eval import LogKVLM, _score_continuation_logits

            for model in models:
                model.reset_log_kv_cache()
            harness = LogKVLM.__new__(LogKVLM)
            harness.ulysses, harness.model, harness._device = context, distributed, "cpu"
            harness.process_group = dist.group.WORLD
            harness._truncation_counts = {}
            harness._prefill_chunk = lambda: 65
            tokens = x[0, :99]
            chunks = [reference(tokens[None, a:b], input_pos=torch.arange(a, b)) for a, b in [(0, 65), (65, 99)]]
            cont = 62
            expected_score, expected_greedy = _score_continuation_logits(
                torch.cat(chunks, dim=1)[0, cont - 1:-1], tokens[cont:])
            score, greedy, _ = harness._score_grouped(tokens, cont)
            assert score == pytest.approx(expected_score, abs=2e-5)
            assert greedy == expected_greedy
            assert harness._gather_requests(["first", "second"], "parity") == ["first", "second"]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("reuse_attention_output", [False, True], ids=["baseline", "reuse-output"])
def test_two_rank_zero_pool_training_and_cached_eval(tmp_path, reuse_attention_output):
    torch.multiprocessing.spawn(two_ranks, args=(os.fspath(tmp_path / "rendezvous"), reuse_attention_output, 0),
                                nprocs=2, join=True)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_copy_pool_training_and_cached_eval(tmp_path):
    torch.multiprocessing.spawn(two_ranks, args=(os.fspath(tmp_path / "rendezvous"), True, 2),
                                nprocs=2, join=True)


def check_cpt_selection(rank, root):
    import numpy as np
    from litdata.streaming import TokensLoader
    from torch.utils.data import DataLoader, Subset

    # Match the launcher so demo imports the root data.py, ahead of tests/data.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from demo import IndexedBlocks

    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=rank, world_size=2)
    try:
        dataset = IndexedBlocks(str(root / "chunks"), item_loader=TokensLoader(block_size=5), shuffle=True, seed=42)
        expected = np.load(root / "block_ids.npy", allow_pickle=False)
        assert len(dataset) < len(expected)
        actual = dataset.select_cpt_blocks(size=len(expected), requested=4)
        np.testing.assert_array_equal(actual, expected)
        loader = DataLoader(Subset(dataset, actual[:4].tolist()), batch_size=1, num_workers=1)
        for (index, tokens), block_id in zip(loader, expected[:4], strict=True):
            assert index.item() == block_id
            torch.testing.assert_close(tokens, torch.full_like(tokens, int(block_id)))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_rank_cpt_selection_matches_offline_manifest(tmp_path):
    pytest.importorskip("litdata")
    import numpy as np
    from litdata.streaming import StreamingDataset, TokensLoader
    from litdata.streaming.writer import BinaryWriter

    chunks = str(tmp_path / "chunks")
    writer = BinaryWriter(chunks, chunk_bytes=400, item_loader=TokensLoader())
    for index in range(97):
        writer.add_item(index, torch.full((5,), index, dtype=torch.int32))
    writer.done()
    writer.merge()
    offline = StreamingDataset(chunks, item_loader=TokensLoader(block_size=5), shuffle=True, seed=42)
    assert len(offline) == 97
    np.save(tmp_path / "block_ids.npy", np.random.default_rng(42).choice(len(offline), size=60, replace=False))

    torch.multiprocessing.spawn(check_cpt_selection, args=(tmp_path,), nprocs=2, join=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA Triton"))])
@torch.no_grad()
def test_zero_pool_real_int8_pack_and_decode(device):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    if device == "cuda":
        pytest.importorskip("triton")
    model = small_model().to(device=device, dtype=dtype).eval()
    model.set_log_kv_cache(1, prefill_block=8, second_order_scale=0., device=device, dtype=dtype,
                           **{**EVAL_ZERO_POOL, "budget_mode": "direct_int8"})
    tokens = torch.randint(41, (1, 256), device=device)
    model(tokens, input_pos=torch.arange(256, device=device), lm_head_start=255)
    cache = model.transformer.h[0].attn.kv_cache
    assert cache.level_w.sum() > 0 and not hasattr(cache, "alpha_k_raw")
    q = torch.randn(1, 4, 1, 128, device=device, dtype=dtype)
    k, v = (torch.randn(1, 2, 1, 128, device=device, dtype=dtype) for _ in range(2))
    cache.semantic_pack_backend = "torch"
    expected = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., reuse_prefix=True)
    assert expected.isfinite().all()
    if device == "cuda":
        from litgpt.log_kv_pack import pack_mid_kv

        plan = cache._semantic_attention_plan()
        for actual, packed in zip(pack_mid_kv(cache, plan, k, v, 136, backend="triton"),
                                  pack_mid_kv(cache, plan, k, v, 136, backend="torch")):
            torch.testing.assert_close(actual, packed, atol=1e-5, rtol=0.008)
        cache.semantic_pack_backend = "triton"
        actual = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0., reuse_prefix=True)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
