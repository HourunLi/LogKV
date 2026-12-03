"""Per-token writes, parallel centroid updates, and graph-owned update replay."""
from copy import deepcopy
from contextlib import nullcontext
import gc
import weakref
from unittest.mock import patch

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing

from litgpt.config import Config
from litgpt.model import GPT, Block
from litgpt.log_kv_cache import LogStructuredKVCache, _SemanticReplayUpdates
from litgpt.log_kv_checkpoint import enable_logkv_checkpoint_replay

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA'))]


def cache_for(device='cpu', **kwargs):
    shape = (2, 2, 256, 8)
    return LogStructuredKVCache(
        shape, shape, B=3, recent_size=16, semantic_flush_granularity=16,
        semantic_clusters=True, cluster_k_max=8,
        semantic_centroid_backend='parallel', semantic_anchor_mode='mid',
        allocate_second_order=False, device=device,
        cos_cache=torch.ones(256, 8, device=device), sin_cache=torch.zeros(256, 8, device=device),
        rope_n_elem=8, **kwargs)


def state(cache):
    return {name: x.clone() for name, x in cache.named_buffers() if not name.startswith('op_log')}


def assert_state(cache, expected):
    for name, x in state(cache).items():
        torch.testing.assert_close(x, expected[name], atol=0, rtol=0, msg=name)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_update_replay_skips_gather_centroid_and_parsing_and_restores_all_state(device, dtype):
    torch.manual_seed(11)
    cache = cache_for(device, semantic_replay_updates=True, dtype=dtype)
    tape = _SemanticReplayUpdates()
    cache.begin_op_log()
    inputs, expected = [], []
    for start in range(0, 128, 16):
        # Noncontiguous payload, with enough appends to exercise carries.
        k = torch.randn(2, 2, 32, 8, device=device, dtype=dtype)[:, :, ::2]
        v = torch.randn_like(k)
        p = torch.arange(start, start + 16, device=device).expand(2, -1)
        host = [list(range(start, start + 16))] * 2
        inputs.append((k, v, p, host))
        with torch.no_grad(), cache._semantic_update_context(tape):
            cache.route_and_flush_batch(k, v, p, positions_host=host, record_op_log=True)
        expected.append((state(cache), deepcopy(cache._semantic_counts)))
    log, lengths = cache.take_op_log()
    assert tape.tensors and all(not x.requires_grad for x in tape.tensors)
    for _ in range(2):
        cache.reset_parameters()
        with patch.object(cache, '_route_and_flush_batch', side_effect=AssertionError('parsed/rerouted')):
            for (k, v, p, host), (buffers, counts) in zip(inputs, expected):
                with torch.no_grad(), cache._semantic_update_context(tape, replay=True):
                    cache.route_and_flush_batch(k, v, p, positions_host=host,
                                               replay_op_log=log, replay_op_log_len=lengths)
                assert_state(cache, buffers)
                assert cache._semantic_counts == counts
    assert cache._active_updates is None and cache._update_actions is None
    with cache._semantic_update_context(tape, replay=True), pytest.raises(RuntimeError, match='missing'):
        cache.route_and_flush_batch(k, v, p, positions_host=[[999] * 16] * 2, replay_op_log=log)


@pytest.mark.parametrize('device', DEVICES)
def test_oplog_replay_without_saved_updates_is_exact(device):
    torch.manual_seed(21)
    cache = cache_for(device)
    inputs = [(torch.randn(2, 2, 16, 8, device=device), torch.randn(2, 2, 16, 8, device=device))
              for _ in range(6)]
    cache.begin_op_log()
    states = []
    for i, (k, v) in enumerate(inputs):
        pos = torch.arange(i * 16, (i + 1) * 16, device=device)
        cache.route_and_flush_batch(k, v, pos, record_op_log=True)
        states.append(state(cache))
    log, lengths = cache.take_op_log()
    host_log = cache._last_op_log_host
    cache.reset_parameters()
    for i, (k, v) in enumerate(inputs):
        pos = torch.arange(i * 16, (i + 1) * 16, device=device)
        cache.route_and_flush_batch(k, v, pos, replay_op_log=log, replay_op_log_len=lengths,
                                   replay_op_log_host=host_log)
        assert_state(cache, states[i])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('offload_inputs,input_gpu_layers,route_gpu_layers', [
    (False, 0, 0), (True, 0, 0), (True, 1, 0), (True, 0, 1), (True, 1, 1),
])
def test_checkpoint_saved_updates_match_reference_gradients_and_release(
    device, offload_inputs, input_gpu_layers, route_gpu_layers,
):
    torch.manual_seed(14)
    config = Config(block_size=64, n_layer=2, n_embd=32, n_head=4, n_query_groups=2,
                    vocab_size=41, padding_multiple=1, rotary_percentage=1.)
    original = GPT(config).to(device)
    models = [deepcopy(original), deepcopy(original)]
    for i, model in enumerate(models):
        model.enable_log_kv_training(
            batch_size=1, B=3, recent_size=8, train_block=8, second_order_scale=0.,
            semantic_clusters=True, cluster_k_max=8, semantic_flush_granularity=8,
            semantic_anchor_mode='mid', semantic_pack_backend='torch', allocate_second_order=False,
            semantic_replay_updates=bool(i), semantic_centroid_backend='parallel',
            device=torch.device(device))
        apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
        enable_logkv_checkpoint_replay(model, Block, offload_inputs=offload_inputs,
                                       input_gpu_layers=input_gpu_layers if i else 0,
                                       route_gpu_layers=route_gpu_layers if i else 0)
        if i and (input_gpu_layers or route_gpu_layers):
            first, last = (block.checkpoint_fn for block in model.transformer.h)
            assert last.args[1]() is model and last.args[2] is True
            if input_gpu_layers and route_gpu_layers:
                assert first.func is torch.utils.checkpoint.checkpoint
            else:
                assert (first.args[1] is None) == bool(input_gpu_layers)
                assert first.args[2] is (not route_gpu_layers)
    xs = [torch.randint(41, (1, n), device=device) for n in (40, 48)]
    targets = [torch.randint(41, x.shape, device=device) for x in xs]
    outputs, grads, refs = [], [], []
    save = _SemanticReplayUpdates.save

    def watch(tape, tensor, owned=False):
        idx = save(tape, tensor, owned)
        if idx is not None:
            refs.append(weakref.ref(tape.tensors[idx]))
        return idx

    for i, model in enumerate(models):
        with patch.object(_SemanticReplayUpdates, 'save', watch):
            losses = [model(x, targets=t, loss_chunk_size=7) for x, t in zip(xs, targets)]
        # Two outstanding graphs, reverse traversal, then retain_graph reuse.
        guard = patch.object(LogStructuredKVCache, '_route_and_flush_batch',
                             side_effect=AssertionError('update replay reran routing/centroid')) if i else nullcontext()
        with guard:
            losses[0].backward(retain_graph=True)
            losses[1].backward()
            losses[0].backward()
        outputs.append([x.detach() for x in losses])
        grads.append([p.grad.clone() for p in model.parameters()])
        del losses
    for a, b in zip(outputs[0] + grads[0], outputs[1] + grads[1]):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    gc.collect()
    assert refs and all(ref() is None for ref in refs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA/Triton')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_parallel_centroid_uneven_long_runs_match_fp64_reference(dtype):
    from litgpt.log_kv_updates_triton import centroid_parallel
    lengths = [1, 31, 32, 33, 257, 2049]
    torch.manual_seed(5)
    k = torch.randn(sum(lengths), 128, device='cuda', dtype=dtype)
    mu = torch.randn(9, 128, device='cuda')
    ne = torch.arange(9, device='cuda').float() * 61
    clusters = torch.tensor([7, 2, 0, 8, 1, 4], device='cuda')
    forget = torch.tensor([.5, 1., 0., .5, 1., 1.], device='cuda')
    meta = torch.stack((clusters, torch.arange(6, device='cuda'),
                        torch.tensor([0] + lengths[:-1], device='cuda').cumsum(0),
                        torch.tensor(lengths, device='cuda'), forget.view(torch.int32).long()))
    old_mu, old_ne = mu.clone(), ne.clone()
    expected_mu, expected_ne = mu.clone(), ne.clone()
    offset = 0
    for row, length in enumerate(lengths):
        c = int(clusters[row])
        pre = old_ne[c].double() * forget[row].double()
        expected_mu[c] = ((pre * old_mu[c].double() + k[offset:offset+length].double().sum(0)) / (pre + length)).float()
        expected_ne[c] = pre + length
        offset += length
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        centroid_parallel(k, mu, ne, meta, 0, 6)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(mu, expected_mu, atol=5e-7, rtol=3e-6)
    torch.testing.assert_close(ne, expected_ne, atol=0, rtol=0)


@pytest.mark.parametrize('device', DEVICES)
def test_inference_flush_partition_and_causality(device):
    from litgpt.log_kv_cache import LogKVStreamTrainingAttention
    torch.manual_seed(98)
    caches = [cache_for(device, semantic_replay_updates=True) for _ in range(2)]
    k = torch.randn(2, 2, 64, 8, device=device)
    v = torch.randn_like(k)
    for cache, chunk in zip(caches, (4, 16)):
        for start in range(0, 64, chunk):
            cache.add_recent(k[:, :, start:start+chunk], v[:, :, start:start+chunk],
                             k_raw=k[:, :, start:start+chunk])
        assert cache._active_updates is None and cache._update_actions is None
        torch.testing.assert_close(cache.level_w.sum((2, 3, 4)),
                                   torch.full((2, 2), 48., device=device))
    assert_state(caches[0], state(caches[1]))
    q = torch.randn_like(k)
    original = LogKVStreamTrainingAttention.apply(q, k, v, caches[0], .3, 16, 0., k)
    changed_k, changed_v = k.clone(), v.clone()
    changed_k[:, :, 25:] *= 10
    changed_v[:, :, 25:] *= -7
    changed = LogKVStreamTrainingAttention.apply(q, changed_k, changed_v, caches[0], .3, 16, 0., changed_k)
    torch.testing.assert_close(original[:, :, :25], changed[:, :, :25], atol=1e-6, rtol=1e-5)


def test_saved_updates_replay_from_prefilled_cache_without_reset():
    torch.manual_seed(79)
    cache = cache_for()
    k, v = torch.randn(2, 2, 32, 8), torch.randn(2, 2, 32, 8)
    cache.route_and_flush_batch(k[:, :, :16], v[:, :, :16], torch.arange(16))
    expected = deepcopy(cache)
    tape = _SemanticReplayUpdates()
    host = [list(range(16, 32))] * 2
    with expected._semantic_update_context(tape):
        expected.route_and_flush_batch(k[:, :, 16:], v[:, :, 16:], torch.arange(16, 32),
                                       positions_host=host, record_op_log=True)
    log, lengths = expected.take_op_log()
    with cache._semantic_update_context(tape, replay=True):
        cache.route_and_flush_batch(k[:, :, 16:], v[:, :, 16:], torch.arange(16, 32),
                                   positions_host=host, replay_op_log=log, replay_op_log_len=lengths)
    assert_state(cache, state(expected))
    # The same update cannot be applied twice or at a different cursor.
    with cache._semantic_update_context(tape, replay=True), pytest.raises(RuntimeError, match='out of order'):
        cache.route_and_flush_batch(k[:, :, 16:], v[:, :, 16:], torch.arange(16, 32),
                                   positions_host=host, replay_op_log=log, replay_op_log_len=lengths)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA')
def test_update_tape_cross_stream_wait_before_reset_and_replay():
    torch.manual_seed(83)
    device = torch.device('cuda')
    cache = cache_for(device, semantic_replay_updates=True, dtype=torch.bfloat16)
    tape = _SemanticReplayUpdates()
    k = torch.randn(2, 2, 64, 8, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    pos = torch.arange(64, device=device).reshape(4, 16)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer), torch.no_grad():
        cache.begin_op_log()
        for i in range(4):
            host = [list(range(i * 16, (i + 1) * 16))] * 2
            with cache._semantic_update_context(tape):
                cache.route_and_flush_batch(k[:, :, i*16:(i+1)*16], v[:, :, i*16:(i+1)*16], pos[i],
                                           positions_host=host, record_op_log=True)
        log, lengths = cache.take_op_log()
        expected = state(cache)
        ready = torch.cuda.Event()
        ready.record(producer)
    with torch.cuda.stream(consumer), torch.no_grad():
        # No host synchronize. Waiting before reset protects the capture's reads
        # of mutable buffers; each replay also waits before consuming its data.
        tape.wait(device)
        consumer.wait_event(ready)  # expected-state clones and op-log copies
        cache.reset_parameters()
        for i in range(4):
            host = [list(range(i * 16, (i + 1) * 16))] * 2
            with cache._semantic_update_context(tape, replay=True):
                cache.route_and_flush_batch(k[:, :, i*16:(i+1)*16], v[:, :, i*16:(i+1)*16], pos[i],
                                           positions_host=host, replay_op_log=log, replay_op_log_len=lengths)
    torch.cuda.current_stream().wait_stream(consumer)
    assert_state(cache, expected)


def test_update_replay_retains_segment_pads():
    torch.manual_seed(85)
    cache = cache_for(semantic_replay_updates=True, seg_gap_max=1, seg_block_level=2)
    k, v = torch.randn(2, 2, 64, 8), torch.randn(2, 2, 64, 8)
    tape = _SemanticReplayUpdates()
    cache.begin_op_log()
    for i in range(4):
        host = [list(range(i*32, (i+1)*32, 2))] * 2
        with cache._semantic_update_context(tape):
            cache.route_and_flush_batch(k[:, :, i*16:(i+1)*16], v[:, :, i*16:(i+1)*16], torch.tensor(host),
                                       positions_host=host, record_op_log=True)
    expected = state(cache)
    log, lengths = cache.take_op_log()
    cache.reset_parameters()
    for i in range(4):
        host = [list(range(i*32, (i+1)*32, 2))] * 2
        with cache._semantic_update_context(tape, replay=True):
            cache.route_and_flush_batch(k[:, :, i*16:(i+1)*16], v[:, :, i*16:(i+1)*16], torch.tensor(host),
                                       positions_host=host, replay_op_log=log, replay_op_log_len=lengths)
    assert_state(cache, expected)


def _shared_group_cache(device, tmp_path, mode="direct", width=2, length=512, grouped=True,
                        *, clusters=2, batch=1, groups=2, exact=8):
    import json

    budgets = None
    if grouped:
        budgets = tmp_path / "groups.json"
        budgets.write_text(json.dumps([[6, 10]]))
    shape = (batch, groups, length, 128)
    angles = torch.arange(length, device=device)[:, None].expand(-1, 128).float() * (0.03 if mode == "direct_int8" else 0.)
    return LogStructuredKVCache(shape, shape, B=128, B_prime=width, recent_size=16, semantic_flush_granularity=16,
        semantic_clusters=True, cluster_k_max=clusters, semantic_anchor_mode="post_rope_mean", device=device,
        dtype=torch.float32, cos_cache=angles.cos(), sin_cache=angles.sin(),
        rope_n_elem=128, allocate_second_order=False, alpha_exact_tokens=exact, alpha_span_max_tokens=2,
        beta_adaptive_merge=True, gamma_level0_reinsert=True, gamma_level_slack=0, semantic_replay_updates=True,
        storage_bits=8, budget_mode=mode, sink_tokens=2, shared_tier=True,
        group_budgets_path=str(budgets) if budgets is not None else None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped,verify", [pytest.param(True, True, id="grouped"),
                                            pytest.param(False, True, id="shared-verify"),
                                            pytest.param(False, False, id="shared")])
def test_alpha_pools_conserve_positions_and_replay(device, tmp_path, monkeypatch, grouped, verify):
    monkeypatch.setenv("LOGKV_REPLAY_VERIFY", str(int(verify)))
    batch, exact = (1, 8) if grouped else (2, 9)
    cache = _shared_group_cache(device, tmp_path, grouped=grouped, batch=batch, exact=exact)
    cache.reset_parameters()
    torch.manual_seed(319)
    tape = _SemanticReplayUpdates()
    cache.begin_op_log()
    batches = []
    pool_states = []
    for start in range(0, 512, 16):
        pos = torch.arange(start, start + 16, device=device)
        k = torch.randn(batch, 2, 16, 128, device=device)
        v = torch.randn_like(k)
        # The second shared row keeps whole two-token spans, leaving a padded slot.
        ends = [[True] * 16] if grouped else [[True] * 16, [False, True] * 8]
        batches.append((k, v, pos, dict(positions_host=pos.expand(batch, -1).tolist(), span_ends=ends)))
        with torch.no_grad(), cache._semantic_update_context(tape):
            cache.route_and_flush_batch(k, v, pos, **batches[-1][-1], record_op_log=True)
        pool_states.append((cache.alpha_k_raw.clone(), cache.alpha_v.clone(),
                            cache.alpha_pos.clone(), cache.alpha_valid.clone()))
    pool_kind = "group_pool" if grouped else "alpha_pool"
    for _, actions, fields, *_ in tape.flushes.values():
        ((lengths, selection), refs), = [(metadata, refs) for kind, metadata, refs in actions if kind == pool_kind]
        assert len(lengths) == batch * (cache.n_groups if grouped else 1)
        assert selection.dtype.name == "int32" and selection.size == sum(lengths)
        assert selection.nbytes <= batch * sum(cache.group_budgets or (exact,)) * 4
        assert len(refs) == (4 if verify else 0)
        assert all(tape.tensors[index].shape != cache.alpha_k_raw.shape for index in fields)
    if not verify:
        assert all(tensor.shape != cache.alpha_k_raw.shape for tensor in tape.tensors)
    assert cache.tier_cluster.ge(0).any()
    exact_slots = cache.alpha_valid.sum().item() * (1 if grouped else cache.n_groups)
    assert cache.total_slots == cache.level_w.count_nonzero().item() + exact_slots
    assert cache.level_w[..., :-1, :].max() <= 64
    if not grouped:
        assert cache.alpha_valid.sum(dim=-1).tolist() == [9, 8]
    for b in range(batch):
        for g, quota in enumerate(cache.group_budgets or (exact,) * cache.n_groups):
            lane = (b, g) if grouped else (b,)
            ids = cache.alpha_pos[lane][cache.alpha_valid[lane]]
            assert len(ids) <= quota and {0, 1}.issubset(ids.tolist())
            assert cache.level_w[b, g].sum() + len(ids) == 512
            assert cache.level_sum_wp[b, g].sum() + ids.sum() == sum(range(512))
    expected = state(cache)
    log, lengths = cache.take_op_log()
    for full_round in ([False, True] if cache.sim_round_ladder is not None else [False]):
        cache.reset_parameters()
        if full_round:
            cache.sim_round_ladder = cache.sim_round_pool = None
        with torch.no_grad(), cache._semantic_update_context(tape, replay=True), patch.object(
                cache, "_alpha_route_flush", side_effect=AssertionError("reselection")):
            for (k, v, pos, kwargs), pool_state in zip(batches, pool_states):
                cache.route_and_flush_batch(k, v, pos, **kwargs, replay_op_log=log, replay_op_log_len=lengths)
                for actual, expected_pool in zip((cache.alpha_k_raw, cache.alpha_v, cache.alpha_pos, cache.alpha_valid), pool_state):
                    torch.testing.assert_close(actual, expected_pool, atol=0, rtol=0)
        assert_state(cache, expected)


def test_group32_codes_and_scales():
    from litgpt.log_kv_int8 import decode, encode

    values = torch.zeros(2, 128)
    values[1, ::32] = torch.tensor([127., -254., 63.5, -127.])
    codes, scales = encode(values)
    assert scales.shape == (2, 4) and scales.dtype == torch.bfloat16
    assert codes.dtype == torch.int8
    assert not scales[0].any() and not codes[0].any()
    assert codes[1, ::32].tolist() == [127, -127, 127, -127]
    torch.testing.assert_close(decode(codes, scales, values.dtype), values, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped", [False, True])
@torch.no_grad()
def test_real_int8_group_pool_and_private_mass(device, tmp_path, grouped):
    from litgpt.log_kv_int8 import exact_prefix

    cache = _shared_group_cache(device, tmp_path, mode="direct_int8", grouped=grouped)
    torch.manual_seed(42)
    assert cache.alpha_k_raw.shape == ((1, 16, 128) if grouped else (1, 2, 8, 128))
    assert cache.alpha_k_raw.dtype == cache.level_v.dtype == torch.int8
    assert cache.level_k_scale.dtype == torch.bfloat16
    groups, clusters, levels, width = cache.level_count.shape[1:] + (cache.B,)
    slots = groups * clusters * width
    metadata = 16 * 9 + 3 * 4 if grouped else 8 * 9
    expected_bytes = levels * (297 * slots + 2 * groups * clusters) + 2 * slots + 16 * 272 + metadata
    allocated = sum(t.untyped_storage().nbytes() for name, t in cache.named_buffers()
                    if name.startswith(("level_", "alpha_")) or name in ("pad_mask", "tier_cluster", "pool_offsets"))
    assert allocated == expected_bytes
    assert cache.level_imp is None and cache.level_sum_wp.dtype == torch.int64
    assert cache.level_p_lo.dtype == cache.level_p_hi.dtype == cache.level_order.dtype == torch.int32
    for start in range(0, 512, 16):
        pos = torch.arange(start, start + 16, device=device)[None]
        k = torch.randn(1, 2, 16, 128, device=device)
        cache.route_and_flush_batch(k, torch.randn_like(k), pos, positions_host=pos.tolist(), span_ends=[[True] * 16])
    assert cache.tier_cluster.ge(0).any()
    assert cache.level_w[..., :-1, :].max() <= 64
    _, _, exact_pos, exact_valid = exact_prefix(cache, cache.alpha_count)
    if not grouped:
        assert exact_pos.stride(1) == 0 and exact_valid.stride(1) == 0
        assert not hasattr(cache, "pool_offsets") and cache.group_metadata_reserve_bytes == 0
    for group in range(cache.n_groups):
        ids = exact_pos[0, group][exact_valid[0, group]]
        assert {0, 1}.issubset(ids.tolist())
        assert cache.level_w[0, group].sum() + ids.numel() == 512
        assert cache.level_sum_wp[0, group].sum() + ids.sum() == sum(range(512))
    cache._convert_dtype(torch.bfloat16)
    assert cache.level_k.dtype == cache.alpha_v.dtype == torch.int8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("rope_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("clusters,width,grouped", [
    pytest.param(12, 695, False, id="s2-k12"),
    pytest.param(24, 347, False, id="s2-k24"),
    pytest.param(48, 173, False, id="s2-k48"),
    pytest.param(2, 64, True, id="legacy-grouped"),
])
@torch.no_grad()
def test_real_int8_attention_matches_pack(tmp_path, rope_dtype, clusters, width, grouped):
    pytest.importorskip("triton")
    from litgpt.log_kv_cache import log_kv_chunk_attention

    torch.manual_seed(21)
    batch, groups, length = (1, 2, 2048) if grouped else (2, 8, 33792)
    cache = _shared_group_cache("cuda", tmp_path, mode="direct_int8", width=width, length=length, grouped=grouped,
                                clusters=clusters, batch=batch, groups=groups, exact=8 if grouped else 4096)
    cache._convert_dtype(torch.bfloat16)
    cache.cos_cache = cache.cos_cache.to(rope_dtype)
    cache.sin_cache = cache.sin_cache.to(rope_dtype)
    for start in range(0, 64, 16):
        pos = torch.arange(start, start + 16, device="cuda") + 257 * torch.arange(batch, device="cuda")[:, None]
        k = torch.randn(batch, groups, 16, 128, device="cuda", dtype=torch.bfloat16)
        cache.route_and_flush_batch(k, torch.randn_like(k), pos, positions_host=pos.tolist(),
                                    span_ends=[[True] * 16 for _ in range(batch)])
    cache.recent_count = 3
    cache.recent_k[:, :, :3].normal_()
    cache.recent_v[:, :, :3].normal_()
    ladder_rows = cache.K_max * cache.L_alloc * cache.B
    assert ladder_rows > 512
    if not grouped:
        assert ladder_rows % 32 != 0  # The decode tile crosses the ladder/exact boundary.
        assert cache.alpha_pos.shape == (batch, cache.alpha_exact_tokens)
        assert 0 < cache.alpha_count < cache.alpha_exact_tokens
        cache.alpha_valid[0, cache.alpha_count - 1] = False
    # This row exercises the log-mass term immediately before the exact pool.
    top = (0, 0, -1, -1, -1)
    cache.level_w[top] = 9
    cache.level_v[top].fill_(64)
    cache.level_v_scale[top].fill_(0.03125)
    from litgpt.log_kv_pack import pack_mid_kv
    plan = cache._semantic_attention_plan()
    fresh = torch.randn(batch, 17, groups, 128, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    expected_pack = pack_mid_kv(cache, plan, fresh, fresh, 136, backend="torch")
    actual_pack = pack_mid_kv(cache, plan, fresh, fresh, 136, backend="triton")
    for actual, expected in zip(actual_pack, expected_pack):
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=1e-5)
    heads = groups * (2 if grouped else 4)
    for queries, tokens, causal in ((1, 1, 1), (1, 2, 0), (4, 4, 4), (5, 5, 5), (17, 17, 17)):
        q = torch.randn(batch, heads, queries, 128, dtype=torch.bfloat16, device="cuda")
        k = fresh[:, :, :tokens]
        v = torch.randn_like(k)
        cache.semantic_pack_backend = "torch"
        expected = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, second_order_scale=0, causal_tail=causal, reuse_prefix=True)
        cache.semantic_pack_backend = "triton"
        from litgpt import log_kv_int8_attention
        with patch.object(log_kv_int8_attention, "attention", wraps=log_kv_int8_attention.attention) as fused:
            actual = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, second_order_scale=0, causal_tail=causal, reuse_prefix=True)
        assert fused.call_count == int(queries <= 4)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    # A caller-supplied plan may hide rows that the physical ladder still contains.
    idx, anchors, counts, live = cache._semantic_attention_plan()
    plan = (idx, anchors, counts, torch.zeros_like(live))
    q, k, v = q[:, :, :1], k[:, :, :1], v[:, :, :1]
    cache.semantic_pack_backend = "torch"
    expected = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0, attention_plan=plan)
    for backend in ("torch", "triton"):
        cache.semantic_pack_backend = backend
        actual = log_kv_chunk_attention(cache, q, k, v, 128**-0.5, 0, attention_plan=plan, reuse_prefix=True)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("mode", ["direct", "direct_int8"])
@pytest.mark.parametrize("grouped", [False, True])
def test_prefill_pipeline_matches_inline_flush(mode, tmp_path, grouped):
    pytest.importorskip("triton")
    from unused.check_route_overlap import check_prefill_pipeline

    budgets = None
    if grouped:
        budgets = tmp_path / "budgets.json"
        budgets.write_text("[[6,10],[10,6]]")
    check_prefill_pipeline("cuda", mode=mode, group_budgets_path=budgets)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_simulated_int8_unstable_row_is_rounded_again():
    pytest.importorskip("triton")
    from litgpt.log_kv_updates_triton import round_int8_groups, round_rows

    keys = torch.zeros(9, 128, dtype=torch.bfloat16, device="cuda")
    keys[-1, :2] = torch.tensor([132., 138.], dtype=keys.dtype, device=keys.device)
    values = keys.clone()
    reference = keys.clone()
    dirty = torch.zeros(9, dtype=torch.bool, device=keys.device)
    dirty[-1] = True
    for _ in range(3):
        round_int8_groups(reference)
        round_rows(keys, values, dirty)
        torch.testing.assert_close(keys, reference, rtol=0, atol=0)
        torch.testing.assert_close(values, reference, rtol=0, atol=0)
    assert not dirty.any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped", [False, True], ids=["shared", "grouped"])
def test_alpha_pool_checkpoint_rebuild_matches_gradients(device, tmp_path, monkeypatch, grouped):
    monkeypatch.setenv("LOGKV_REPLAY_VERIFY", "1")
    budgets = tmp_path / "budgets.json"
    budgets.write_text("[[6,10]]")
    torch.manual_seed(221)
    config = Config(block_size=96, n_layer=1, n_embd=256, n_head=2, n_query_groups=2,
                    padded_vocab_size=32, rotary_percentage=1.)
    baseline = GPT(config).to(device)
    replay = deepcopy(baseline)
    ids = torch.randint(32, (1, 65), device=device)
    for model in (baseline, replay):
        model.set_alpha_span_boundary_ids([0, 4, 7])
        model.enable_log_kv_training(batch_size=1, device=torch.device(device), train_block=16, allocate_second_order=False,
            B=128, B_prime=2, recent_size=16, semantic_flush_granularity=16, second_order_scale=0.,
            semantic_clusters=True, cluster_k_max=2, semantic_anchor_mode="post_rope_mean",
            alpha_exact_tokens=8, alpha_span_max_tokens=2, beta_adaptive_merge=True,
            gamma_level0_reinsert=True, gamma_level_slack=0, storage_bits=8, budget_mode="direct",
            sink_tokens=2, shared_tier=True, group_budgets_path=str(budgets) if grouped else None,
            semantic_replay_updates=True)
        if model is replay:
            apply_activation_checkpointing(model, check_fn=lambda m: isinstance(m, Block))
            enable_logkv_checkpoint_replay(model, Block, offload_inputs=True)
        model(ids).square().mean().backward()
    for reference, actual in zip(baseline.parameters(), replay.parameters()):
        torch.testing.assert_close(actual.grad, reference.grad, atol=0, rtol=0)
