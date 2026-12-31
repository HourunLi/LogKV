import numpy as np
import pytest
import torch

from litgpt.log_kv_figure5_metrics import group_errors


@pytest.mark.parametrize("chunk", [1, 2, 8192])
def test_group_errors_against_dense_attention(chunk):
    rng = torch.Generator().manual_seed(14)

    def sample(n):
        return torch.randn(n, 4, generator=rng, dtype=torch.bfloat16)

    q = sample(6).reshape(2, 3, 4)
    k, v = sample(12), sample(12)
    pos = torch.tensor([0, 2, 3, 4, 6, 8])
    exact_k, exact_v = sample(3), sample(3)
    routes = []
    for index in (torch.tensor([0, 1, 0, 2, 1, 0]), torch.tensor([1, 0, 0, 1, 1, 0])):
        w = index.bincount()
        routes.append((sample(len(w)), sample(len(w)), w, index))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        results = group_errors(q, k, v, pos, exact_k, exact_v, *routes, chunk=chunk)

    def scores(keys):
        return q.double() @ keys.double().T / 2

    def output(logits, values):
        tail = scores(k[-3:]).masked_fill(torch.ones(3, 3).triu(1).bool(), -torch.inf)
        z = torch.cat((logits, scores(exact_k), tail), dim=-1)
        return z.softmax(-1) @ torch.cat((values, exact_v, v[-3:])).double()

    raw = scores(k[pos])
    reference = output(raw, v[pos])
    for route, result in zip(routes, results, strict=True):
        slot_k, slot_v, w, index = route
        masses, errors, numerator, denominator = result
        target = torch.stack([raw[..., index == i].logsumexp(-1) for i in range(len(w))], dim=-1)
        approx = scores(slot_k) + w.double().log()
        np.testing.assert_array_equal(masses, w.numpy())
        np.testing.assert_allclose(errors, (target - approx).abs().mean((0, 1)).numpy(), atol=1e-6)
        assert numerator == pytest.approx((output(approx, slot_v) - reference).square().sum().item())
        assert denominator == pytest.approx(reference.square().sum().item())


def test_empty_archive_zero_energy():
    q = torch.ones(2, 3, 4)
    k = torch.ones(5, 4)
    v = torch.zeros_like(k)
    pos = torch.empty(0, dtype=torch.long)
    empty = k[:0], v[:0], pos, pos
    for w, errors, numerator, denominator in group_errors(q, k, v, pos, k[:2], v[:2], empty, empty, chunk=1):
        assert w.shape == errors.shape == (0,)
        assert numerator == denominator == 0


def test_large_opposite_logits_with_zero_reference_energy():
    q = torch.tensor([[[1.0]]])
    k = torch.tensor([[1000.0], [-1000.0], [1000.0], [-1000.0], [0.0]])
    v = torch.zeros_like(k)
    route = k[:2], torch.ones(2, 1), torch.tensor([2, 2]), torch.tensor([0, 1, 0, 1])
    for _, errors, numerator, denominator in group_errors(q, k, v, torch.arange(4), k[:0], v[:0], route, route, chunk=1):
        np.testing.assert_allclose(errors, 0, atol=1e-5)
        assert numerator == 1
        assert denominator == 0


@torch.inference_mode()
def test_p3_replay_matches_production_gqa_and_dense_reference():
    from test_log_kv_figure4_trace import cache_for

    from litgpt.log_kv_cache import log_kv_chunk_attention
    from litgpt.log_kv_diag import _diag_dense
    from litgpt.log_kv_figure5_trace import PairedTrace

    rng = torch.Generator().manual_seed(19)
    cache = cache_for()
    # The fixture uses cos=1 and sin=0, so pre- and post-RoPE keys coincide.
    k, v = torch.randn(2, 1, 2, 164, 128, generator=rng)
    q = torch.randn(1, 8, 4, 128, generator=rng)
    with PairedTrace(cache, 160, 19) as trace:
        for start in range(0, 160, 8):
            block = slice(start, start + 8)
            cache.add_recent(k[:, :, block], v[:, :, block], k_raw=k[:, :, block], span_ends=[[False] * 8])
        scale = 128**-0.5
        prod = log_kv_chunk_attention(cache, q, k[:, :, 160:], v[:, :, 160:], scale, second_order_scale=0)
        for g, group in enumerate(trace.groups()):
            pos, exact_k, exact_v, *_ = group
            heads = slice(4 * g, 4 * (g + 1))
            reference = _diag_dense(
                q[:, heads],
                torch.cat((k[0, g, pos], exact_k))[None, None],
                torch.cat((v[0, g, pos], exact_v))[None, None],
                k[:, g:g + 1, 160:],
                v[:, g:g + 1, 160:],
                scale,
                layer=0,
            )
            left, _ = group_errors(q[0, heads], k[0, g], v[0, g], *group, chunk=17)
            assert left[2] == pytest.approx((prod[:, heads] - reference).square().sum().item(), rel=2e-6)
            assert left[3] == pytest.approx(reference.square().sum().item(), rel=2e-6)
