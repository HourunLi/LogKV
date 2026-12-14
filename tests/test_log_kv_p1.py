"""The mixed-lane test also runs under TRITON_INTERPRET=1 LOGKV_TRITON_CPU=1."""

import json
import os
from unittest.mock import patch

import pytest
import torch

from litgpt.log_kv_cache import LogStructuredKVCache


def cache(device="cpu", **kwargs):
    return LogStructuredKVCache(
        (1, 2, 128, 8),
        (1, 2, 128, 8),
        B=3,
        recent_size=4,
        device=device,
        dtype=torch.float32,
        semantic_clusters=True,
        cluster_k_max=3,
        allocate_second_order=False,
        semantic_flush_granularity=4,
        semantic_replay_updates=False,
        cos_cache=torch.ones(256, 8, device=device),
        sin_cache=torch.zeros(256, 8, device=device),
        rope_n_elem=8,
        **dict({"semantic_seed_mode": "historical_aware", "semantic_lambda_seed": 4.0}, **kwargs),
    )


def test_invalid():
    for params in (
        dict(semantic_lambda_seed=0.9),
        dict(semantic_lambda_seed=float("inf")),
        dict(semantic_lambda_seed_warm=0.9),
        dict(semantic_lambda_seed_warm=float("nan")),
        dict(semantic_seed_mode="legacy", semantic_lambda_seed_warm=1.75),
        dict(semantic_novelty_eps_abs=-1),
        dict(semantic_seed_mode="legacy", semantic_novelty_dispatch=True),
    ):
        with pytest.raises(ValueError):
            cache(**params)


def keys(device, x):
    t = torch.zeros(1, 2, 4, 8, device=device)
    t[0, 0, :, 0] = torch.tensor([x, 0, 1.5, 999.0])
    t[0, 1, :, 0] = torch.tensor([100, 0, 8, 999.0])
    return t


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    ],
)
def test_mixed_lanes(device, tmp_path, monkeypatch):
    monkeypatch.setenv("LOGKV_P1_DIR", str(tmp_path))
    prod = cache(device, semantic_novelty_dispatch=True)
    ref = cache(device)
    pos = torch.tensor([[8, 7, 9, 0]], device=device)
    host = pos.tolist()

    def decide(c, x):
        return c._semantic_attach_decide(keys(device, x), pos, host, [3])[0]

    # Empty lanes, then a partially occupied lane alongside a saturated one.
    assert (decide(prod, 0) == decide(ref, 0)).all()
    for c in [prod, ref]:
        for g, centers in enumerate([[0], [0, 1, 8]]):
            for j, center in enumerate(centers):
                x = torch.zeros(8, device=device)
                x[0] = center
                c._semantic_new_cluster(0, g, j, j, x, x, pos.new_tensor(j), record=False)
    for x, cluster in [(1.5, 0), (1.99999, 0), (2.0, 0), (2.001, 1)]:
        expected = decide(ref, x)
        with patch.object(prod, "_history_coverage", wraps=prod._history_coverage) as coverage:
            actual = decide(prod, x)
        assert actual.tolist() == expected.tolist() == [[[0, cluster, cluster, -1], [0, 2, 2, -1]]]
        assert coverage.call_count == cluster  # only a real opening needs the full planner
        row = json.loads((tmp_path / "dispatch.jsonl").read_text().splitlines()[-1])
        assert row["mixed"] and row["opened"] == cluster
        assert row["path"] == ("torch_fps_fallback" if cluster else "torch_no_fps")

    # In the full group, 0 is nearest but the more recent center 1 wins on cost.
    k = keys(device, 1.5)
    k[0, 1, 0, 0] = 0.4999
    actual = prod._semantic_attach_decide(k, pos, host, [3])[0]
    assert actual[0, 1, 1] == 1
    assert (actual == ref._semantic_attach_decide(k, pos, host, [3])[0]).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_warm_seed_uses_pre_flush_lane_state(device, tmp_path):
    from litgpt.log_kv_routing_diag import RoutingDiag
    from litgpt.log_kv_dual_route_sim import _reference_seed_r2

    k = torch.zeros(1, 2, 4, 8, device=device)
    k[:, :, 0, 0] = 1.5  # squared distance 2.25 lies between the two radii
    pos = torch.arange(4, device=device)[None]
    for fast in (False, True):
        c = cache(device, semantic_lambda_seed=3.0, semantic_lambda_seed_warm=1.75,
                  semantic_novelty_dispatch=fast)

        def decide():
            return c._semantic_attach_decide(k, pos, pos.tolist(), [4])[0].tolist()[0]

        assert decide() == [[0] * 4, [0] * 4]
        for g in range(2):
            zero = k[0, g, 1]
            c._semantic_new_cluster(0, g, 0, 0, zero, zero, pos[0, 0], record=False)
            assert decide()[g] == [1, 0, 0, 0]
            if g == 0:
                assert decide()[1] == [0] * 4
                diag = RoutingDiag(str(tmp_path / str(fast)))
                diag._observe(c, k, pos)
                diag._fh.close()
                with open(diag._path) as stream:
                    rows = [json.loads(line) for line in stream]
                assert [r["seed_r2"] for r in rows] == [1.75, 3.0]
                assert [r["active_after"] for r in rows] == [2, 1]
                assert [_reference_seed_r2(c, 0, j, c.alive[0, j]) for j in range(2)] == [1.75, 3.0]
        # Exactly at the warm radius: covered, no seed, even on the fast path.
        c.semantic_lambda_seed_warm = 2.25
        assert decide() == [[0] * 4, [0] * 4]


def test_compare_attach_uses_sorted_token_offsets_and_keeps_actual():
    from litgpt.log_kv_p1 import compare_attach

    actual = torch.tensor([[[1, 1, 1, 1, 0, -1]]], dtype=torch.int8)
    def plan(seeds=None, trace=None):
        if trace is not None:
            trace.update(winner=torch.zeros(1, 1, 6, dtype=torch.long),
                         direct=torch.tensor([[[False, True, True, False, True, False]]]),
                         nearest=torch.zeros(1, 1, 6, dtype=torch.long),
                         s_winner=torch.ones(1, 1, 6), prior=torch.ones(1, 1, 6),
                         cost=torch.tensor([.9, 1., float("inf")]).expand(1, 1, 6, 3),
                         distances=torch.tensor([.5, 1., float("inf")]).expand(1, 1, 6, 3))
        return torch.tensor([[[0, 0, 0, 2 if seeds != 0 else 0, 0, -1]]], dtype=torch.int8)

    def replay(details):
        details[:] = torch.tensor([1, 1, 1, .8, .91, .93, .7, .8])
        details[0, 0, 1:3, 1] = 0
        return actual

    positions = torch.tensor([[40, 50, 20, 30, 10, 999]])
    args = (actual.numpy(), positions.argsort().numpy(), torch.tensor([5]).numpy(), positions.numpy(),
            torch.tensor([[[True, True, False]]]).numpy(), torch.ones(1, 1), 1., 3.5)
    result = compare_attach(plan, replay, *args)
    assert result["reasons"] == dict(winner=1, admission=1, nearest=1, torch_opened=1)
    assert result["no_fps_mismatches"] == 1
    assert [r["pos"] for r in result["details"]] == [10, 20, 30, 40]
    assert actual.tolist() == [[[1, 1, 1, 1, 0, -1]]]
    json.dumps(result, allow_nan=False)
    unstable = compare_attach(plan, lambda details: actual + 1, *args)
    assert not unstable["replay_exact"] and not unstable["details"]


def test_triton_attach_trace_preserves_output():
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("requires CUDA or the Triton interpreter")
    from litgpt.log_kv_route_triton import attach_assign

    x = torch.zeros((1, 1, 4, 8), device=device)
    x[0, 0, :, 0] = torch.tensor([1.5, 0., 4., 999.], device=device)
    mu = torch.zeros((1, 1, 3, 8), device=device)
    mu[0, 0, 1, 0] = 4
    pos = torch.tensor([[8, 7, 9, 0]], device=device)
    args = (x, pos, torch.tensor([[1, 0, 2, 3]], device=device), torch.tensor([3], device=device),
            mu, torch.tensor([[[True, True, False]]], device=device),
            torch.zeros(1, 1, 3, dtype=torch.long, device=device), torch.ones(1, 1, device=device), 0., 2048., 1.)
    trace = torch.full((1, 1, 4, 8), -9., device=device)
    actual = attach_assign(*args, seed_lam=4.)
    observed = attach_assign(*args, seed_lam=4., details=trace)
    assert actual.tolist() == observed.tolist() == [[[0, 0, 1, -1]]]
    assert trace[0, 0, 1].tolist() == [0., 0., 0., 2.25, 2.25, 6.25, 2.25, 6.25]
    assert (trace[0, 0, 3] == -9).all()


def test_replay_does_not_replan():
    src, dst = [cache(semantic_novelty_dispatch=True) for _ in range(2)]
    src.begin_op_log()
    batches = []
    for i, x in enumerate([0.0, 1.5, 3.0]):
        k = torch.zeros(1, 2, 4, 8)
        k[..., 0] = x
        p = torch.arange(i * 4, i * 4 + 4).view(1, -1)
        batches.append((k, p))
        src.route_and_flush_batch(k, k, p, positions_host=p.tolist(), record_op_log=True)
        assert sum(src._semantic_alive[0][0]) == (2 if i == 2 else 1)
    log, lengths = src.take_op_log()
    for k, p in batches:
        with patch.object(dst, "_semantic_attach_decide", side_effect=AssertionError("replanned")):
            dst.route_and_flush_batch(
                k,
                k,
                p,
                positions_host=p.tolist(),
                replay_op_log=log,
                replay_op_log_len=lengths,
                replay_op_log_host=src._last_op_log_host,
            )
    for n, val in src.named_buffers():
        torch.testing.assert_close(val, dict(dst.named_buffers())[n], atol=0, rtol=0)


def test_calibration_grid_and_strict_replay():
    from logkv_p1 import estimate, validate

    rows = {}
    for s in range(2):
        for f in range(3):
            rows[0, 0, s, f] = dict(
                active_before=0 if not f else 24,
                cold_start=not f,
                n_tokens=128,
                K_max=24,
                seed_cover=[10.0] * 23,
                seeds_opened=24,
                s_winner_p50=1.0 + f if f else 999.0,
                s_winner_p25=1.0,
                s_winner_p75=9.0,
            )
    result = estimate(rows, [3, 3], 1, 1)
    assert result["s_h"] == [[2.5]]
    assert result["spread"][0]["across_iqr"] == 1.0
    assert result["spread"][0]["median_within_iqr"] == 8.0
    assert result["first_flush_only"]["4.0"]["mean_opened"] == 1
    assert result["first_flush_only"]["3.5"]["mean_opened"] == 24
    del rows[0, 0, 1, 2]
    with pytest.raises(ValueError):
        estimate(rows, [3, 3], 1, 1)
    for bad in [[], [[0.0]], [[float("nan")]], [[float("inf")]]]:
        with pytest.raises(ValueError):
            validate(bad, 1, 1)


def test_prod_shadow_real_commits(monkeypatch, tmp_path):
    from test_log_kv_copy_pool import make_model
    from litgpt.log_kv_r2_ladder import synthetic_fixture_spec
    from logkv_p1 import records, ladder

    monkeypatch.setenv("LOGKV_P1_SHADOW_LAYERS", "0")
    monkeypatch.setenv("LOGKV_P1_DIR", str(tmp_path))
    spec = synthetic_fixture_spec()
    ck, mk = spec["cache_kwargs"], spec["model_kwargs"]
    model = make_model(
        "cpu", ck["copy_pool_tokens"], block_size=mk["block_size"], B=ck["B"], B_prime=ck["B_prime"]
    )
    c = model.transformer.h[0].attn.kv_cache
    grid = {}
    for i in range(40):
        p = torch.arange(i * 24, i * 24 + 24)[None]
        k = torch.zeros(1, 2, 24, 128)
        k[:, :, ::2, 0] = 4.0
        c.route_and_flush_batch(k, k, p, positions_host=p.tolist())
        for g in range(2):
            grid[0, g, 0, i] = (i + 1) * 24
    rows = records(tmp_path, "shadow")
    assert len(rows) == 80 and any(r["shared"] for r in rows)
    report = ladder(tmp_path, grid)
    assert report["exact_flush_lanes"] == 80
    assert report["pooled_final"]["L0"]["mass"] == 1920
    for key in ("k", "v"):
        for row in rows:
            assert row[key + "_ideal"] + row[key + "_surplus"] == pytest.approx(row[key + "_realized"])
    with pytest.raises(ValueError):
        ladder(tmp_path, {})


def test_report_rejects_prompt_drift_and_assignment_mismatch(monkeypatch, tmp_path):
    import logkv_p1 as runner

    runner.write(
        tmp_path / "run.json",
        dict(arms=["C", "D"], calibration_hashes=["a" * 64], timing_only=False, shadow=True),
    )

    def prompt(arm, char):
        runner.write(tmp_path / arm / "prompts.jsonl", [])
        (tmp_path / arm / "prompts.jsonl").write_text(
            (json.dumps(dict(tokens=10, sha256=char * 64)) + "\n") * 2
        )

    prompt("C", "b")
    prompt("D", "c")
    simulated = dict(observed_mixed=1, observed_zero_open=1)
    monkeypatch.setattr(runner, "arm_report", lambda folder, arm, cfg: (simulated, [arm]))
    with pytest.raises(ValueError, match="prompt identity"):
        runner.report(tmp_path)
    prompt("D", "b")
    with pytest.raises(ValueError, match="assignment mismatch"):
        runner.report(tmp_path)
    monkeypatch.setattr(runner, "arm_report", lambda folder, arm, cfg: (simulated, ["matched"]))
    assert runner.report(tmp_path) == 0
    simulated["observed_mixed"] = 0
    assert runner.report(tmp_path) == 2
    prompt("C", "a")
    with pytest.raises(ValueError, match="reused"):
        runner.report(tmp_path)


def test_d_report_requires_real_partial_capacity_dispatch(tmp_path, monkeypatch):
    import logkv_p1 as runner

    probe = dict(verdict=True, coverage_verified=True, total=327680, exact=327680,
                 unexplained=0, by_reason=dict(nearest_tie=0))
    runner.write(tmp_path / "summary.json", dict(status="PASS", mirror_disagreements=0, flushes=[2, 2], probe=probe))
    cfg = dict(shadow=False, timing_only=False, attach=1.0, seed=3.0, scales=[[2.0] * 8 for _ in range(36)])
    events, base, dual = [], {}, {}
    for l in range(36):
        for seq in range(2):
            for f in range(2):
                events.append(
                    dict(
                        layer=l,
                        start=f * 2048,
                        valid=16384,
                        device="cuda:0",
                        interpreter=False,
                        assignment_sha256="1" * 64,
                        active_after=[[12] * 4 + [24] * 4],
                        lanes=8,
                        path="torch_no_fps" if f else "torch",
                        free=4 if f else 8,
                        zero_with_free=4 if f else 0,
                        mixed=bool(f),
                        opened=0 if f else 144,
                        decision_ms=0.5,
                    )
                )
                for g in range(8):
                    k = (l, g, seq, f)
                    n = events[-1]["active_after"][0][g]
                    base[k] = dict(
                        historical=True,
                        active_after=n,
                        min_pos=f * 2048,
                        max_pos=(f + 1) * 2048 - 1,
                        n_tokens=2048,
                        r2=2.0,
                        seed_r2=6.0,
                        admission_rate=0.25,
                    )
                    dual[k + ("PROD",)] = dict(active=n, eff_clusters=n * 0.5)
    monkeypatch.setattr(runner.smoke, "table", lambda path, *a, **kw: dual if path.name == "stage2a" else base)
    monkeypatch.setattr(
        runner, "records", lambda folder, name: events if name == "dispatch" else [dict(prefill_s=1)] * 2
    )
    summary, hashes = runner.arm_report(tmp_path, "D", cfg)
    assert len(hashes) == 144 and summary["observed_mixed"] == 10
    assert summary["growth"][-1]["observed_effective_fraction"] == 0.5
    events[1]["interpreter"] = True
    with pytest.raises(ValueError, match="CUDA"):
        runner.arm_report(tmp_path, "D", cfg)
