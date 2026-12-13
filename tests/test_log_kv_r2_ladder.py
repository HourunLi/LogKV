"""Regression tests for log_kv_r2_ladder (review pts 2-3): the raw Ward SSE
increment (not the normalized copy-pool score), matched-sample pooling that
never overwrites across sequences/ranks, and the step-A ladder-reproduction
contract (LadderStateSummary / compare_ladder_states / synthetic_fixture_spec)."""

import numpy as np
import pytest

pytest.importorskip("torch")

from litgpt.log_kv_r2_ladder import (
    LadderDistortionReport,
    LadderStateSummary,
    SummaryRecord,
    agglomerate_ward,
    capture_ladder_state,
    cluster_inertia,
    compare_ladder_states,
    count_merges,
    inject_assignment,
    pool_r2_ladder,
    reconstruction_sse,
    synthetic_fixture_spec,
    ward_increment,
)


def test_ward_increment_is_raw_sse_not_normalized_score():
    # masses (2,3): scaling inputs (0,1)->(0,10) must scale the raw increment 100x
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([1.0]))) - 1.2) < 1e-9
    assert abs(float(ward_increment(2.0, 3.0, np.array([0.0]), np.array([10.0]))) - 120.0) < 1e-9


def test_ward_increment_equals_W_times_reducer_shift():
    # the reducer's shift underweights by the merged mass W: dE = W*shift
    rng = np.random.default_rng(0)
    for _ in range(200):
        wi, wj = rng.uniform(1, 50, size=2)
        xi, xj = rng.normal(size=4), rng.normal(size=4)
        W = wi + wj
        shift = (wi * wj / W**2) * float(((xi - xj) ** 2).sum())
        dE = float(ward_increment(wi, wj, xi, xj))
        assert abs(dE - W * shift) < 1e-9 * max(1.0, abs(dE))


def _rep(arm, seq, e, tok=10, flush=3, rank="0"):
    return LadderDistortionReport(arm=arm, layer=8, b=0, g=0, seq=seq, rank=rank,
                                  n_tokens=tok, final_flush=flush, ladder_sse_k=e)


def test_pool_matches_samples_across_sequences():
    # two samples S1=[100,100], S3=[50,150] -> pooled 200/200 = 1.0 (not 1.5/0.5)
    for order in ([0, 1], [1, 0]):
        s1, s3 = {0: 100.0, 1: 100.0}, {0: 50.0, 1: 150.0}
        reps = []
        for s in order:
            reps += [_rep("S1", s, s1[s]), _rep("S3", s, s3[s])]
        out = pool_r2_ladder(reps)
        assert abs(out["by_layer_group"]["8,0"]["R2_ladder"] - 1.0) < 1e-9
        assert out["matched"] == 2 and out["excluded"] == 0
        assert out["per_sample_ratios"] == [0.5, 1.5]


def test_pool_excludes_incomplete_and_mismatched():
    reps = [_rep("S1", 0, 100.0), _rep("S3", 0, 50.0),           # matched
            _rep("S1", 1, 100.0),                                # S3 missing
            _rep("S1", 2, 100.0), _rep("S3", 2, 50.0, tok=11)]   # token-count mismatch
    out = pool_r2_ladder(reps)
    assert out["matched"] == 1 and out["excluded"] == 2


def test_pool_distinguishes_ranks():
    reps = [_rep(a, 0, 100.0, rank=rk) for rk in ("0", "1") for a in ("S1", "S3")]
    assert pool_r2_ladder(reps)["matched"] == 2


# --- step A: ladder-reproduction contract ----------------------------------

def _state(**kw):
    base = dict(alive_count=5, private_occupancy=3, shared_occupancy=2,
                masses=(10, 7, 4, 2, 1),
                merge_ops=(("private", 1, 1), ("shared", 2, 3)),
                ward_k=12.5, ward_v=8.0)
    base.update(kw)
    return LadderStateSummary(**base)


def test_compare_match_is_permutation_and_orientation_robust():
    # a PROD-driven shadow reproduces production exactly; mass order, merge-op
    # order and merge orientation (w_i<->w_j) must not matter, and ward is within tol
    a = _state()
    b = _state(masses=(1, 2, 4, 7, 10),
               merge_ops=(("shared", 3, 2), ("private", 1, 1)),
               ward_k=12.5 + 1e-9)
    assert compare_ladder_states(a, b)["match"] is True


def test_compare_flags_each_mismatch_kind():
    a = _state()
    assert "alive_count" in compare_ladder_states(a, _state(alive_count=6))["diffs"]
    occ = compare_ladder_states(a, _state(private_occupancy=4, shared_occupancy=1))["diffs"]
    assert "private_occupancy" in occ and "shared_occupancy" in occ
    assert "masses" in compare_ladder_states(a, _state(masses=(10, 7, 4, 2, 99)))["diffs"]
    d = compare_ladder_states(a, _state(
        merge_ops=(("private", 1, 1), ("shared", 2, 3), ("shared", 1, 4))))["diffs"]
    assert "merge_ops" in d and d["merge_ops"]["only_shadow"]
    assert "ward_k" in compare_ladder_states(a, _state(ward_k=99.0))["diffs"]
    assert "ward_v" in compare_ladder_states(a, _state(ward_v=99.0))["diffs"]


def test_compare_catches_the_unit_square_vector_counterexample():
    # Four corners of a unit square, pairable horizontally or vertically. BOTH
    # pairings give the same summary masses, the same merge-mass pairs, and the
    # same total Ward SSE -- yet the stored summary vectors differ. A mass/Ward
    # -only check (the previous contract) wrongly reports a match; comparing the
    # per-summary vectors/ownership must catch it.
    common = dict(alive_count=1, private_occupancy=0, shared_occupancy=2, masses=(2, 2),
                  merge_ops=(("shared", 1, 1), ("shared", 1, 1)), ward_k=1.0, ward_v=1.0)
    horizontal = LadderStateSummary(summaries=(
        SummaryRecord(0, 1, (0, 1), 2, 0, 1, 1, (0.5, 0.0), (0.5, 0.0)),
        SummaryRecord(0, 1, (2, 3), 2, 2, 3, 5, (0.5, 1.0), (0.5, 1.0))), **common)
    vertical = LadderStateSummary(summaries=(
        SummaryRecord(0, 1, (0, 3), 2, 0, 3, 3, (0.0, 0.5), (0.0, 0.5)),
        SummaryRecord(0, 1, (1, 2), 2, 1, 2, 3, (1.0, 0.5), (1.0, 0.5))), **common)
    # mass/merge/ward are identical -> the old contract would PASS
    assert sorted(horizontal.masses) == sorted(vertical.masses)
    assert horizontal.ward_k == vertical.ward_k and horizontal.merge_ops == vertical.merge_ops
    # the strengthened contract catches the different partition / content
    assert compare_ladder_states(horizontal, vertical)["match"] is False
    # same partition but a single perturbed stored vector -> caught by vectors
    bug = LadderStateSummary(summaries=(
        SummaryRecord(0, 1, (0, 1), 2, 0, 1, 1, (0.9, 0.0), (0.5, 0.0)),
        SummaryRecord(0, 1, (2, 3), 2, 2, 3, 5, (0.5, 1.0), (0.5, 1.0))), **common)
    d = compare_ladder_states(horizontal, bug)["diffs"]
    assert "summary_vectors" in d and "summary_membership" not in d


def test_oracle_ward_identity_matches_direct_sse_any_order():
    # Sum of ward increments over ANY binary agglomeration == within-cluster SSE.
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(2, 9))
        pts, w = rng.normal(size=(n, 5)), rng.uniform(1, 5, size=n)
        inertia = cluster_inertia(pts, w)
        for _ in range(3):
            order, nxt, pairs = list(range(n)), n, []
            rng.shuffle(order)
            cur = order[:]
            while len(cur) > 1:
                a, b = cur.pop(), cur.pop(0)
                pairs.append((a, b)); cur.append(nxt); nxt += 1
            assert abs(agglomerate_ward(pts, w, pairs) - inertia) < 1e-9 * max(1.0, inertia)


def test_oracle_reconstruction_decomposition_is_exact():
    rng = np.random.default_rng(2)
    pts, w = rng.normal(size=(6, 4)), rng.uniform(1, 3, size=6)
    mu = (w[:, None] * pts).sum(0) / w.sum()
    mu_hat = mu + 0.1  # a stand-in quantized mean
    lhs = reconstruction_sse(pts, w, mu_hat)
    rhs = cluster_inertia(pts, w) + w.sum() * float(((mu - mu_hat) ** 2).sum())
    assert abs(lhs - rhs) < 1e-9 * max(1.0, lhs)


def test_synthetic_fixture_spec_uses_corrected_overflow_mechanism():
    spec = synthetic_fixture_spec(seed=7)
    ck, wl = spec["cache_kwargs"], spec["workload"]
    # production shared-tier constructor constraints are preserved
    assert ck["shared_tier"] is True and ck["cluster_k_max"] == 2
    assert ck["budget_mode"] == "direct_int8" and ck["beta_adaptive_merge"] is True
    assert ck["gamma_level0_reinsert"] is True and ck["gamma_level_slack"] == 0
    assert ck["semantic_anchor_mode"] == "post_rope_mean"
    # overflow is forced by a NARROW ladder + many archive ops, NOT by n_latent>K
    assert ck["B_prime"] <= 8 and wl["n_flush"] >= 40
    assert "n_latent" not in wl
    assert spec["model_kwargs"]["block_size"] >= wl["n_flush"] * wl["tokens_per_flush"]


# --- step A on a real CPU cache (reuses production make_model) ----------------

def _run_fixture(n_flush=None, seed=0, retain=True):
    """Build the real cache from synthetic_fixture_spec and drive injected flushes
    (all tokens -> cluster 0). Returns (cache, retained_k, retained_v, counts)."""
    import torch

    from test_log_kv_copy_pool import make_model

    spec = synthetic_fixture_spec(seed=seed)
    ck, mk, wl = spec["cache_kwargs"], spec["model_kwargs"], spec["workload"]
    n_flush = n_flush or wl["n_flush"]
    T, dim, G = wl["tokens_per_flush"], wl["head_dim"], wl["n_groups"]
    model = make_model("cpu", ck["copy_pool_tokens"], block_size=mk["block_size"],
                       B=ck["B"], B_prime=ck["B_prime"])
    cache = model.transformer.h[0].attn.kv_cache
    torch.manual_seed(seed)
    proto_k = torch.zeros(dim); proto_k[0] = 8.0
    proto_v = torch.zeros(dim); proto_v[1] = 5.0
    # The K ladder stores POST-RoPE keys (materialized at each token's own
    # position), while V is stored raw; retain each member in the space its
    # summary is stored in, so the oracle compares like with like.
    rk = {g: {} for g in range(G)}
    rv = {g: {} for g in range(G)}
    with count_merges() as counts:
        for f in range(n_flush):
            start = f * T
            pos = torch.arange(start, start + T)
            k_raw = torch.zeros(1, G, T, dim)
            v = torch.zeros(1, G, T, dim)
            assign = np.zeros((G, T), dtype=np.int64)  # every token -> cluster 0
            for g in range(G):
                k_raw[0, g] = proto_k + 0.05 * torch.randn(T, dim)
                v[0, g] = proto_v + 0.05 * torch.randn(T, dim)
            if retain:
                for g in range(G):
                    kt = cache._ladder_token_keys(k_raw[0, g], pos)  # post-RoPE (K storage space)
                    for t in range(T):
                        rk[g][start + t] = kt[t].detach().clone()
                        rv[g][start + t] = v[0, g, t].clone()
            inject_assignment(cache, assign, k_raw, v, pos)
    return cache, rk, rv, dict(counts)


def test_fixture_exercises_private_shared_and_nonsingleton_merges():
    _, _, _, counts = _run_fixture(retain=False)
    # explicitly assert all three merge kinds the review asked for actually fire
    assert counts["private"] > 10, counts        # repeated private (Beta) merges
    assert counts["shared"] > 5, counts           # repeated shared-tier merges
    assert counts["shared_nonsingleton"] > 0, counts  # non-singleton <-> non-singleton


def test_ladder_reproduction_is_exact_including_vectors():
    # Two caches driven by the SAME explicit assignment must reproduce each other
    # exactly -- occupancy, masses, AND dequantized summary vectors / ownership.
    cache_a, rk_a, _, _ = _run_fixture(seed=0)
    cache_b, rk_b, _, _ = _run_fixture(seed=0)
    for g in range(cache_a.n_groups):
        sa = capture_ladder_state(cache_a, rk_a[g].keys(), b=0, g=g)
        sb = capture_ladder_state(cache_b, rk_b[g].keys(), b=0, g=g)
        res = compare_ladder_states(sa, sb)
        assert res["match"] is True, res["diffs"]
        assert sa.shared_occupancy > 3  # a non-trivial ladder was built


def test_membership_recovery_is_verified_and_consistent():
    # capture_ladder_state raises if recovery fails; here it must succeed and the
    # recovered members must be a disjoint partition with exact masses.
    cache, rk, _, _ = _run_fixture(seed=1)
    state = capture_ladder_state(cache, rk[0].keys(), b=0, g=0)
    seen = []
    for rec in state.summaries:
        assert len(rec.members) == int(round(rec.w))      # verified in capture, re-checked
        assert sum(rec.members) == rec.sum_wp
        seen.extend(rec.members)
    assert len(seen) == len(set(seen))                      # disjoint across summaries


def _sequential_pairs(n):
    pairs, cur, nxt = [], list(range(n)), n
    while len(cur) > 1:
        a, b = cur.pop(0), cur.pop(0)
        pairs.append((a, b)); cur.append(nxt); nxt += 1
    return pairs


def test_oracle_int8_discrepancy_on_real_summaries():
    # For each surviving (merged) summary, in BOTH the K (post-RoPE) and V (raw)
    # stored spaces: the unquantized inertia must equal the Ward accounting, the
    # dequantized stored vector must BE the members' mean within int8 error, and
    # realized SSE = inertia + storage(quant) term (>= inertia). K and V are kept
    # separate throughout.
    cache, rk, rv, _ = _run_fixture(seed=2)
    g = 0
    state = capture_ladder_state(cache, rk[g].keys(), b=0, g=g)
    checked = 0
    for space, retained, vec_of in (("K", rk, lambda r: r.vec_k), ("V", rv, lambda r: r.vec_v)):
        worst_mu_err = 0.0
        total_inertia = total_realized = 0.0
        for rec in state.summaries:
            if rec.w < 2:       # singletons carry only quantization, no merge inertia
                continue
            members = np.stack([retained[g][p].numpy() for p in rec.members])
            w = np.ones(len(rec.members))
            mu = members.mean(0)
            mu_hat = np.asarray(vec_of(rec))
            inertia = cluster_inertia(members, w)
            realized = reconstruction_sse(members, w, mu_hat)
            # Ward accounting identity on the actual members (unquantized reference)
            assert abs(agglomerate_ward(members, w, _sequential_pairs(len(members))) - inertia) \
                < 1e-6 * max(1.0, inertia)
            worst_mu_err = max(worst_mu_err, float(np.abs(mu - mu_hat).max()))
            assert realized >= inertia - 1e-9      # int8 storage only adds distortion
            total_inertia += inertia
            total_realized += realized
            if space == "K":
                checked += 1
        # the stored summary is the members' mean up to int8 error (keys ~8 scale)
        assert worst_mu_err < 0.2, (space, worst_mu_err)
        # realized reconstruction >= unquantized inertia; the surplus is the quant term
        assert total_realized >= total_inertia - 1e-9
    assert checked > 0
