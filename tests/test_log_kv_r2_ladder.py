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
    base = dict(alive_count=5, private_ladder_occupancy=3, shared_tier_occupancy=2,
                copy_pool_occupancy=1, masses=(10, 7, 4, 2, 1),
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
    occ = compare_ladder_states(a, _state(private_ladder_occupancy=4, shared_tier_occupancy=1,
                                          copy_pool_occupancy=9))["diffs"]
    assert "private_ladder_occupancy" in occ and "shared_tier_occupancy" in occ
    assert "copy_pool_occupancy" in occ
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
    common = dict(alive_count=1, private_ladder_occupancy=0, shared_tier_occupancy=2,
                  copy_pool_occupancy=0, masses=(2, 2),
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

def _run_fixture(n_flush=None, seed=0, retain=True, interleave=False, on_flush=None):
    """Build the real cache from synthetic_fixture_spec and drive injected flushes.

    Returns ``(cache, rk, rv, amap, counts)`` where ``rk``/``rv`` map a position
    to its retained K (POST-RoPE, the K storage space) / V (raw) vector, and
    ``amap[g][pos]`` is that token's assigned cluster. By default every token goes
    to cluster 0; with ``interleave`` set, even positions -> cluster 0 and odd ->
    cluster 1 (two distinct key prototypes), so BOTH clusters stay alive and the
    shared tier holds summaries owned by different clusters (the decoupled-storage
    case). The single-cluster RNG stream is left byte-for-byte unchanged so the
    quant-magnitude oracle stays reproducible. ``on_flush(cache, f, rk, rv, amap)``
    (optional) is called after each committed flush, for per-flush invariants."""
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
    proto_k = torch.zeros(dim); proto_k[0] = 8.0        # cluster-0 key prototype
    proto_k1 = torch.zeros(dim); proto_k1[2] = 8.0      # cluster-1 key prototype
    proto_v = torch.zeros(dim); proto_v[1] = 5.0
    rk = {g: {} for g in range(G)}
    rv = {g: {} for g in range(G)}
    amap = {g: {} for g in range(G)}
    with count_merges() as counts:
        for f in range(n_flush):
            start = f * T
            pos = torch.arange(start, start + T)
            k_raw = torch.zeros(1, G, T, dim)
            v = torch.zeros(1, G, T, dim)
            assign = np.zeros((G, T), dtype=np.int64)
            for g in range(G):
                if interleave:
                    for t in range(T):
                        c = (start + t) % 2
                        assign[g, t] = c
                        k_raw[0, g, t] = (proto_k1 if c else proto_k) + 0.05 * torch.randn(dim)
                        v[0, g, t] = proto_v + 0.05 * torch.randn(dim)
                else:
                    k_raw[0, g] = proto_k + 0.05 * torch.randn(T, dim)
                    v[0, g] = proto_v + 0.05 * torch.randn(T, dim)
                if retain:
                    kt = cache._ladder_token_keys(k_raw[0, g], pos)  # post-RoPE (K storage space)
                    for t in range(T):
                        rk[g][start + t] = kt[t].detach().clone()
                        rv[g][start + t] = v[0, g, t].clone()
                        amap[g][start + t] = int(assign[g, t])
            inject_assignment(cache, assign, k_raw, v, pos)
            if on_flush is not None:
                on_flush(cache, f, rk, rv, amap)
    return cache, rk, rv, amap, dict(counts)


def test_fixture_exercises_private_shared_and_nonsingleton_merges():
    _, _, _, _, counts = _run_fixture(retain=False)
    # all three merge kinds fire, and the REALIZED parent count is distinguished
    # from the collector-invocation count (the invocation count badly undercounts
    # merges: one collect_beta call processes many parent groups).
    assert counts["private_parents"] > counts["private_invocations"], counts
    assert counts["private_parents"] > 1000, counts   # realized >=2-child private parents
    assert counts["shared"] > 5, counts               # repeated shared-tier merges
    assert counts["shared_nonsingleton"] > 0, counts  # both operands non-singleton


def test_ladder_reproduction_is_exact_including_vectors():
    # Two caches driven by the SAME explicit assignment must reproduce each other
    # exactly -- occupancy, masses, AND dequantized summary vectors / ownership.
    cache_a, rk_a, _, amap_a, _ = _run_fixture(seed=0)
    cache_b, rk_b, _, amap_b, _ = _run_fixture(seed=0)
    for g in range(cache_a.n_groups):
        sa = capture_ladder_state(cache_a, rk_a[g].keys(), amap_a[g], b=0, g=g)
        sb = capture_ladder_state(cache_b, rk_b[g].keys(), amap_b[g], b=0, g=g)
        res = compare_ladder_states(sa, sb)
        assert res["match"] is True, res["diffs"]
        assert sa.shared_tier_occupancy > 3  # a non-trivial shared tier was built


def test_membership_recovery_is_verified_and_consistent():
    # capture_ladder_state raises if recovery fails; here it must succeed and the
    # recovered members must be a disjoint partition with exact masses.
    cache, rk, _, amap, _ = _run_fixture(seed=1)
    state = capture_ladder_state(cache, rk[0].keys(), amap[0], b=0, g=0)
    seen = []
    for rec in state.summaries:
        assert len(rec.members) == int(round(rec.w))      # verified in capture, re-checked
        assert sum(rec.members) == rec.sum_wp
        seen.extend(rec.members)
    assert len(seen) == len(set(seen))                      # disjoint across summaries
    assert set(seen) == set(rk[0].keys())                   # and covering (no dropped store)


def _sequential_pairs(n):
    pairs, cur, nxt = [], list(range(n)), n
    while len(cur) > 1:
        a, b = cur.pop(0), cur.pop(0)
        pairs.append((a, b)); cur.append(nxt); nxt += 1
    return pairs


def test_oracle_int8_discrepancy_on_real_summaries():
    # Independent reconstruction-error oracle over the COMPLETE ladder (private +
    # shared tier, singletons included), keeping THREE distinct quantities apart:
    #   (a) the mathematical Ward identity on the EXACT (unquantized) members:
    #       sum of ward increments over any binary tree == within-summary inertia;
    #   (c) the REALIZED reconstruction SSE of the members against the FINAL stored
    #       (dequantized int8) summary -- always >= the inertia, the surplus being
    #       the storage(quant) term.
    # A third quantity -- (b) the incremental Ward residuals evaluated on the
    # actual QUANTIZED merge inputs -- is a separate measurement (it needs the
    # intermediate quantized merge means, which are not retained post hoc) and is
    # deliberately NOT conflated with (a) or (c) here. K (post-RoPE) and V (raw)
    # are kept separate throughout.
    cache, rk, rv, amap, _ = _run_fixture(seed=2)
    g = 0
    L = cache.level_w.shape[3]
    state = capture_ladder_state(cache, rk[g].keys(), amap[g], b=0, g=g)
    # the capture already enforces mass conservation; confirm the enumeration is
    # COMPLETE (the earlier by-level_count-only read missed the whole shared tier)
    assert state.shared_tier_occupancy > 0 and state.private_ladder_occupancy > 0
    assert sum(state.masses) == int(cache.n_total[0, g, 0])
    assert any(r.level == L - 1 for r in state.summaries)   # shared-tier summaries present
    assert any(r.w == 1 for r in state.summaries)           # singletons present

    bands = {"K": (55000.0, 67000.0, 1e-3), "V": (260.0, 340.0, (5e-3, 3e-2))}
    for space, retained, vec_of in (("K", rk, lambda r: r.vec_k), ("V", rv, lambda r: r.vec_v)):
        worst_mu_err = 0.0
        total_ideal = total_realized = 0.0
        for rec in state.summaries:
            members = np.stack([retained[g][p].numpy() for p in rec.members])
            w = np.ones(len(rec.members))
            mu_hat = np.asarray(vec_of(rec))
            ideal = cluster_inertia(members, w) if rec.w > 1 else 0.0
            realized = reconstruction_sse(members, w, mu_hat)
            if rec.w > 1:
                # (a) Ward identity on the actual (unquantized) members
                assert abs(agglomerate_ward(members, w, _sequential_pairs(len(members)))
                           - ideal) < 1e-6 * max(1.0, ideal)
                worst_mu_err = max(worst_mu_err, float(np.abs(members.mean(0) - mu_hat).max()))
            assert realized >= ideal - 1e-9     # (c) int8 storage only adds distortion
            total_ideal += ideal
            total_realized += realized
        lo, hi, surplus_spec = bands[space]
        surplus_frac = (total_realized - total_ideal) / total_ideal
        assert lo < total_ideal < hi, (space, total_ideal)
        assert total_realized >= total_ideal - 1e-9
        assert worst_mu_err < 0.2, (space, worst_mu_err)
        if isinstance(surplus_spec, tuple):
            assert surplus_spec[0] < surplus_frac < surplus_spec[1], (space, surplus_frac)
        else:
            assert surplus_frac < surplus_spec, (space, surplus_frac)
    # the decisive qualitative finding: int8 storage barely perturbs the (large,
    # RoPE-spread) K ladder but materially inflates the compact V ladder.


def test_shared_tier_is_enumerated_and_mass_conserved():
    # The shared TOP tier is stored DECOUPLED from level_count: its slots live on
    # level L-1 and are indexed by tier_cluster, so a by-level_count-only read
    # misses them entirely. Here (single cluster) the tier carries the bulk of the
    # archived mass -- 800 of 960 -- which an incomplete enumeration would drop.
    cache, rk, _, amap, _ = _run_fixture(seed=0)
    g = 0
    L = cache.level_w.shape[3]
    state = capture_ladder_state(cache, rk[g].keys(), amap[g], b=0, g=g)
    shared_mass = sum(r.w for r in state.summaries if r.level == L - 1)
    private_mass = sum(r.w for r in state.summaries if r.level < L - 1)
    n_total = int(cache.n_total[0, g, 0])
    # every tagged top-tier slot is enumerated (none dismissed as "stale")
    assert state.shared_tier_occupancy == int((cache.tier_cluster[0, g] >= 0).sum())
    assert shared_mass == 800 and private_mass == 160       # the audit split
    assert shared_mass + private_mass == n_total == 960     # conservation
    # a level_count-only read would have captured only the 160 private mass and
    # silently dropped the 800-token shared tier -- the bug this guards against.
    assert private_mass < n_total


def test_interleaved_two_cluster_membership_is_cluster_filtered():
    # even positions -> cluster 0, odd -> cluster 1. A summary's [p_lo, p_hi] range
    # now spans positions owned by BOTH clusters, so recovering members by range
    # alone folds in the wrong cluster's tokens; filtering by assigned cluster is
    # required. capture_ladder_state must still reconcile per summary AND globally
    # (disjoint + covering + per-cluster mass == n_total) for every group.
    cache, rk, _, amap, _ = _run_fixture(seed=0, interleave=True)
    assert int(cache.alive[0, 0].sum()) == 2                # both clusters live
    for g in range(cache.n_groups):
        state = capture_ladder_state(cache, rk[g].keys(), amap[g], b=0, g=g)
        for c in range(2):
            got = sum(r.w for r in state.summaries if r.cluster == c)
            assert got == int(cache.n_total[0, g, c]) > 0   # per-cluster conservation
        members = [p for r in state.summaries for p in r.members]
        assert len(members) == len(set(members)) == len(rk[g])   # disjoint + covering
        # the shared tier is owned by a MIX of logical clusters (decoupled storage:
        # one physical row holds slots of different owners)
        tier_owners = {int(c) for c in cache.tier_cluster[0, g].tolist() if c >= 0}
        assert tier_owners == {0, 1}
        # WITHOUT the cluster filter, the range recovery is inconsistent for at
        # least one summary, so the verified capture raises rather than feed the
        # oracle a wrong membership.
        with pytest.raises(ValueError):
            capture_ladder_state(cache, rk[g].keys(), None, b=0, g=g)


def test_conservation_holds_after_every_flush():
    # The disjoint + covering + per-cluster-mass==n_total invariant is checked
    # incrementally, AFTER EVERY flush (not just at the end): capture raises if it
    # is ever violated, so the whole interleaved run completing is the assertion.
    seen = {"flushes": 0}

    def check(cache, f, rk, rv, amap):
        for g in range(cache.n_groups):
            # decode_vectors off: this guards membership conservation, not content
            st = capture_ladder_state(cache, rk[g].keys(), amap[g], b=0, g=g,
                                      decode_vectors=False)
            archived = sum(int(cache.n_total[0, g, c]) for c in range(cache.level_w.shape[2]))
            assert sum(st.masses) == archived == len(rk[g])
        seen["flushes"] += 1

    _run_fixture(seed=0, n_flush=48, interleave=True, on_flush=check)
    assert seen["flushes"] == 48
