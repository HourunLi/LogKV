"""Stage 2A: stateful dual-routing counterfactual simulator for SemanticLogKV.

Set ``LOGKV_DUAL_ROUTE_DIR`` to activate. For a configurable subset of layers
and KV groups, this maintains *independent* routing + compression state for a
few routing policies ("arms"), all consuming the same incoming flush
activations, and measures the realised post-RoPE reconstruction distortion of
each arm's assignment. The central output is

    R2 = E_post(C_post) / E_post(C_pre),

the ratio of post-RoPE key reconstruction energy under post-RoPE routing vs.
pre-RoPE routing, at a matched K_max budget and fixed ``post_rope_mean``
storage. This is the actual test the Stage 1 geometry probe cannot answer.

Arms (initial):
  * ``PROD`` -- pre-RoPE routing WITH the temporal penalty and the production
    radius; a reference whose occupancy is compared to the real cache
    (equivalence check) to gauge how representative the simulator is.
  * ``S1``   -- pre-RoPE routing, temporal penalty OFF (= C_pre).
  * ``S3``   -- post-RoPE routing, temporal penalty OFF (= C_post).
  Calibrated-radius arms (S2/S4) are added once calibration lands.

Faithfulness to production (verified against log_kv_cache.py):
  * routing centroid = running mean of the arm's routing keys; with
    ``seg_gap_max`` unset (-> inf) there are no new segments, so n_eff == count
    and the centroid is exactly ``sum/count``;
  * the winner/direct decision uses semantic + optional temporal cost; orphan
    FPS seeding and nearest-assignment use the SEMANTIC distance only
    (``torch.cdist(x, mu)`` in ``_semantic_route_orphans_fast``);
  * frozen centroids within a flush; up to ``K_max`` clusters; no reclamation.

State is accumulator-only -- per cluster we keep sum / sum-of-squares of the
pre-RoPE key, the post-RoPE key and the value, plus the count and position
hi/lo. Reconstruction energy uses the identity

    sum_i ||x_i - mu||^2 = sum_i ||x_i||^2 - ||sum_i x_i||^2 / n ,

so nothing per-token is stored and the per-cluster reductions are a single
batched op (no per-cluster synchronisation). Each flush is released after the
accumulators are updated; no full-length activation trace is materialised and
no state is added to normal inference.

Env knobs:
  * ``LOGKV_DUAL_ROUTE_DIR``    -- output directory (activates the simulator)
  * ``LOGKV_DUAL_ROUTE_LAYERS`` -- comma list of layer indices (first-seen
    order) or "all"; default "0,8,16,24,32".
  * ``LOGKV_DUAL_ROUTE_GROUPS`` -- comma list of KV-group indices or "all".

Aggregate with::  python -m litgpt.log_kv_dual_route_sim <dir>
"""

from __future__ import annotations

import json
import os

import torch

from litgpt.log_kv_position import materialize_anchor_keys

_ENV_DIR = "LOGKV_DUAL_ROUTE_DIR"
_ARMS = ("PROD", "S1", "S3")
_PRE_SPACE = {"PROD": True, "S1": True, "S3": False}    # True = route in pre-RoPE space
_TEMPORAL = {"PROD": True, "S1": False, "S3": False}
_ZERO_EPS = 1e-6
_sim = None


def _dual_route_sim():
    global _sim
    out_dir = os.environ.get(_ENV_DIR)
    if not out_dir:
        return None
    if _sim is None:
        _sim = DualRouteSim(out_dir)
    return _sim


def _parse_set(env_val, name):
    if env_val is None or env_val.strip().lower() == "all":
        return None  # all
    return {int(x) for x in env_val.split(",") if x.strip() != ""}


class _ArmState:
    """Accumulator-only per-(layer, group, arm) cluster state on `dev`."""

    def __init__(self, K, dk, dv, dev):
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float64)
        self.alive = torch.zeros(K, device=dev, dtype=torch.bool)
        self.cnt = z(K)
        self.sum_kp, self.sumsq_kp = z(K, dk), z(K)   # pre-RoPE key
        self.sum_kt, self.sumsq_kt = z(K, dk), z(K)   # post-RoPE key (storage space)
        self.sum_v, self.sumsq_v = z(K, dv), z(K)     # value
        self.p_hi = torch.full((K,), -1.0, device=dev, dtype=torch.float64)
        self.p_lo = torch.full((K,), float("inf"), device=dev, dtype=torch.float64)

    def mu_route(self, pre: bool):
        s = self.sum_kp if pre else self.sum_kt
        return s / self.cnt.clamp_min(1.0).unsqueeze(-1)


def _energy(sum_v, sumsq, cnt):
    """Batched within-cluster reconstruction energy, zero where empty."""
    e = sumsq - (sum_v * sum_v).sum(-1) / cnt.clamp_min(1.0)
    return e.clamp_min(0.0) * (cnt > 0)


def _reference_seed_r2(cache, b, g, alive):
    # Each simulated arm (or mirror) has its own pre-flush state.
    warm = getattr(cache, "semantic_lambda_seed_warm", None)
    factor = getattr(cache, "semantic_lambda_seed", cache.cluster_lambda_rel)
    if warm is not None and bool(alive.any()):
        factor = warm
    return factor * float(cache.s_h[b, g])


def _decide_assign(xr, mu0, alive0, p_hi0, pos, *, r2, seg_eta, seg_g0, temporal,
                   seed_stop=False, return_diag=False, historical=False, seed_r2=None):
    """Pure one-transfer attach decision for a single (batch, group) lane.

    Mirrors production's ``_semantic_attach_plan_torch`` / ``_semantic_existing_assignments``
    (log_kv_cache.py): frozen nearest-cluster joins with the semantic (+ optional
    temporal) cost and the semantic admission test, farthest-point seeds for up to
    ``n_free`` new clusters, then nearest live-or-seed cluster (semantic only) for
    the remaining orphans. No caller state is mutated -- ``mu0`` / ``alive0`` are
    cloned, so the same kernel serves the simulator's stateful arms and the
    read-only equivalence probe (which injects production's current centroids).

    Returns ``assign`` [T] long (cluster per token, -1 only if K==0), the list of
    opened cluster ids, and -- when ``return_diag`` -- a dict the equivalence probe
    uses to classify disagreements by the margin of the decision that diverged:
    ``s_winner``, ``direct``, ``winner``, ``stage`` (0 direct / 1 seed / 2 nearest),
    ``mu_final`` (post-seed centroids), ``cover_by_slot`` (opened cluster -> FPS
    coverage), and ``n_live``.
    """
    dev = xr.device
    T = xr.size(0)
    mu = mu0.clone()
    alive = alive0.clone()
    assign = torch.full((T,), -1, device=dev, dtype=torch.long)
    live = alive.nonzero(as_tuple=False).flatten()
    s_winner = torch.full((T,), float("inf"), device=dev, dtype=xr.dtype)
    if live.numel() > 0:
        sem = torch.cdist(xr, mu[live]).square()        # [T, nlive] semantic distance
        cost = sem
        if temporal:
            gap = (pos[:, None] - p_hi0[live][None, :]).clamp_min(0.0)
            cost = sem + seg_eta * (gap / (gap + seg_g0))
        wj = cost.argmin(-1)
        s_winner = sem.gather(1, wj[:, None]).squeeze(1)
        winner = live[wj]
        direct = s_winner <= r2
    else:
        direct = torch.zeros(T, dtype=torch.bool, device=dev)
        winner = torch.full((T,), -1, device=dev, dtype=torch.long)

    # Orphans in position order: FPS seeding (novelty-first, running-min), then
    # nearest-assign. Seed clusters open locally so later orphans can join them.
    orph = (~direct).nonzero(as_tuple=False).flatten()
    orph = orph[torch.argsort(pos[orph], stable=True)]
    free = (~alive).nonzero(as_tuple=False).flatten()
    n_open = int(min(free.numel(), orph.numel()))
    opened = []
    if n_open >= 1:
        xo = xr[orph]
        nov = s_winner[orph] if live.numel() > 0 else xo.square().sum(-1)
        prior = sem[orph].amin(-1) if historical and live.numel() else None
        picks = [int((prior if prior is not None else nov).argmax())]
        cover = [float("inf")]                           # first seed always opens
        dist = (xo - xo[picks[0]]).square().sum(-1)
        if prior is not None:
            cover[0] = float(prior[picks[0]])
            dist = torch.minimum(dist, prior)
        for _ in range(n_open - 1):
            dist[picks[-1]] = -float("inf")
            nxt = int(dist.argmax())
            cover.append(float(dist[nxt]))
            picks.append(nxt)
            dist = torch.minimum(dist, (xo - xo[nxt]).square().sum(-1))
        if seed_stop or historical:
            # coverage is non-increasing -> this keeps a prefix (production parity)
            kept = [(p, cv) for p, cv in zip(picks, cover) if cv > (r2 if seed_r2 is None else seed_r2)]
            picks = [p for p, _ in kept]
            cover = [cv for _, cv in kept]
        open_slots = free[:len(picks)].tolist()
        for j, c in zip(picks, open_slots):
            assign[orph[j]] = c
            alive[c] = True
            mu[c] = xr[orph[j]]                          # provisional seed centroid
            opened.append(c)
        picks_t = torch.tensor(picks, device=dev, dtype=torch.long)
        seeded = torch.zeros(orph.numel(), dtype=torch.bool, device=dev)
        seeded[picks_t] = True
        rest = orph[~seeded]
    else:
        rest = orph

    if rest.numel() > 0:
        live2 = alive.nonzero(as_tuple=False).flatten()
        if live2.numel() > 0:
            d2 = torch.cdist(xr[rest], mu[live2]).square()
            assign[rest] = live2[d2.argmin(-1)]

    assign[direct] = winner[direct]
    if not return_diag:
        return assign, opened
    # Per-token decision stage (0 direct / winner, 1 FPS seed, 2 nearest-assign),
    # the post-seed centroids (so distance to any final cluster -- existing OR a
    # seed -- is ||xr - mu_final[c]||^2), and each opened cluster's FPS coverage
    # (for the seed-stop boundary test). The equivalence probe uses these to
    # classify a disagreement by the margin of the decision that actually diverged.
    stage = torch.full((T,), 2, device=dev, dtype=torch.long)
    stage[direct] = 0
    cover_by_slot = {}
    if opened:
        seed_tokens = orph[torch.tensor(picks, device=dev, dtype=torch.long)]
        stage[seed_tokens] = 1
        cover_by_slot = {int(c): float(cv) for c, cv in zip(open_slots, cover)}
    diag = {"s_winner": s_winner, "direct": direct, "winner": winner,
            "stage": stage, "mu_final": mu, "cover_by_slot": cover_by_slot,
            "n_live": int(live.numel())}
    return assign, opened, diag


def _apply_update(st, assign, kp, xt, vv, pos):
    """Scatter one flush's assigned tokens into the accumulator state (uniform;
    seeds counted once, like production's final commit)."""
    dev = assign.device
    valid = assign >= 0
    cl = assign[valid]
    st.cnt.index_add_(0, cl, torch.ones(cl.numel(), device=dev, dtype=torch.float64))
    st.sum_kp.index_add_(0, cl, kp[valid]); st.sumsq_kp.index_add_(0, cl, kp[valid].square().sum(-1))
    st.sum_kt.index_add_(0, cl, xt[valid]); st.sumsq_kt.index_add_(0, cl, xt[valid].square().sum(-1))
    st.sum_v.index_add_(0, cl, vv[valid]); st.sumsq_v.index_add_(0, cl, vv[valid].square().sum(-1))
    st.p_hi.scatter_reduce_(0, cl, pos[valid], reduce="amax", include_self=True)
    st.p_lo.scatter_reduce_(0, cl, pos[valid], reduce="amin", include_self=True)


class DualRouteSim:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self._rank = os.environ.get("RANK", "0")
        self._fh = open(os.path.join(out_dir, f"dual_route_rank{self._rank}.jsonl"), "a", buffering=1)
        self._layers = _parse_set(os.environ.get("LOGKV_DUAL_ROUTE_LAYERS", "0,8,16,24,32"), "layers")
        if self._layers is None and os.environ.get("LOGKV_DUAL_ROUTE_LAYERS", "").strip().lower() != "all":
            self._layers = {0, 8, 16, 24, 32}
        self._groups = _parse_set(os.environ.get("LOGKV_DUAL_ROUTE_GROUPS"), "groups")
        self._layer_ids: dict[int, int] = {}
        self._seq: dict[int, int] = {}
        self._flush_in_seq: dict[int, int] = {}
        self._last_maxpos: dict[int, int] = {}
        self._state: dict[tuple, _ArmState] = {}   # (layer, g, arm) -> _ArmState
        self._errored = False

    def _layer_id(self, cache) -> int:
        key = id(cache)
        if key not in self._layer_ids:
            self._layer_ids[key] = len(self._layer_ids)
        return self._layer_ids[key]

    @torch.no_grad()
    def observe_flush(self, cache, k_raw, v, positions, positions_host) -> None:
        try:
            self._observe(cache, k_raw, v, positions)
        except Exception as exc:
            if not self._errored:
                self._errored = True
                self._fh.write(json.dumps({"error": repr(exc)}) + "\n")

    def _observe(self, cache, k_raw, v, positions) -> None:
        layer = self._layer_id(cache)
        if self._layers is not None and layer not in self._layers:
            return
        B, G, T, dk = k_raw.shape
        dv = v.shape[-1]
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        dev = k_raw.device
        K = cache.K_max
        lam = float(cache.cluster_lambda_rel)
        seg_eta = float(cache.seg_eta)
        seg_g0 = float(cache.seg_g0)
        seed_stop = bool(getattr(cache, "semantic_seed_stop", False))

        # sequence / reset detection (shared logic with Stage 1)
        minp, maxp = int(positions.min()), int(positions.max())
        if layer not in self._last_maxpos or minp <= self._last_maxpos[layer]:
            self._seq[layer] = self._seq.get(layer, -1) + 1
            self._flush_in_seq[layer] = 0
            for key in [k for k in self._state if k[0] == layer]:
                del self._state[key]  # reset arm states (key is (layer, b, g, arm))
        else:
            self._flush_in_seq[layer] += 1
        self._last_maxpos[layer] = maxp
        seq_id, flush_in_seq = self._seq[layer], self._flush_in_seq[layer]

        # post-RoPE keys at each token's own position (storage space; shared by arms)
        anchors = positions[:, None, :, None].expand(B, G, T, 1)
        xt_all = materialize_anchor_keys(k_raw.float(), anchors, cache.cos_cache,
                                         cache.sin_cache, cache.rope_n_elem).squeeze(-2)  # [B,G,T,dk]

        for b in range(B):
            for g in range(G):
                if self._groups is not None and g not in self._groups:
                    continue
                kp = k_raw[b, g].to(torch.float64)      # [T, dk] pre-RoPE
                xt = xt_all[b, g].to(torch.float64)     # [T, dk] post-RoPE
                vv = v[b, g].to(torch.float64)          # [T, dv]
                pos = positions[b].to(torch.float64)    # [T]
                r2 = lam * float(cache.s_h[b, g])
                cache_active = int(cache.alive[b, g].sum())
                for arm in _ARMS:
                    key = (layer, b, g, arm)   # batch index included
                    st = self._state.get(key)
                    if st is None:
                        st = self._state[key] = _ArmState(K, dk, dv, dev)
                    rec = self._route_update(
                        st, arm, kp, xt, vv, pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                        K=K, seed_stop=seed_stop, historical=getattr(cache, "_historical", False),
                        seed_r2=_reference_seed_r2(cache, b, g, st.alive))
                    rec.update(rank=self._rank, layer=layer, b=b, g=g, arm=arm, seq=seq_id,
                               flush=flush_in_seq, n_tokens=int(T), max_pos=maxp, r2=r2,
                               cache_active=(cache_active if arm == "PROD" else -1))
                    self._fh.write(json.dumps(rec) + "\n")

    def _route_update(self, st, arm, kp, xt, vv, pos, *, r2, seg_eta, seg_g0, K, seed_stop=False,
                      historical=False, seed_r2=None) -> dict:
        pre = _PRE_SPACE[arm]
        temporal = _TEMPORAL[arm]
        xr = kp if pre else xt                      # routing keys for this arm
        # Pre-flush occupancy: the sim observes before production routes this
        # flush, so cache.alive is also pre-flush -> compare these two.
        active_before = int(st.alive.sum())

        # Shared pure kernel: decide every token's cluster against the frozen
        # pre-flush centroids (the same code the equivalence probe runs against
        # production's current centroids), then scatter the accumulator update.
        assign, opened = _decide_assign(
            xr, st.mu_route(pre), st.alive, st.p_hi, pos,
            r2=r2, seg_eta=seg_eta, seg_g0=seg_g0, temporal=temporal, seed_stop=seed_stop,
            historical=historical, seed_r2=seed_r2)
        for c in opened:
            st.alive[c] = True
        _apply_update(st, assign, kp, xt, vv, pos)

        # 5) metrics (cumulative over the sequence)
        alivef = st.alive
        e_post = _energy(st.sum_kt, st.sumsq_kt, st.cnt)
        e_pre = _energy(st.sum_kp, st.sumsq_kp, st.cnt)
        e_v = _energy(st.sum_v, st.sumsq_v, st.cnt)
        E_post, E_pre, E_V = float(e_post.sum()), float(e_pre.sum()), float(e_v.sum())
        active = int(alivef.sum())
        cnt_alive = st.cnt[alivef]
        total = float(cnt_alive.sum())
        if total > 0:
            p = cnt_alive / cnt_alive.sum()
            eff_clusters = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))
        else:
            eff_clusters = 0.0
        span = (st.p_hi - st.p_lo)[alivef]
        span = span[span >= 0]
        mu_n2 = (st.mu_route(pre)[alivef].square().sum(-1).mean() if active > 0 else torch.zeros((), device=xr.device))
        # phase-cancellation: clusters with ~zero pre-RoPE spread but positive post-RoPE spread
        phase = int(((e_pre <= _ZERO_EPS) & (e_post > _ZERO_EPS) & alivef).sum())
        return {
            "E_post_K": E_post, "E_pre_K": E_pre, "E_V": E_V,
            "active": active, "eff_clusters": eff_clusters,
            "span_mean": float(span.float().mean()) if span.numel() else 0.0,
            "span_max": float(span.max()) if span.numel() else 0.0,
            "centroid_norm2": float(mu_n2), "phase_cancel_clusters": phase,
            "tokens_total": total, "active_before": active_before,
        }


# ----------------------------------------------------------------------------
# Aggregation CLI
# ----------------------------------------------------------------------------

def _aggregate(out_dir: str) -> None:
    import glob
    from collections import defaultdict

    import re
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "dual_route_rank*.jsonl"))):
        m = re.search(r"dual_route_rank(.+)\.jsonl$", os.path.basename(path))
        file_rank = m.group(1) if m else "0"
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    print(f"[warn] simulator error recorded: {r['error']}")
                    continue
                r.setdefault("rank", file_rank)  # recover rank for older records
                rows.append(r)
    if not rows:
        print(f"no dual-route records in {out_dir}")
        return

    # Keep the final flush of each full sample identity (rank, layer, b, g, seq,
    # arm): its cumulative energies. Pooling later preserves every sample so one
    # sequence cannot overwrite another.
    final = {}
    for r in rows:
        k = (r.get("rank", "0"), r["layer"], r["b"], r["g"], r["seq"], r["arm"])
        if k not in final or r["flush"] > final[k]["flush"]:
            final[k] = r

    # Equivalence check: PROD arm pre-flush occupancy vs the real cache's
    # pre-flush occupancy, over every flush (both are pre-flush, no off-by-one).
    print("== equivalence (PROD arm vs production cache, per flush, pre-routing) ==")
    diffs = [(r["active_before"] - r["cache_active"]) for r in rows
             if r["arm"] == "PROD" and r["cache_active"] >= 0 and "active_before" in r]
    if diffs:
        import statistics
        exact = sum(1 for d in diffs if d == 0)
        print(f"  flushes={len(diffs)}  exact_active_match={exact}/{len(diffs)}  "
              f"mean_active_diff={statistics.mean(diffs):+.3f}  max|diff|={max(abs(d) for d in diffs)}")
        print("  (large drift => simulator centroids diverge from production's "
              "top-tier merges; interpret arm DIFFERENCES, not absolute occupancy)")

    # Group finals by full sample identity, then keep only COMPLETE, MATCHED
    # S1/S3 pairs (both arms present, same final flush and token count). Pooling
    # a ratio of summed energies over matched pairs cannot be skewed by an
    # unpaired or truncated sample.
    samples = defaultdict(dict)                      # (rank,layer,b,g,seq) -> {arm: final}
    for (rank, layer, b, g, seq, arm), r in final.items():
        samples[(rank, layer, b, g, seq)][arm] = r

    def matched(ad):
        if not {"S1", "S3"} <= ad.keys():
            return False
        s1, s3 = ad["S1"], ad["S3"]
        return s1["flush"] == s3["flush"] and abs(s1["tokens_total"] - s3["tokens_total"]) < 0.5

    pools = defaultdict(lambda: defaultdict(list))   # (layer,g) -> arm -> [finals]
    excluded = 0
    for (rank, layer, b, g, seq), ad in samples.items():
        if matched(ad):
            for arm in ("S1", "S3", "PROD"):
                if arm in ad:
                    pools[(layer, g)][arm].append(ad[arm])
        else:
            excluded += 1

    print(f"\n== cluster-SSE distortion by (layer, group): pooled E_post_K and R2_cluster ==")
    print(f"   matched S1/S3 pairs pooled; excluded (incomplete/mismatched) = {excluded}")
    print(f"{'layer':>6} {'g':>3}  {'E_post[PROD]':>13} {'E_post[S1]':>12} {'E_post[S3]':>12} "
          f"{'R2_cluster':>10} {'phaseS1':>8} {'act S1/S3':>11} {'pairs':>6}")
    r2_pooled = []
    for (layer, g) in sorted(pools):
        a = pools[(layer, g)]
        if not {"S1", "S3"} <= a.keys():
            continue
        s1 = sum(x["E_post_K"] for x in a["S1"])
        s3 = sum(x["E_post_K"] for x in a["S3"])
        r2c = s3 / s1 if s1 > 0 else float("nan")
        r2_pooled.append(r2c)
        eprod = sum(x["E_post_K"] for x in a.get("PROD", []))
        phase = sum(x["phase_cancel_clusters"] for x in a["S1"])
        act1 = max(x["active"] for x in a["S1"])
        act3 = max(x["active"] for x in a["S3"])
        print(f"{layer:>6} {g:>3}  {eprod:>13.4g} {s1:>12.4g} {s3:>12.4g} {r2c:>10.4g} "
              f"{phase:>8} {act1:>4}/{act3:<6} {len(a['S1']):>6}")

    per_sample = []
    for ad in samples.values():
        if matched(ad) and ad["S1"]["E_post_K"] > 0:
            per_sample.append(ad["S3"]["E_post_K"] / ad["S1"]["E_post_K"])
    if r2_pooled:
        import statistics
        okp = [x for x in r2_pooled if x == x]
        print(f"\nR2_cluster = E_post(C_post)/E_post(C_pre) [cluster-SSE]: "
              f"pooled-by-(layer,group) mean={statistics.mean(okp):.4f} median={statistics.median(okp):.4f}")
        if per_sample:
            ps = sorted(per_sample)
            print(f"per-sample paired ratios: n={len(ps)} min={ps[0]:.4f} "
                  f"median={statistics.median(ps):.4f} max={ps[-1]:.4f}")
    print("\nCAVEAT (review point 1): E_post_K is CLUSTER-level SSE -- a single centroid"
          " per cluster. The real ladder keeps multiple summaries per cluster, so the"
          " realized distortion is E_ladder = E_cluster - between-summary variance."
          " R2_cluster flatters post-RoPE routing (it optimizes this very geometry);"
          " the decisive test is R2_ladder, on realized merges (next increment).")
    print("Reminder: fixed-input counterfactual -- winners still need a small"
          " end-to-end eval, since changing routing changes downstream activations.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_dual_route_sim <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
