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


class DualRouteSim:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        rank = os.environ.get("RANK", "0")
        self._fh = open(os.path.join(out_dir, f"dual_route_rank{rank}.jsonl"), "a", buffering=1)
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

        # sequence / reset detection (shared logic with Stage 1)
        minp, maxp = int(positions.min()), int(positions.max())
        if layer not in self._last_maxpos or minp <= self._last_maxpos[layer]:
            self._seq[layer] = self._seq.get(layer, -1) + 1
            self._flush_in_seq[layer] = 0
            for (ly, g, arm) in [k for k in self._state if k[0] == layer]:
                del self._state[(ly, g, arm)]  # reset arm states for the new sequence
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
                    key = (layer, g, arm)
                    st = self._state.get(key)
                    if st is None:
                        st = self._state[key] = _ArmState(K, dk, dv, dev)
                    rec = self._route_update(
                        st, arm, kp, xt, vv, pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0, K=K)
                    rec.update(layer=layer, b=b, g=g, arm=arm, seq=seq_id, flush=flush_in_seq,
                               n_tokens=int(T), max_pos=maxp, r2=r2,
                               cache_active=(cache_active if arm == "PROD" else -1))
                    self._fh.write(json.dumps(rec) + "\n")

    def _route_update(self, st, arm, kp, xt, vv, pos, *, r2, seg_eta, seg_g0, K) -> dict:
        pre = _PRE_SPACE[arm]
        temporal = _TEMPORAL[arm]
        xr = kp if pre else xt                      # routing keys for this arm
        T = xr.size(0)
        # Pre-flush occupancy: the sim observes before production routes this
        # flush, so cache.alive is also pre-flush -> compare these two.
        active_before = int(st.alive.sum())
        assign = torch.full((T,), -1, device=xr.device, dtype=torch.long)

        # 1) existing-cluster winner / direct decision (semantic [+ temporal])
        live = st.alive.nonzero(as_tuple=False).flatten()
        s_winner = torch.full((T,), float("inf"), device=xr.device, dtype=torch.float64)
        if live.numel() > 0:
            mu = st.mu_route(pre)[live]             # [nlive, dk]
            sem = torch.cdist(xr, mu).square()      # [T, nlive] semantic distance
            cost = sem
            if temporal:
                gap = (pos[:, None] - st.p_hi[live][None, :]).clamp_min(0.0)
                cost = sem + seg_eta * (gap / (gap + seg_g0))
            wj = cost.argmin(-1)
            s_winner = sem.gather(1, wj[:, None]).squeeze(1)
            winner = live[wj]
            direct = s_winner <= r2
        else:
            direct = torch.zeros(T, dtype=torch.bool, device=xr.device)
            winner = torch.full((T,), -1, device=xr.device, dtype=torch.long)

        # 2) orphans: FPS seeding (semantic, novelty-first) then nearest-assign
        orph = (~direct).nonzero(as_tuple=False).flatten()
        orph = orph[torch.argsort(pos[orph], stable=True)]
        free = (~st.alive).nonzero(as_tuple=False).flatten()
        n_open = int(min(free.numel(), orph.numel()))
        opened = []
        if n_open >= 1:
            xo = xr[orph]
            nov = s_winner[orph] if live.numel() > 0 else xo.square().sum(-1)
            picks = [int(nov.argmax())]
            dist = (xo - xo[picks[0]]).square().sum(-1)
            for _ in range(n_open - 1):
                dist[picks[-1]] = -float("inf")
                nxt = int(dist.argmax())
                picks.append(nxt)
                dist = torch.minimum(dist, (xo - xo[nxt]).square().sum(-1))
            open_slots = free[:n_open].tolist()
            for j, c in zip(picks, open_slots):
                assign[orph[j]] = c
                st.alive[c] = True
                opened.append(c)
            # provisional centroids for opened clusters = their seed key (routing space)
            seed_tokens = orph[torch.tensor(picks, device=xr.device)]
            if pre:
                st.sum_kp[torch.tensor(open_slots, device=xr.device)] = xr[seed_tokens]
            else:
                st.sum_kt[torch.tensor(open_slots, device=xr.device)] = xr[seed_tokens]
            st.cnt[torch.tensor(open_slots, device=xr.device)] = 1.0
            seeded = torch.zeros(orph.numel(), dtype=torch.bool, device=xr.device)
            seeded[torch.tensor(picks, device=xr.device)] = True
            rest = orph[~seeded]
        else:
            rest = orph

        # remaining orphans -> nearest live cluster (semantic only), among alive now
        if rest.numel() > 0:
            live2 = st.alive.nonzero(as_tuple=False).flatten()
            if live2.numel() > 0:
                mu2 = st.mu_route(pre)[live2]
                d2 = torch.cdist(xr[rest], mu2).square()
                assign[rest] = live2[d2.argmin(-1)]
            # else: no clusters at all (free==0 and none alive) -- cannot happen when K>=1

        # 3) direct tokens
        assign[direct] = winner[direct]

        # reset the provisional single-token accumulators we seeded, so the
        # scatter below counts every token uniformly (seeds included).
        for c in opened:
            st.sum_kp[c] = 0.0; st.sum_kt[c] = 0.0; st.cnt[c] = 0.0

        # 4) apply accumulator updates for every assigned token (batched scatter)
        valid = assign >= 0
        cl = assign[valid]
        st.cnt.index_add_(0, cl, torch.ones(cl.numel(), device=xr.device, dtype=torch.float64))
        st.sum_kp.index_add_(0, cl, kp[valid]); st.sumsq_kp.index_add_(0, cl, kp[valid].square().sum(-1))
        st.sum_kt.index_add_(0, cl, xt[valid]); st.sumsq_kt.index_add_(0, cl, xt[valid].square().sum(-1))
        st.sum_v.index_add_(0, cl, vv[valid]); st.sumsq_v.index_add_(0, cl, vv[valid].square().sum(-1))
        st.p_hi.scatter_reduce_(0, cl, pos[valid], reduce="amax", include_self=True)
        st.p_lo.scatter_reduce_(0, cl, pos[valid], reduce="amin", include_self=True)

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

    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "dual_route_rank*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    print(f"[warn] simulator error recorded: {r['error']}")
                    continue
                rows.append(r)
    if not rows:
        print(f"no dual-route records in {out_dir}")
        return

    # Keep the final flush of each (layer, g, seq, arm): cumulative energies.
    final = {}
    for r in rows:
        k = (r["layer"], r["g"], r["seq"], r["arm"])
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

    # R2 and distortion summary per (layer, g), then averaged.
    print("\n== distortion by (layer, group): E_post_K cumulative, and R2 vs routing space ==")
    print(f"{'layer':>6} {'g':>3}  {'E_post[PROD]':>13} {'E_post[S1]':>12} {'E_post[S3]':>12} "
          f"{'R2=S3/S1':>9} {'phaseS1':>8} {'active S1/S3':>12}")
    by_lg = defaultdict(dict)
    for (layer, g, seq, arm), r in final.items():
        by_lg[(layer, g)][arm] = r  # last seq wins; fine for single-sequence runs
    r2_vals = []
    for (layer, g) in sorted(by_lg):
        a = by_lg[(layer, g)]
        if not {"S1", "S3"} <= a.keys():
            continue
        e1, e3 = a["S1"]["E_post_K"], a["S3"]["E_post_K"]
        r2 = e3 / e1 if e1 > 0 else float("nan")
        r2_vals.append(r2)
        eprod = a.get("PROD", {}).get("E_post_K", float("nan"))
        print(f"{layer:>6} {g:>3}  {eprod:>13.4g} {e1:>12.4g} {e3:>12.4g} {r2:>9.4g} "
              f"{a['S1']['phase_cancel_clusters']:>8} {a['S1']['active']:>5}/{a['S3']['active']:<6}")
    if r2_vals:
        import statistics
        ok = [x for x in r2_vals if x == x]
        print(f"\nR2 = E_post(C_post)/E_post(C_pre): mean={statistics.mean(ok):.4f}  "
              f"median={statistics.median(ok):.4f}  (<1 => post-RoPE routing reduces "
              f"post-RoPE reconstruction error)")
    print("\nReminder: this is a fixed-input counterfactual. Winners still need a "
          "small end-to-end eval -- changing routing changes downstream activations.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_dual_route_sim <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
