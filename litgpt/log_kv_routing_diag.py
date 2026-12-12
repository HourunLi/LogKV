"""Opt-in, read-only routing diagnostics for SemanticLogKV (Stage 1).

Set ``LOGKV_ROUTING_DIAG_DIR`` to a writable directory to record, per flush and
per (layer, KV group), the lightweight statistics that gate the post-RoPE
routing investigation:

  * admission rate under the current pre-RoPE radius ``r2 = lambda_rel * s_h``;
  * the semantic-distance (``s_winner``) distribution vs. that threshold;
  * a policy-free nearest-neighbour calibration target (what ``s_h`` "should" be);
  * the farthest-point seed-coverage trajectory, and how many seeds an opt-in
    seed-stop would keep;
  * cluster occupancy and the flush at which all K_max slots are first alive;
  * attach position gaps (``pos - p_hi`` of the cost-winner);
  * the within-flush co-assignment distortion of the *current* cost-winner
    grouping, measured in BOTH the pre-RoPE routing space and the post-RoPE
    storage space (the mismatch magnitude).

Nothing here runs unless the env var is set. When set it only *reads* cache
state -- the real routing decision comes from the cache's own
``_semantic_existing_assignments`` so it cannot drift from production -- and
appends JSON lines. It never mutates routing/compression state, so evaluation
behaviour is unchanged. Streaming: each flush is summarised and released; the
full activation trace is never materialised.

Scope: this stage measures the *current* (pre-RoPE) routing only. The post-RoPE
counterfactual needs an independent post-RoPE centroid state (rotating a stored
pre-RoPE centroid to a token's position returns the pre-RoPE distance, because
RoPE is orthogonal), which is Stage 2.

Aggregate a run with::

    python -m litgpt.log_kv_routing_diag <dir>
"""

from __future__ import annotations

import json
import os

import torch

from litgpt.log_kv_position import materialize_anchor_keys

_ENV_DIR = "LOGKV_ROUTING_DIAG_DIR"
_NN_SAMPLE = 512  # cap for the O(n^2) nearest-neighbour calibration stat
_diag = None


def _routing_diag():
    """Return the process-wide collector if LOGKV_ROUTING_DIAG_DIR is set, else None."""
    global _diag
    out_dir = os.environ.get(_ENV_DIR)
    if not out_dir:
        return None
    if _diag is None:
        _diag = RoutingDiag(out_dir)
    return _diag


def _q(t: torch.Tensor, qs) -> list[float]:
    if t.numel() == 0:
        return [float("nan")] * len(qs)
    quant = torch.quantile(t.float(), torch.tensor(qs, device=t.device, dtype=torch.float32))
    return [float(x) for x in quant.tolist()]


class RoutingDiag:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        rank = os.environ.get("RANK", "0")
        self._path = os.path.join(out_dir, f"routing_diag_rank{rank}.jsonl")
        self._fh = open(self._path, "a", buffering=1)
        self._layer_ids: dict[int, int] = {}
        self._flush_idx: dict[int, int] = {}          # layer -> flush counter
        self._first_full: dict[tuple, int] = {}       # (layer, b, g) -> flush when all K_max alive
        self._errored = False

    def _layer_id(self, cache) -> int:
        key = id(cache)
        if key not in self._layer_ids:
            self._layer_ids[key] = len(self._layer_ids)  # first-seen order == layer order
        return self._layer_ids[key]

    @torch.no_grad()
    def observe_flush(self, cache, k_raw, positions, positions_host) -> None:
        """Summarise one flush batch. Never raises into the eval path."""
        try:
            self._observe(cache, k_raw, positions)
        except Exception as exc:  # a diagnostic must not break evaluation
            if not self._errored:
                self._errored = True
                self._fh.write(json.dumps({"error": repr(exc)}) + "\n")

    def _observe(self, cache, k_raw, positions) -> None:
        layer = self._layer_id(cache)
        flush = self._flush_idx.get(layer, 0)
        self._flush_idx[layer] = flush + 1

        # Ground-truth routing decision, computed by the cache itself.
        winner, s_winner, direct = cache._semantic_existing_assignments(k_raw, positions)
        B, G, T, d = k_raw.shape
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        x = k_raw.float()  # pre-RoPE routing keys
        # Post-RoPE keys at each token's own position (the post_rope_mean storage space).
        anchors = positions[:, None, :, None].expand(B, G, T, 1)
        xt = materialize_anchor_keys(x, anchors, cache.cos_cache, cache.sin_cache,
                                     cache.rope_n_elem).squeeze(-2).float()

        K_max = cache.K_max
        lam = float(cache.cluster_lambda_rel)
        for b in range(B):
            for g in range(G):
                w = winner[b, g]            # [T] in [0, K_max)
                sw = s_winner[b, g].float()  # [T] semantic distance to cost-winner
                dr = direct[b, g].bool()     # [T] admitted by the radius
                xb, xtb = x[b, g], xt[b, g]  # [T, d]
                r2 = lam * float(cache.s_h[b, g])
                alive = cache.alive[b, g].bool()
                active = int(alive.sum())
                if active >= K_max and (layer, b, g) not in self._first_full:
                    self._first_full[(layer, b, g)] = flush

                # Attach gap: how far (in position) a token is from its cost-winner's
                # most-recent member -- the "merge position gap".
                phi = cache.p_hi_c[b, g].float()  # [K_max]
                gap = (positions[b].float() - phi[w]).clamp_min(0.0)

                # Policy-free local calibration target: nearest-neighbour squared
                # distance among the raw keys (no clustering). Low percentile ~ the
                # typical "same-content" distance that s_h ought to track.
                n = xb.size(0)
                if n >= 2:
                    sel = torch.randperm(n, device=xb.device)[:_NN_SAMPLE] if n > _NN_SAMPLE else torch.arange(n, device=xb.device)
                    xs = xb[sel]
                    dmat = torch.cdist(xs, xs, compute_mode="donot_use_mm_for_euclid_dist").square()
                    dmat.fill_diagonal_(float("inf"))
                    nn = dmat.min(dim=-1).values
                    nn_p10, nn_p25 = _q(nn, [0.10, 0.25])
                else:
                    nn_p10 = nn_p25 = float("nan")

                # Farthest-point seed-coverage trajectory over the orphans, mirroring
                # _semantic_route_orphans_fast. cover[j] is the squared distance of
                # seed j to the nearest earlier seed; seed-stop keeps seeds while
                # cover > r2. cover[0] is +inf (the first seed always opens).
                free = max(0, K_max - active)
                orph_idx = torch.nonzero(~dr, as_tuple=False).flatten()
                seeds_opened = 0
                seeds_kept_if_stop = 0
                cover_med = float("nan")
                if free > 0 and orph_idx.numel() > 0:
                    xo = xb[orph_idx]              # [O, d]
                    swo = sw[orph_idx]            # novelty == s_winner
                    n_seed = min(free, xo.size(0))
                    first = int(swo.argmax())
                    picks = [first]
                    cover = [float("inf")]
                    dist = (xo - xo[first]).square().sum(-1)
                    for _ in range(n_seed - 1):
                        dist[picks[-1]] = -float("inf")
                        nxt = int(dist.argmax())
                        cover.append(float(dist[nxt]))
                        picks.append(nxt)
                        dist = torch.minimum(dist, (xo - xo[nxt]).square().sum(-1))
                    cover_t = torch.tensor(cover)
                    seeds_opened = len(picks)
                    seeds_kept_if_stop = int((cover_t > r2).sum())
                    if cover_t.numel() > 1:
                        cover_med = float(cover_t[1:].median())

                # Within-flush co-assignment distortion of the cost-winner grouping
                # (all tokens, as if force-assigned -- the steady-state regime once
                # K_max is full). Measured in pre-RoPE and post-RoPE space; the ratio
                # is the routing/storage mismatch magnitude.
                e_pre = e_post = 0.0
                n_pairs = 0
                for c in torch.unique(w).tolist():
                    m = w == c
                    if int(m.sum()) >= 2:
                        xc, xtc = xb[m], xtb[m]
                        e_pre += float((xc - xc.mean(0)).square().sum())
                        e_post += float((xtc - xtc.mean(0)).square().sum())
                        n_pairs += int(m.sum())

                sw_p = _q(sw, [0.10, 0.50, 0.90])
                gap_p = _q(gap, [0.50, 0.90])
                mu_norm2 = (float(cache.centroid[b, g][alive].float().square().sum(-1).mean())
                            if active > 0 else float("nan"))
                rec = {
                    "layer": layer, "flush": flush, "b": b, "g": g,
                    "n_tokens": int(T), "n_orphan": int((~dr).sum()),
                    "admission_rate": float(dr.float().mean()),
                    "r2": r2,
                    "s_winner_p10": sw_p[0], "s_winner_p50": sw_p[1], "s_winner_p90": sw_p[2],
                    "key_norm2": float(xb.square().sum(-1).mean()),
                    "centroid_norm2": mu_norm2,
                    "nn_p10": nn_p10, "nn_p25": nn_p25,
                    "active_clusters": active, "K_max": int(K_max),
                    "first_full_flush": self._first_full.get((layer, b, g), -1),
                    "attach_gap_p50": gap_p[0], "attach_gap_p90": gap_p[1],
                    "seeds_opened": seeds_opened, "seeds_kept_if_stop": seeds_kept_if_stop,
                    "seed_cover_med": cover_med,
                    "coassign_energy_pre": e_pre, "coassign_energy_post": e_post,
                    "coassign_energy_ratio": (e_post / e_pre) if e_pre > 0 else float("nan"),
                    "coassign_tokens": n_pairs,
                }
                self._fh.write(json.dumps(rec) + "\n")


def _aggregate(out_dir: str) -> None:
    """Summarise a diagnostics directory into a per-layer table on stdout."""
    import glob
    import math
    from collections import defaultdict

    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "routing_diag_rank*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "error" in rec:
                    print(f"[warn] collector error recorded: {rec['error']}")
                    continue
                rows.append(rec)
    if not rows:
        print(f"no diagnostics found in {out_dir}")
        return

    # Token-weighted means per layer (averaged over groups, batch and flushes).
    by_layer: dict[int, list] = defaultdict(list)
    for r in rows:
        by_layer[r["layer"]].append(r)

    def wmean(recs, field, wfield="n_tokens"):
        num = den = 0.0
        for r in recs:
            v, wgt = r.get(field), r.get(wfield, 1)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            num += v * wgt
            den += wgt
        return num / den if den else float("nan")

    hdr = ["layer", "adm_rate", "sw_p50", "r2", "nn_p10", "key_n2", "act_end",
           "gap_p90", "seeds_op", "seeds_keep", "E_post/E_pre"]
    print("  ".join(f"{h:>11}" for h in hdr))
    totals = defaultdict(list)
    for layer in sorted(by_layer):
        recs = by_layer[layer]
        last_active = max(r["active_clusters"] for r in recs)
        vals = [
            layer,
            wmean(recs, "admission_rate"),
            wmean(recs, "s_winner_p50"),
            wmean(recs, "r2"),
            wmean(recs, "nn_p10"),
            wmean(recs, "key_norm2"),
            last_active,
            wmean(recs, "attach_gap_p90"),
            wmean(recs, "seeds_opened"),
            wmean(recs, "seeds_kept_if_stop"),
            wmean(recs, "coassign_energy_ratio"),
        ]
        for h, v in zip(hdr, vals):
            totals[h].append(v)
        cells = [f"{vals[0]:>11d}"] + [f"{v:>11.4g}" for v in vals[1:]]
        print("  ".join(cells))

    print("-" * (13 * len(hdr)))
    summary = {h: (sum(v for v in totals[h] if not (isinstance(v, float) and math.isnan(v)))
                   / max(1, sum(1 for v in totals[h] if not (isinstance(v, float) and math.isnan(v)))))
               for h in hdr[1:]}
    print("mean over layers: " + "  ".join(f"{h}={summary[h]:.4g}" for h in hdr[1:]))
    print(f"\nGating reads: admission_rate -> is the radius inert? "
          f"nn_p10 vs r2 -> what should s_h be? seeds_keep -> would seed-stop fire? "
          f"gap_p90 -> are clusters position-spread? E_post/E_pre -> pre-RoPE routing's "
          f"post-RoPE distortion penalty.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_routing_diag <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
