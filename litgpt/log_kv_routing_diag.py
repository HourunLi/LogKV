"""Opt-in, read-only routing diagnostics for SemanticLogKV (Stage 1).

Set ``LOGKV_ROUTING_DIAG_DIR`` to a writable directory to record, per flush and
per (layer, KV group), the pre-routing geometry that gates the post-RoPE routing
investigation. This stage observes the cache *before* each flush is routed; it
reads state through the cache's own ``_semantic_existing_assignments`` so the
decision cannot drift from production, and it mutates nothing.

What it records (all pre-routing):
  * admission rate under the current radius ``r2 = lambda_rel * s_h`` and the
    ``s_winner`` (semantic-distance-to-cost-winner) distribution;
  * key / centroid squared norms (the O(d) scale sanity check);
  * a policy-free local calibration target -- nearest-neighbour squared
    distances of sampled query tokens against the full flush, including the
    zero-distance fraction (identical pre-RoPE keys, e.g. repeated token ids),
    nonzero percentiles and the 4th-NN median;
  * the *full* farthest-point seed-coverage trajectory, so the opened-cluster
    count under any seed-stop radius is reconstructable offline, plus the free
    slots, orphan count and clusters production would open;
  * ``active_before`` and the flush's position range, from which the aggregator
    derives ``active_after``, ``new_clusters`` and ``first_full_position`` by
    differencing within a sequence.

Deliberately NOT here (see the collaborator review, points 1-2):
  * co-assignment distortion -- the cost ``winner`` is not the final assignment
    (cold start, orphan fallback, new seeds), so distortion is measured by the
    Stage 2A simulator on the real / counterfactual assignments instead. Stage 1
    is a diagnostic of the *existing routing geometry*, not a test of whether
    post-RoPE routing helps (that is R2 = E_post(C_post)/E_post(C_pre), Stage 2).

Env knobs:
  * ``LOGKV_ROUTING_DIAG_DIR``   -- output directory (activates the collector)
  * ``LOGKV_ROUTING_DIAG_NN_STRIDE`` -- compute the O(n^2) NN stat every Nth
    flush per layer (default 4); other flushes record null NN fields.
  * ``LOGKV_ROUTING_DIAG_SEED``  -- seed for the dedicated query-sampling RNG
    (default 0) so diagnostics never advance the model's global RNG.

Aggregate a run with::

    python -m litgpt.log_kv_routing_diag <dir>
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import torch

_ENV_DIR = "LOGKV_ROUTING_DIAG_DIR"
_NN_QUERIES = 128      # sampled query tokens
_NN_REF_CAP = 2048     # reference-set cap (full flush up to this many tokens)
_ZERO_EPS = 1e-6       # squared-distance threshold for "identical" keys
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


def _rows_to_list(t: torch.Tensor) -> list:
    return t.detach().to("cpu", torch.float32).tolist()


def _gate_metrics(semantic, alive, winner, direct, r2, eta):
    """Warm B lanes only. Reuse Torch attach's actual FP32 expansion and live mask."""
    near, index = semantic.masked_fill(~alive[:, None, :], float("inf")).min(-1)
    radius = r2[:, None]  # B fixes lambda_attach=1, so this is also s_h.
    eligible = near <= radius
    changed = index != winner
    novel = near > 1.75 * radius
    excess = ((near - 1.75 * radius).clamp_min(0) / radius).mean(-1)
    q = torch.quantile(near, near.new_tensor([.5, .9, .99]), dim=1)
    flags = {
        "semantic_admission": eligible,
        "threshold_band": eligible & (near > radius - eta),
        "winner_unchanged": ~changed,
        "changed_direct": changed & direct,
        "lost_admission": eligible & ~direct,
        "changed_orphan": changed & ~eligible,
        "novel_frac": novel,
    }
    values = {k: v.float().mean(-1) for k, v in flags.items()}
    values.update(semantic_min_p50=q[0], semantic_min_p90=q[1], semantic_min_p99=q[2],
                  semantic_max_n=near.amax(-1) / r2, mean_excess=excess)
    rows = [dict(zip(values, row)) for row in _rows_to_list(torch.stack(list(values.values()), -1))]
    for row in rows:
        row["conditional_excess"] = row["mean_excess"] / row["novel_frac"] if row["novel_frac"] else None
    return rows


class RoutingDiag:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        rank = os.environ.get("RANK", "0")
        self._path = os.path.join(out_dir, f"routing_diag_rank{rank}.jsonl")
        self._fh = open(self._path, "a", buffering=1)
        self._nn_stride = max(1, int(os.environ.get("LOGKV_ROUTING_DIAG_NN_STRIDE", "4")))
        self._seed = int(os.environ.get("LOGKV_ROUTING_DIAG_SEED", "0"))
        self._boundary = int(os.getenv("LOGKV_GATE_BOUNDARY", "0"))
        self._layer_ids: dict[int, int] = {}
        self._seq: dict[int, int] = {}          # layer -> current sequence id
        self._flush_in_seq: dict[int, int] = {}  # layer -> flush index within sequence
        self._last_maxpos: dict[int, int] = {}   # layer -> max position seen (reset detection)
        self._errored = False

    def _layer_id(self, cache) -> int:
        key = id(cache)
        if key not in self._layer_ids:
            self._layer_ids[key] = len(self._layer_ids)  # first-seen order == layer order
        return self._layer_ids[key]

    @torch.no_grad()
    def observe_flush(self, cache, k_raw, positions, positions_host) -> None:
        """Ordinary eval logs collector errors. Standalone gate runs fail immediately."""
        try:
            self._observe(cache, k_raw, positions)
        except Exception as exc:  # a diagnostic must not break evaluation
            if self._boundary:
                raise
            if not self._errored:
                self._errored = True
                self._fh.write(json.dumps({"error": repr(exc)}) + "\n")

    def _observe(self, cache, k_raw, positions) -> None:
        layer = self._layer_id(cache)
        B, G, T, d = k_raw.shape
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        dev = k_raw.device

        # --- sequence / flush bookkeeping (robust to one cache reused per sample) ---
        minp = int(positions.min())
        maxp = int(positions.max())
        if layer not in self._last_maxpos or minp <= self._last_maxpos[layer]:
            self._seq[layer] = self._seq.get(layer, -1) + 1
            self._flush_in_seq[layer] = 0
        else:
            self._flush_in_seq[layer] += 1
        self._last_maxpos[layer] = maxp
        seq_id = self._seq[layer]
        flush_in_seq = self._flush_in_seq[layer]
        do_nn = (flush_in_seq % self._nn_stride) == 0

        # --- ground-truth routing decision, computed by the cache itself ---
        trace = {} if self._boundary and flush_in_seq else None
        if trace is None:
            winner, s_winner, direct = cache._semantic_existing_assignments(k_raw, positions)
        else:
            winner, s_winner, direct = cache._semantic_existing_assignments(k_raw, positions, trace=trace)
        x = k_raw.float()  # [B,G,T,d] pre-RoPE routing keys
        L = B * G
        xl = x.reshape(L, T, d)
        w_l = winner.reshape(L, T)
        sw_l = s_winner.reshape(L, T).float()
        dr_l = direct.reshape(L, T)

        lam = float(cache.cluster_lambda_rel)
        s_h = cache.s_h.reshape(L).float()                       # [L]
        r2 = lam * s_h                                           # [L]
        alive = cache.alive.reshape(L, -1)                       # [L, K_max]
        K_max = alive.size(1)
        active_before = alive.sum(-1)                            # [L]
        cent = cache.centroid.reshape(L, K_max, d).float()
        cent_n2 = cent.square().sum(-1)                          # [L, K_max]
        alive_f = alive.float()
        cent_n2_mean = (cent_n2 * alive_f).sum(-1) / alive_f.sum(-1).clamp_min(1.0)  # [L]

        # Batched per-lane quantiles (few syncs regardless of lane count).
        qs = torch.tensor([0.10, 0.50, 0.90], device=dev)
        sw_q = torch.quantile(sw_l, torch.tensor([.10, .50, .90, .25, .75], device=dev), dim=1)                   # [3, L]
        phi = cache.p_hi_c.reshape(L, K_max).float()            # [L, K_max]
        gap_l = (positions.unsqueeze(1).expand(B, G, T).reshape(L, T).float()
                 - torch.gather(phi, 1, w_l))                    # [L, T]
        gap_l = gap_l.clamp_min(0.0)
        gap_q = torch.quantile(gap_l, torch.tensor([0.50, 0.90], device=dev), dim=1)  # [2, L]

        adm = dr_l.float().mean(-1)                              # [L]
        n_orphan = (~dr_l).sum(-1)                               # [L]
        key_n2 = xl.square().sum(-1).mean(-1)                    # [L]

        # Transfer the batched per-lane scalars once.
        host = {
            "adm": _rows_to_list(adm), "n_orphan": _rows_to_list(n_orphan),
            "key_n2": _rows_to_list(key_n2), "cent_n2": _rows_to_list(cent_n2_mean),
            "active_before": _rows_to_list(active_before), "r2": _rows_to_list(r2),
            "sw_q": _rows_to_list(sw_q), "gap_q": _rows_to_list(gap_q),
        }

        extra = None
        if trace is not None:
            extra = _gate_metrics(trace["semantic"].reshape(L, T, K_max), alive, w_l, dr_l, r2, cache.seg_eta)
            if minp == self._boundary:
                state = hashlib.sha256()
                for tensor in (cache.centroid, cache.n_total, cache.p_hi_c, cache.alive):
                    state.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                for row in extra:
                    row["routing_state_sha256"] = state.hexdigest()

        # --- nearest-neighbour calibration (sampled queries x full reference) ---
        nn_host = None
        if do_nn and T >= 2:
            gen = torch.Generator(device=dev)
            # Compare the same sampled query offsets across all four continuations.
            gen.manual_seed(self._seed * 1_000_003 + layer * 9973 + (0 if self._boundary else seq_id * 97) + flush_in_seq)
            ref_n = min(T, _NN_REF_CAP)
            ref_idx = torch.randperm(T, generator=gen, device=dev)[:ref_n]
            n_q = min(_NN_QUERIES, ref_n)
            q_idx = ref_idx[:n_q]
            xref = xl[:, ref_idx, :]                             # [L, ref_n, d]
            xq = xl[:, q_idx, :]                                 # [L, n_q, d]
            D = torch.cdist(xq, xref, compute_mode="donot_use_mm_for_euclid_dist").square()  # [L,n_q,ref_n]
            # Exclude each query's own reference position (queries are the first n_q refs).
            self_col = torch.arange(n_q, device=dev)
            D[:, self_col, self_col] = float("inf")
            k4 = min(4, ref_n - 1)
            nn_k = torch.topk(D, k4, dim=-1, largest=False).values  # [L, n_q, k4] ascending
            nn1 = nn_k[..., 0]                                   # [L, n_q] nearest
            zero_frac = (nn1 <= _ZERO_EPS).float().mean(-1)      # [L]
            qp = torch.tensor([0.50, 0.75], device=dev)
            nn_q = torch.quantile(nn1, qp, dim=1)                # [2, L]
            nn4_med = nn_k[..., k4 - 1].median(-1).values if k4 >= 1 else nn1.median(-1).values
            # nonzero percentiles: mask zeros to +inf, then quantile over finite part
            nz = nn1.masked_fill(nn1 <= _ZERO_EPS, float("nan"))
            nz_q = torch.nanquantile(nz, torch.tensor([0.10, 0.50], device=dev), dim=1)  # [2, L]
            nn_host = {
                "zero_frac": _rows_to_list(zero_frac), "nn_q": _rows_to_list(nn_q),
                "nn4_med": _rows_to_list(nn4_med), "nz_q": _rows_to_list(nz_q),
            }

        # --- full farthest-point seed-coverage trajectory per lane ---
        prior = cache._history_coverage(k_raw).reshape(L, T) if getattr(cache, "_historical", False) else None
        seed_cover = self._seed_coverage(xl, sw_l, dr_l, host["active_before"], K_max, prior)
        seed_r2 = getattr(cache, "semantic_lambda_seed", lam) * s_h
        warm = getattr(cache, "semantic_lambda_seed_warm", None)
        if warm is not None:
            seed_r2 = torch.where(active_before > 0, warm * s_h, seed_r2)
        radii = _rows_to_list(seed_r2)
        seed_stop = bool(getattr(cache, "semantic_seed_stop", False))

        # --- emit one record per (layer, b, g) flush ---
        rank = os.environ.get("RANK", "0")
        for lane in range(L):
            b, g = divmod(lane, G)
            ab = int(host["active_before"][lane])
            r2_lane = host["r2"][lane]
            cover = seed_cover[lane]["cover"]
            n_opened = seed_cover[lane]["n_opened"]
            # Clusters production actually opens this flush: all free seeds, or,
            # under seed-stop, the first seed plus those beyond the radius.
            if n_opened >= 1:
                first = int(not (prior is not None and ab))  # implicit infinite coverage
                kept = first + sum(c > radii[lane] for c in cover)
                opened = kept if seed_stop else n_opened
            else:
                opened = 0
            active_after = min(int(K_max), ab + opened)  # exact; no differencing needed
            rec = {
                "rank": rank, "layer": layer, "b": b, "g": g, "seq": seq_id, "flush": flush_in_seq,
                "n_tokens": int(T), "min_pos": minp, "max_pos": maxp,
                "n_orphan": int(host["n_orphan"][lane]), "cold_start": ab == 0,
                "admission_rate": host["adm"][lane], "r2": r2_lane,
                "s_winner_p25": host["sw_q"][3][lane], "s_winner_p75": host["sw_q"][4][lane],
                "seed_r2": radii[lane], "historical": prior is not None,
                "s_winner_p10": host["sw_q"][0][lane], "s_winner_p50": host["sw_q"][1][lane],
                "s_winner_p90": host["sw_q"][2][lane],
                "key_norm2": host["key_n2"][lane], "centroid_norm2": host["cent_n2"][lane],
                "active_before": ab, "active_after": active_after, "new_clusters": opened,
                "K_max": int(K_max), "seed_stop": seed_stop,
                "attach_gap_p50": host["gap_q"][0][lane], "attach_gap_p90": host["gap_q"][1][lane],
                "n_free": seed_cover[lane]["n_free"], "seeds_opened": n_opened,
                "seed_cover": cover,  # finite trajectory, no inf sentinel
            }
            if nn_host is not None:
                rec.update({
                    "nn_zero_frac": nn_host["zero_frac"][lane],
                    "nn_p50": nn_host["nn_q"][0][lane], "nn_p75": nn_host["nn_q"][1][lane],
                    "nn_nonzero_p10": nn_host["nz_q"][0][lane], "nn_nonzero_p50": nn_host["nz_q"][1][lane],
                    "nn4_med": nn_host["nn4_med"][lane],
                })
            if extra is not None:
                rec.update(extra[lane])
            if self._boundary and nn_host is not None:
                for field in ("nn_nonzero_p10", "nn_nonzero_p50"):
                    if math.isnan(rec[field]):
                        rec[field] = None
            self._fh.write(json.dumps(rec) + "\n")

    def _seed_coverage(self, xl, sw_l, dr_l, active_before, K_max, prior=None) -> list[dict]:
        """Mirror _semantic_route_orphans_fast FPS to get the full coverage trace.

        cover[j] (j>=1) is the squared distance of seed j to the nearest earlier
        seed; the first seed (cover=+inf) is dropped. kept-under-radius-r is then
        1 + sum(cover > r), reconstructable offline for any r. On-device loop,
        one host transfer per lane -- no per-iteration or per-cluster sync.
        """
        L = xl.size(0)
        out = []
        for lane in range(L):
            free = int(K_max - active_before[lane])
            orph = torch.nonzero(~dr_l[lane], as_tuple=False).flatten()
            n_opened = min(free, int(orph.numel()))
            cover: list[float] = []
            if n_opened >= 1:
                xo = xl[lane].index_select(0, orph)       # [O, d]
                swo = sw_l[lane].index_select(0, orph)    # novelty == s_winner
                history = prior[lane, orph] if prior is not None and int(active_before[lane]) else None
                first = (history if history is not None else swo).argmax()
                picks = [first]
                dist = (xo - xo.index_select(0, first.view(1))).square().sum(-1)
                cover_t = [xo.new_tensor(float("inf"))]
                if history is not None:
                    dist = torch.minimum(history, dist)
                    cover_t.append(history[first])
                for _ in range(n_opened - 1):
                    dist = dist.index_fill(0, picks[-1].view(1), float("-inf"))
                    nxt = dist.argmax()
                    cover_t.append(dist.index_select(0, nxt.view(1)).squeeze(0))
                    picks.append(nxt)
                    dist = torch.minimum(dist, (xo - xo.index_select(0, nxt.view(1))).square().sum(-1))
                # single transfer; drop the leading inf sentinel
                cover = [float(c) for c in torch.stack(cover_t).to("cpu", torch.float32).tolist()[1:]]
            out.append({"n_free": free, "n_opened": n_opened, "cover": cover})
        return out


# ----------------------------------------------------------------------------
# Aggregation CLI
# ----------------------------------------------------------------------------

def _aggregate(out_dir: str) -> None:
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

    def ok(v):
        return v is not None and not (isinstance(v, float) and math.isnan(v))

    def wmean(recs, field, wfield="n_tokens"):
        num = den = 0.0
        for r in recs:
            v, wgt = r.get(field), r.get(wfield, 1)
            if not ok(v):
                continue
            num += v * wgt
            den += wgt
        return num / den if den else float("nan")

    # active_after / new_clusters are now recorded exactly (active_before + opened),
    # correct even for a single-flush sequence. Derive first_full_position per
    # (rank, layer, b, g, seq): the earliest flush whose active_after hits K_max.
    by_seq = defaultdict(list)
    for r in rows:
        by_seq[(r.get("rank", "0"), r["layer"], r["b"], r["g"], r["seq"])].append(r)
    for recs in by_seq.values():
        recs.sort(key=lambda r: r["flush"])
        ffp = -1
        for r in recs:
            if r["active_after"] >= r["K_max"]:
                ffp = r["max_pos"]
                break
        for r in recs:
            r["first_full_position"] = ffp

    # Steady-state statistics exclude cold-start flushes (active_before == 0),
    # where the cost winner / admission test are meaningless; occupancy and seed
    # coverage are kept over all flushes.
    def steady(recs):
        return [r for r in recs if not r.get("cold_start", False)]

    # nn_* are policy-independent, so report them for cold-start (_cs) and
    # steady-state separately; the other stats are steady-state only.
    hdr = ["adm_rate", "sw_p50", "r2", "nn_p50", "nn_zero", "nn_p50_cs", "nn_zero_cs",
           "key_n2", "act_end", "gap_p90", "seeds_op", "first_full", "n_cold"]

    def table(group_fn, label):
        by = defaultdict(list)
        for r in rows:
            by[group_fn(r)].append(r)
        print(f"\n== per {label} (steady-state stats exclude cold-start; _cs = cold-start) ==")
        print(f"{'key':>12}  " + "  ".join(f"{h:>10}" for h in hdr))
        for k in sorted(by):
            recs = by[k]
            ss = steady(recs)
            cold = [r for r in recs if r.get("cold_start", False)]
            act_end = max(r["active_after"] for r in recs)
            ff = [r["first_full_position"] for r in recs if r.get("first_full_position", -1) >= 0]
            n_cold = len(cold)
            vals = [wmean(ss, "admission_rate"), wmean(ss, "s_winner_p50"), wmean(ss, "r2"),
                    wmean(ss, "nn_p50"), wmean(ss, "nn_zero_frac"),
                    wmean(cold, "nn_p50"), wmean(cold, "nn_zero_frac"), wmean(ss, "key_norm2"),
                    act_end, wmean(ss, "attach_gap_p90"), wmean(recs, "seeds_opened"),
                    (min(ff) if ff else -1), n_cold]
            cell = f"{str(k):>12}  " + "  ".join(
                (f"{v:>10.4g}" if isinstance(v, float) else f"{v:>10}") for v in vals)
            print(cell)

    table(lambda r: r["layer"], "layer (group-averaged)")
    table(lambda r: (r["layer"], r["g"]), "(layer, group)")

    # Opened-cluster count vs. seed-stop radius, reconstructed from the trajectories.
    print("\n== opened clusters vs seed-stop radius (cold starts only) ==")
    covers = [r["seed_cover"] for r in rows if r["cold_start"] and r.get("seed_cover")]
    r2_typ = wmean(rows, "r2")
    for radius in sorted({round(r2_typ, 4), 1.0, 4.0, 16.0, 64.0}):
        opened = [1 + sum(1 for c in cov if c > radius) for cov in covers if cov]
        if opened:
            mean_open = sum(opened) / len(opened)
            print(f"  radius={radius:>8.4g}: mean opened/flush = {mean_open:.3f} "
                  f"(seed-stop would keep this many)")
    print("\nStage 1 is a geometry probe; the routing-space test is R2 = "
          "E_post(C_post)/E_post(C_pre), measured by Stage 2A.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_routing_diag <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
