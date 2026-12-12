"""Production routing-equivalence probe for SemanticLogKV.

Set ``LOGKV_ROUTE_EQUIV_DIR`` to activate. This is a *read-only* check that the
dual-route simulator's routing kernel (``_decide_assign`` in
``log_kv_dual_route_sim``) reproduces production's real per-token cluster
assignment. If it does, the S1/S3 counterfactual arms -- which share that exact
kernel -- are trustworthy, and R2 measurements built on them mean what we think.

Two modes per observed flush, for the one-transfer attach path only
(``_semantic_attach_commit`` with ``group is None``):

  * SINGLE-STEP -- run ``_decide_assign`` against production's *current*
    centroids / alive mask / p_hi / s_h (the same frozen state production just
    routed against) and compare to the committed assignment. This isolates the
    kernel: identical inputs, so any disagreement is a kernel/precision issue,
    not state drift. Routing is in PRE-RoPE space (production routes pre-RoPE;
    ``post_rope_mean`` only changes storage), so no RoPE is needed here.

  * STATEFUL MIRROR -- an independent PROD replica (pre-RoPE + temporal) evolves
    its own centroids from its own past assignments and is compared to the same
    committed assignment each flush. This shows how fast an independent replica
    diverges from production (which also does top-tier Ward merges the replica
    does not), via per-token agreement, centroid drift, and first-divergence
    flush. Centroid drift is by cluster index and is only meaningful before the
    first divergence (after which slot ids need not correspond); read it with
    that caveat.

EXACT agreement is reported separately from the numerical-tolerance analysis:
a disagreement is "explained" only if the single-step winner-stage cost is
within ``eps`` of the runner-up (a near tie) or the winner's semantic distance
is within ``eps`` of the admission radius ``r2`` (the direct/orphan boundary) --
exactly the places float32 + GEMM (production) vs float64 (simulator) may flip.

Env knobs:
  * ``LOGKV_ROUTE_EQUIV_DIR``     -- output directory (activates the probe)
  * ``LOGKV_ROUTE_EQUIV_LAYERS``  -- comma list or "all"; default "0,8,16,24,32"
  * ``LOGKV_ROUTE_EQUIV_GROUPS``  -- comma list or "all"
  * ``LOGKV_ROUTE_EQUIV_EPS_REL`` -- tie/admission tolerance as a fraction of r2
    (default 1e-3)

Aggregate with::  python -m litgpt.log_kv_route_equiv <dir>
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from litgpt.log_kv_dual_route_sim import _decide_assign

_ENV_DIR = "LOGKV_ROUTE_EQUIV_DIR"
_probe = None


def _route_equiv_probe():
    global _probe
    out_dir = os.environ.get(_ENV_DIR)
    if not out_dir:
        return None
    if _probe is None:
        _probe = RouteEquivProbe(out_dir)
    return _probe


def _parse_set(env_val):
    if env_val is None or env_val.strip().lower() == "all":
        return None
    return {int(x) for x in env_val.split(",") if x.strip() != ""}


def _flush_metrics(assign_x, real, pos, K, diag, r2, tie_eps, adm_eps):
    """Per-flush agreement of one assignment (``assign_x``) vs production (``real``),
    both [T] long in natural token order (-1 where padding / not a real token)."""
    valid = real >= 0
    total = int(valid.sum())
    agree = (assign_x == real) & valid
    exact = int(agree.sum())
    dis = valid & ~agree
    dis_idx = dis.nonzero(as_tuple=False).flatten()
    near_tie = near_adm = explained = 0
    if dis_idx.numel() and diag is not None:
        tm = diag["tie_margin"][dis_idx]
        sw = diag["s_winner"][dis_idx]
        is_tie = tm < tie_eps
        is_adm = (sw - r2).abs() < adm_eps
        near_tie = int(is_tie.sum())
        near_adm = int(is_adm.sum())
        explained = int((is_tie | is_adm).sum())
    hard = (total - exact) - explained
    # per-cluster member-count diffs
    cnt_x = torch.bincount(assign_x[valid].clamp_min(0), minlength=K)[:K]
    cnt_r = torch.bincount(real[valid], minlength=K)[:K]
    cdiff = (cnt_x - cnt_r).abs()
    # per-cluster max assigned position
    neg = torch.full((K,), -1.0, device=real.device, dtype=torch.float64)
    mp_x = neg.clone().scatter_reduce_(0, assign_x[valid], pos[valid], reduce="amax", include_self=True)
    mp_r = neg.clone().scatter_reduce_(0, real[valid], pos[valid], reduce="amax", include_self=True)
    present = (cnt_x > 0) | (cnt_r > 0)
    maxpos = float((mp_x - mp_r)[present].abs().max()) if bool(present.any()) else 0.0
    return {
        "total": total, "exact": exact, "dis": total - exact,
        "near_tie": near_tie, "near_adm": near_adm, "hard": hard,
        "count_l1": int(cdiff.sum()) // 2, "count_max": int(cdiff.max()) if K else 0,
        "maxpos_absdiff": maxpos,
    }


class RouteEquivProbe:
    def __init__(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self._rank = os.environ.get("RANK", "0")
        self._fh = open(os.path.join(out_dir, f"route_equiv_rank{self._rank}.jsonl"), "a", buffering=1)
        self._layers = _parse_set(os.environ.get("LOGKV_ROUTE_EQUIV_LAYERS", "0,8,16,24,32"))
        if self._layers is None and os.environ.get("LOGKV_ROUTE_EQUIV_LAYERS", "").strip().lower() != "all":
            self._layers = {0, 8, 16, 24, 32}
        self._groups = _parse_set(os.environ.get("LOGKV_ROUTE_EQUIV_GROUPS"))
        self._eps_rel = float(os.environ.get("LOGKV_ROUTE_EQUIV_EPS_REL", "1e-3"))
        self._layer_ids: dict[int, int] = {}
        self._seq: dict[int, int] = {}
        self._flush_in_seq: dict[int, int] = {}
        self._last_maxpos: dict[int, int] = {}
        self._mirror: dict[tuple, dict] = {}   # (layer, b, g) -> lean PROD replica state
        self._errored = False

    def _layer_id(self, cache) -> int:
        key = id(cache)
        if key not in self._layer_ids:
            self._layer_ids[key] = len(self._layer_ids)
        return self._layer_ids[key]

    @torch.no_grad()
    def observe_commit(self, cache, assign, order, counts, k_raw, positions, positions_host) -> None:
        try:
            self._observe(cache, assign, order, counts, k_raw, positions)
        except Exception as exc:  # never break eval
            if not self._errored:
                self._errored = True
                self._fh.write(json.dumps({"error": repr(exc)}) + "\n")

    def _observe(self, cache, assign, order, counts, k_raw, positions) -> None:
        layer = self._layer_id(cache)
        if self._layers is not None and layer not in self._layers:
            return
        assign = np.asarray(assign)
        order = np.asarray(order)
        counts = np.asarray(counts)
        B, G, T, dk = k_raw.shape
        if positions.dim() == 1:
            positions = positions.unsqueeze(0).expand(B, -1)
        dev = k_raw.device
        K = cache.K_max
        lam = float(cache.cluster_lambda_rel)
        seg_eta = float(cache.seg_eta)
        seg_g0 = float(cache.seg_g0)
        seed_stop = bool(getattr(cache, "semantic_seed_stop", False))

        minp, maxp = int(positions.min()), int(positions.max())
        if layer not in self._last_maxpos or minp <= self._last_maxpos[layer]:
            self._seq[layer] = self._seq.get(layer, -1) + 1
            self._flush_in_seq[layer] = 0
            for key in [k for k in self._mirror if k[0] == layer]:
                del self._mirror[key]
        else:
            self._flush_in_seq[layer] += 1
        self._last_maxpos[layer] = maxp
        seq_id, flush_in_seq = self._seq[layer], self._flush_in_seq[layer]

        for b in range(B):
            cnt = int(counts[b]) if counts.ndim else int(counts)
            offs = torch.as_tensor(order[b, :cnt], device=dev, dtype=torch.long)
            pos = positions[b].to(torch.float64)
            for g in range(G):
                if self._groups is not None and g not in self._groups:
                    continue
                r2 = lam * float(cache.s_h[b, g])
                tie_eps = adm_eps = self._eps_rel * max(r2, 1e-12)
                xr = k_raw[b, g].to(torch.float64)                 # pre-RoPE routing keys
                real = torch.full((T,), -1, device=dev, dtype=torch.long)
                real[offs] = torch.as_tensor(assign[b, g, :cnt].astype(np.int64), device=dev)

                # --- single-step: production's current frozen state ---
                mu0 = cache.centroid[b, g].to(torch.float64)
                alive0 = cache.alive[b, g].to(torch.bool)
                p_hi0 = cache.p_hi_c[b, g].to(torch.float64)
                a_ss, _, diag_ss = _decide_assign(
                    xr, mu0, alive0, p_hi0, pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                    temporal=True, seed_stop=seed_stop, return_diag=True)
                m_ss = _flush_metrics(a_ss, real, pos, K, diag_ss, r2, tie_eps, adm_eps)

                # --- stateful mirror: independent evolving PROD replica ---
                mk = (layer, b, g)
                st = self._mirror.get(mk)
                if st is None:
                    st = self._mirror[mk] = {
                        "sum": torch.zeros(K, dk, device=dev, dtype=torch.float64),
                        "cnt": torch.zeros(K, device=dev, dtype=torch.float64),
                        "p_hi": torch.full((K,), -1.0, device=dev, dtype=torch.float64),
                        "alive": torch.zeros(K, device=dev, dtype=torch.bool),
                    }
                mu_m = st["sum"] / st["cnt"].clamp_min(1.0).unsqueeze(-1)
                a_m, opened_m, diag_m = _decide_assign(
                    xr, mu_m, st["alive"], st["p_hi"], pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                    temporal=True, seed_stop=seed_stop, return_diag=True)
                m_mir = _flush_metrics(a_m, real, pos, K, diag_m, r2, tie_eps, adm_eps)
                # centroid drift of the replica vs production (by cluster index)
                both = st["alive"] & alive0
                if bool(both.any()):
                    um, up = mu_m[both], mu0[both]
                    cos = torch.nn.functional.cosine_similarity(um, up, dim=-1)
                    drift_cos_min = float(cos.min())
                    drift_cos_mean = float(cos.mean())
                    drift_absmax = float((um - up).abs().max())
                else:
                    drift_cos_min = drift_cos_mean = drift_absmax = float("nan")
                # advance the replica with its own decision (lean update: pre-RoPE only)
                for c in opened_m:
                    st["alive"][c] = True
                valid = a_m >= 0
                cl = a_m[valid]
                st["cnt"].index_add_(0, cl, torch.ones(cl.numel(), device=dev, dtype=torch.float64))
                st["sum"].index_add_(0, cl, xr[valid])
                st["p_hi"].scatter_reduce_(0, cl, pos[valid], reduce="amax", include_self=True)

                rec = {
                    "rank": self._rank, "layer": layer, "b": b, "g": g, "seq": seq_id,
                    "flush": flush_in_seq, "n_tokens": int(T), "max_pos": maxp, "r2": r2,
                    "eps_rel": self._eps_rel, "cache_active": int(alive0.sum()),
                    "ss": m_ss, "mirror": m_mir,
                    "mirror_active": int(st["alive"].sum()),
                    "drift_cos_min": drift_cos_min, "drift_cos_mean": drift_cos_mean,
                    "drift_absmax": drift_absmax,
                }
                self._fh.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------
# Aggregation CLI
# ----------------------------------------------------------------------------

def _aggregate(out_dir: str) -> None:
    import glob
    import re
    import statistics
    from collections import defaultdict

    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "route_equiv_rank*.jsonl"))):
        m = re.search(r"route_equiv_rank(.+)\.jsonl$", os.path.basename(path))
        file_rank = m.group(1) if m else "0"
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    print(f"[warn] probe error recorded: {r['error']}")
                    continue
                r.setdefault("rank", file_rank)
                rows.append(r)
    if not rows:
        print(f"no route-equivalence records in {out_dir}")
        return

    def pool(key):
        tot = sum(r[key]["total"] for r in rows)
        exact = sum(r[key]["exact"] for r in rows)
        dis = sum(r[key]["dis"] for r in rows)
        near = sum(r[key]["near_tie"] + r[key]["near_adm"] for r in rows)  # overlap counted twice; see explained
        hard = sum(r[key]["hard"] for r in rows)
        return tot, exact, dis, near, hard

    print(f"records={len(rows)}  layers={sorted({r['layer'] for r in rows})}  "
          f"eps_rel={rows[0].get('eps_rel')}")
    print("\n== SINGLE-STEP equivalence (kernel vs production, identical frozen state) ==")
    tot, exact, dis, near, hard = pool("ss")
    print(f"  tokens={tot}  EXACT={exact} ({100.0*exact/max(tot,1):.4f}%)  "
          f"disagree={dis}  of which hard(unexplained)={hard}")
    print(f"  (a disagreement is 'explained' when within eps of a winner-cost tie or the admission radius;")
    print(f"   hard = disagreements explained by neither -> these are the ones to investigate)")
    hard_flushes = [r for r in rows if r["ss"]["hard"] > 0]
    if hard_flushes:
        worst = sorted(hard_flushes, key=lambda r: -r["ss"]["hard"])[:8]
        print(f"  flushes with hard single-step disagreements: {len(hard_flushes)}; worst:")
        for r in worst:
            print(f"    layer={r['layer']} b={r['b']} g={r['g']} seq={r['seq']} flush={r['flush']}: "
                  f"hard={r['ss']['hard']}/{r['ss']['total']} count_l1={r['ss']['count_l1']} "
                  f"maxpos_absdiff={r['ss']['maxpos_absdiff']:.0f}")
    else:
        print("  no hard single-step disagreements: the kernel matches production up to float ties.")
    cl1 = [r["ss"]["count_l1"] for r in rows]
    mpd = [r["ss"]["maxpos_absdiff"] for r in rows]
    print(f"  per-flush misrouted-token count_l1: max={max(cl1)} mean={statistics.mean(cl1):.3f}; "
          f"max-position abs diff: max={max(mpd):.0f}")

    print("\n== STATEFUL MIRROR (independent PROD replica drift) ==")
    tot, exact, dis, near, hard = pool("mirror")
    print(f"  tokens={tot}  exact={exact} ({100.0*exact/max(tot,1):.4f}%)  disagree={dis}  hard={hard}")
    # first-divergence flush per (rank,layer,b,g,seq)
    by_sample = defaultdict(list)
    for r in rows:
        by_sample[(r["rank"], r["layer"], r["b"], r["g"], r["seq"])].append(r)
    firsts = []
    for key, rs in by_sample.items():
        rs.sort(key=lambda r: r["flush"])
        fd = next((r["flush"] for r in rs if r["mirror"]["dis"] > 0), None)
        firsts.append(fd if fd is not None else -1)
    diverged = [f for f in firsts if f >= 0]
    print(f"  samples={len(firsts)}  diverged={len(diverged)}  never-diverged={firsts.count(-1)}")
    if diverged:
        ds = sorted(diverged)
        print(f"  first-divergence flush: min={ds[0]} median={statistics.median(ds):.1f} max={ds[-1]}")
    drift = [r["drift_cos_min"] for r in rows if r["drift_cos_min"] == r["drift_cos_min"]]
    if drift:
        print(f"  centroid drift cos-sim (min over alive, by index; valid pre-divergence): "
              f"worst={min(drift):.5f} median={statistics.median(drift):.5f}")
        print("  (after first divergence, replica/production cluster slots need not correspond)")

    print("\nInterpretation: single-step EXACT ~100% (hard=0) => the S1/S3 kernel reproduces")
    print("production's routing; S1/S3 counterfactuals are faithful. Mirror divergence is")
    print("expected (production does top-tier Ward merges the replica omits) and bounds how")
    print("representative a free-running replica stays.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_route_equiv <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
