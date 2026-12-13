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
    routed against) and compare to the committed assignment. Identical inputs,
    so any disagreement is a kernel/precision issue, not state drift. Routing is
    PRE-RoPE (production routes pre-RoPE; ``post_rope_mean`` changes storage, not
    routing), so no RoPE is needed for the assignment itself.

  * STATEFUL MIRROR -- an independent PROD replica evolving its own centroids,
    to bound how fast a free-running replica diverges (production also does
    top-tier Ward merges the replica omits): per-token agreement, centroid
    drift, first-divergence flush.

Equivalence verdict (single-step), deliberately strict (review pt 1):
  hard = 0 is NOT sufficient on its own. A disagreement at token t (simulator
  chose cluster cs, production chose cp) is counted as EXPLAINED only when the
  margin of the decision that ACTUALLY diverged is within eps -- never when some
  unrelated pair is a near-tie:
    - admission   : the direct/orphan status flips and |s_winner - r2| <= eps;
    - nearest_tie : cp is a real candidate and |d(t,cp) - d(t,cs)| <= eps, using
                    the post-seed centroids so a seed cluster's distance is exact
                    (this covers the final orphan nearest-centroid assignment and,
                    because direct/direct with cs != cp is impossible when both
                    share production's winner, the only remaining existing-cluster
                    case);
    - seed_stop   : the simulator opened cs as a seed and |coverage - r2| <= eps.
  Everything else is unexplained: ``hard`` (a genuine within-stage divergence) or
  ``seed_mismatch`` (production opened a cluster the simulator did not, or vice
  versa -- an FPS-selection divergence). EXACT agreement is reported separately
  from this tolerance analysis. The verdict is PASS only when there are no probe
  errors, record completeness holds (contiguous flush indices per sample), and
  there are zero unexplained disagreements; probe errors or missing records force
  FAIL.

Because single-step routing is pre-RoPE, the simulator's POST-RoPE key
materialization (used by S3) is checked separately against production's
``_ladder_token_keys`` (``postrope_absmax`` per lane).

Env knobs:
  * ``LOGKV_ROUTE_EQUIV_DIR``     -- output directory (activates the probe)
  * ``LOGKV_ROUTE_EQUIV_LAYERS``  -- comma list or "all"; default "0,8,16,24,32"
  * ``LOGKV_ROUTE_EQUIV_GROUPS``  -- comma list or "all"
  * ``LOGKV_ROUTE_EQUIV_EPS_REL`` -- tie/admission tolerance as a fraction of r2
    (default 1e-3)
  * ``LOGKV_ROUTE_EQUIV_MAX_DETAILS`` -- max per-disagreement detail rows per lane
    (default 64)

Aggregate with::  python -m litgpt.log_kv_route_equiv <dir>
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from litgpt.log_kv_dual_route_sim import _decide_assign

_ENV_DIR = "LOGKV_ROUTE_EQUIV_DIR"
_STAGE_NAME = {0: "direct", 1: "seed", 2: "nearest"}
_EXPLAINED = {"admission", "nearest_tie", "seed_stop"}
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


def _classify_disagreement(cp_valid, sem_cs, sem_cp, admission_slack, seed_stop_slack, eps):
    """Classify one disagreement by the margin of the decision that diverged.

    ``admission_slack`` = s_winner - r2 when the direct/orphan status flips, else
    None; ``seed_stop_slack`` = coverage - r2 when the simulator opened cs as a
    seed, else None; ``sem_cs``/``sem_cp`` are squared distances to the post-seed
    centroids of the chosen clusters; ``cp_valid`` is False when production's
    cluster is not a simulator candidate (a seed-selection divergence).
    Returns (explained: bool, reason: str)."""
    if admission_slack is not None and abs(admission_slack) <= eps:
        return True, "admission"
    if cp_valid and abs(sem_cp - sem_cs) <= eps:
        return True, "nearest_tie"
    if seed_stop_slack is not None and abs(seed_stop_slack) <= eps:
        return True, "seed_stop"
    if not cp_valid:
        return False, "seed_mismatch"
    return False, "hard"


def _single_step(xr, real, pos, diag, a_ss, opened, alive0, r2, eps, max_details):
    """Compare the single-step assignment (a_ss) to production (real) and classify
    every disagreement. Returns (summary dict, detail list)."""
    dev = xr.device
    K = alive0.numel()
    valid = real >= 0
    total = int(valid.sum())
    agree = (a_ss == real) & valid
    exact = int(agree.sum())
    dis = (valid & ~agree).nonzero(as_tuple=False).flatten()

    # per-cluster member-count and max-position diffs (over valid tokens)
    cnt_x = torch.bincount(a_ss[valid].clamp_min(0), minlength=K)[:K]
    cnt_r = torch.bincount(real[valid], minlength=K)[:K]
    cdiff = (cnt_x - cnt_r).abs()
    neg = torch.full((K,), -1.0, device=dev, dtype=torch.float64)
    mp_x = neg.clone().scatter_reduce_(0, a_ss[valid], pos[valid], reduce="amax", include_self=True)
    mp_r = neg.clone().scatter_reduce_(0, real[valid], pos[valid], reduce="amax", include_self=True)
    present = (cnt_x > 0) | (cnt_r > 0)
    maxpos = float((mp_x - mp_r)[present].abs().max()) if bool(present.any()) else 0.0

    by_reason = {"admission": 0, "nearest_tie": 0, "seed_stop": 0, "hard": 0, "seed_mismatch": 0}
    details = []
    if dis.numel():
        stage = diag["stage"]
        winner = diag["winner"]
        direct = diag["direct"]
        s_winner = diag["s_winner"]
        mu_final = diag["mu_final"]
        cover = diag["cover_by_slot"]
        opened_set = set(int(c) for c in opened)
        # order disagreements by position so "first divergence" is well defined
        order = torch.argsort(pos[dis], stable=True)
        for t in dis[order].tolist():
            cs, cp = int(a_ss[t]), int(real[t])
            sem_cs = float(((xr[t] - mu_final[cs]) ** 2).sum())
            cp_valid = bool(alive0[cp]) or cp in opened_set
            sem_cp = float(((xr[t] - mu_final[cp]) ** 2).sum()) if cp_valid else float("inf")
            prod_direct = int(winner[t]) == cp and int(winner[t]) >= 0
            status_flip = bool(direct[t]) != prod_direct
            adm = float(s_winner[t] - r2) if status_flip else None
            ss_slack = (cover[cs] - r2) if cs in cover else None
            explained, reason = _classify_disagreement(cp_valid, sem_cs, sem_cp, adm, ss_slack, eps)
            by_reason[reason] += 1
            if len(details) < max_details:
                details.append({
                    "pos": float(pos[t]), "stage": _STAGE_NAME[int(stage[t])],
                    "cs": cs, "cp": cp, "sem_cs": sem_cs,
                    "sem_cp": (sem_cp if cp_valid else None),
                    "admission_slack": adm, "seed_stop_slack": ss_slack,
                    "explained": explained, "reason": reason,
                })

    unexplained = by_reason["hard"] + by_reason["seed_mismatch"]
    first_div = details[0] if details else None
    summary = {
        "total": total, "exact": exact, "dis": total - exact,
        "unexplained": unexplained, "by_reason": by_reason,
        "count_l1": int(cdiff.sum()) // 2, "count_max": int(cdiff.max()) if K else 0,
        "maxpos_absdiff": maxpos,
        "first_div": ({"pos": first_div["pos"], "stage": first_div["stage"],
                       "reason": first_div["reason"]} if first_div else None),
    }
    return summary, details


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
        self._max_details = int(os.environ.get("LOGKV_ROUTE_EQUIV_MAX_DETAILS", "64"))
        self._layer_ids: dict[int, int] = {}
        self._seq: dict[int, int] = {}
        self._flush_in_seq: dict[int, int] = {}
        self._last_maxpos: dict[int, int] = {}
        self._mirror: dict[tuple, dict] = {}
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
        except Exception as exc:  # never break eval; but record so the verdict fails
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

        # POST-RoPE key materialization check (S3 storage space) vs production.
        sim_xt_all = None
        if getattr(cache, "semantic_anchor_mode", "") == "post_rope_mean":
            from litgpt.log_kv_position import materialize_anchor_keys
            anchors4 = positions[:, None, :, None].expand(B, G, T, 1)
            sim_xt_all = materialize_anchor_keys(k_raw.float(), anchors4, cache.cos_cache,
                                                 cache.sin_cache, cache.rope_n_elem).squeeze(-2)

        for b in range(B):
            cnt = int(counts[b]) if counts.ndim else int(counts)
            offs = torch.as_tensor(order[b, :cnt], device=dev, dtype=torch.long)
            pos = positions[b].to(torch.float64)
            for g in range(G):
                if self._groups is not None and g not in self._groups:
                    continue
                r2 = lam * float(cache.s_h[b, g])
                eps = self._eps_rel * max(r2, 1e-12)
                xr = k_raw[b, g].to(torch.float64)
                real = torch.full((T,), -1, device=dev, dtype=torch.long)
                real[offs] = torch.as_tensor(assign[b, g, :cnt].astype(np.int64), device=dev)

                mu0 = cache.centroid[b, g].to(torch.float64)
                alive0 = cache.alive[b, g].to(torch.bool)
                p_hi0 = cache.p_hi_c[b, g].to(torch.float64)
                a_ss, opened_ss, diag_ss = _decide_assign(
                    xr, mu0, alive0, p_hi0, pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                    temporal=True, seed_stop=seed_stop, return_diag=True)
                ss, details = _single_step(xr, real, pos, diag_ss, a_ss, opened_ss,
                                           alive0, r2, eps, self._max_details)

                postrope = 0.0
                if sim_xt_all is not None:
                    prod_xt = cache._ladder_token_keys(k_raw[b, g].float(), positions[b].long())
                    postrope = float((sim_xt_all[b, g] - prod_xt).abs().max())

                # stateful mirror (summary only; divergence is expected)
                mk = (layer, b, g)
                st = self._mirror.get(mk)
                if st is None:
                    st = self._mirror[mk] = {
                        "sum": torch.zeros_like(mu0), "cnt": torch.zeros(alive0.numel(), device=dev, dtype=torch.float64),
                        "p_hi": torch.full_like(p_hi0, -1.0), "alive": torch.zeros_like(alive0),
                    }
                mu_m = st["sum"] / st["cnt"].clamp_min(1.0).unsqueeze(-1)
                a_m, opened_m, _ = _decide_assign(
                    xr, mu_m, st["alive"], st["p_hi"], pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                    temporal=True, seed_stop=seed_stop, return_diag=True)
                mvalid = real >= 0
                m_exact = int(((a_m == real) & mvalid).sum())
                both = st["alive"] & alive0
                if bool(both.any()):
                    cos = torch.nn.functional.cosine_similarity(mu_m[both], mu0[both], dim=-1)
                    drift = {"cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
                             "absmax": float((mu_m[both] - mu0[both]).abs().max())}
                else:
                    drift = {"cos_min": float("nan"), "cos_mean": float("nan"), "absmax": float("nan")}
                for c in opened_m:
                    st["alive"][c] = True
                cl = a_m[a_m >= 0]
                st["cnt"].index_add_(0, cl, torch.ones(cl.numel(), device=dev, dtype=torch.float64))
                st["sum"].index_add_(0, cl, xr[a_m >= 0])
                st["p_hi"].scatter_reduce_(0, cl, pos[a_m >= 0], reduce="amax", include_self=True)

                rec = {
                    "rank": self._rank, "layer": layer, "b": b, "g": g, "seq": seq_id,
                    "flush": flush_in_seq, "n_tokens": int(T), "max_pos": maxp, "r2": r2,
                    "eps": eps, "cache_active": int(alive0.sum()),
                    "ss": ss, "ss_details": details,
                    "mirror": {"total": int(mvalid.sum()), "exact": m_exact,
                               "dis": int(mvalid.sum()) - m_exact},
                    "mirror_active": int(st["alive"].sum()), "drift": drift,
                    "postrope_absmax": postrope,
                }
                self._fh.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------
# Aggregation CLI -> explicit PASS/FAIL verdict
# ----------------------------------------------------------------------------

def _aggregate(out_dir: str) -> None:
    import glob
    import re
    import statistics
    from collections import defaultdict

    rows, errors = [], 0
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
                    errors += 1
                    print(f"[error] probe error recorded: {r['error']}")
                    continue
                r.setdefault("rank", file_rank)
                rows.append(r)
    if not rows and not errors:
        print(f"no route-equivalence records in {out_dir}")
        return

    # record completeness: contiguous flush indices per (rank,layer,b,g,seq)
    by_sample = defaultdict(list)
    for r in rows:
        by_sample[(r["rank"], r["layer"], r["b"], r["g"], r["seq"])].append(r["flush"])
    gaps = 0
    for key, flushes in by_sample.items():
        fl = sorted(flushes)
        if fl != list(range(fl[-1] + 1)) or len(set(fl)) != len(fl):
            gaps += 1

    tot = sum(r["ss"]["total"] for r in rows)
    exact = sum(r["ss"]["exact"] for r in rows)
    dis = sum(r["ss"]["dis"] for r in rows)
    unexpl = sum(r["ss"]["unexplained"] for r in rows)
    reasons = defaultdict(int)
    for r in rows:
        for k, v in r["ss"]["by_reason"].items():
            reasons[k] += v

    print(f"records={len(rows)}  errors={errors}  layers={sorted({r['layer'] for r in rows})}  "
          f"eps_rel(1st)={rows[0].get('eps') if rows else None}")
    print("\n== SINGLE-STEP equivalence (kernel vs production, identical frozen state) ==")
    print(f"  EXACT agreement: {exact}/{tot} = {100.0*exact/max(tot,1):.4f}%   (reported independently of tolerance)")
    print(f"  disagreements={dis}  by reason={dict(reasons)}")
    print(f"  UNEXPLAINED (hard + seed_mismatch) = {unexpl}")

    # first divergence across the run (earliest flush, then position)
    firsts = [r for r in rows if r["ss"]["first_div"]]
    if firsts:
        firsts.sort(key=lambda r: (r["seq"], r["flush"], r["ss"]["first_div"]["pos"]))
        fd = firsts[0]
        print(f"  first divergent decision: layer={fd['layer']} b={fd['b']} g={fd['g']} "
              f"seq={fd['seq']} flush={fd['flush']} pos={fd['ss']['first_div']['pos']:.0f} "
              f"stage={fd['ss']['first_div']['stage']} reason={fd['ss']['first_div']['reason']}")
    hard_rows = sorted((r for r in rows if r["ss"]["unexplained"] > 0),
                       key=lambda r: -r["ss"]["unexplained"])[:8]
    for r in hard_rows:
        ex = r["ss_details"][:3]
        print(f"    UNEXPLAINED layer={r['layer']} b={r['b']} g={r['g']} seq={r['seq']} "
              f"flush={r['flush']}: {r['ss']['unexplained']} e.g. "
              + "; ".join(f"pos{d['pos']:.0f} {d['stage']} cs{d['cs']}->cp{d['cp']} {d['reason']}" for d in ex if not d['explained']))
    cl1 = [r["ss"]["count_l1"] for r in rows] or [0]
    mpd = [r["ss"]["maxpos_absdiff"] for r in rows] or [0.0]
    print(f"  per-flush misrouted count_l1 max={max(cl1)} mean={statistics.mean(cl1):.3f}; "
          f"max-position abs diff max={max(mpd):.0f}")

    pr = [r["postrope_absmax"] for r in rows]
    pr_max = max(pr) if pr else 0.0
    print(f"\n== POST-RoPE key materialization vs _ladder_token_keys (S3 storage space) ==")
    print(f"  max abs diff over all lanes = {pr_max:.3e}")

    print("\n== STATEFUL MIRROR (independent PROD replica drift) ==")
    mt = sum(r["mirror"]["total"] for r in rows)
    me = sum(r["mirror"]["exact"] for r in rows)
    print(f"  tokens={mt}  exact={me} ({100.0*me/max(mt,1):.4f}%)")
    firstdiv = []
    by_s = defaultdict(list)
    for r in rows:
        by_s[(r["rank"], r["layer"], r["b"], r["g"], r["seq"])].append(r)
    for key, rs in by_s.items():
        rs.sort(key=lambda r: r["flush"])
        fd = next((r["flush"] for r in rs if r["mirror"]["dis"] > 0), None)
        firstdiv.append(fd if fd is not None else -1)
    div = [f for f in firstdiv if f >= 0]
    print(f"  samples={len(firstdiv)} diverged={len(div)} never={firstdiv.count(-1)}"
          + (f"  first-divergence flush: min={min(div)} median={statistics.median(div):.1f} max={max(div)}" if div else ""))
    drift = [r["drift"]["cos_min"] for r in rows if r["drift"]["cos_min"] == r["drift"]["cos_min"]]
    if drift:
        print(f"  centroid drift cos-sim (min over alive, by index; valid pre-divergence): "
              f"worst={min(drift):.5f} median={statistics.median(drift):.5f}")

    post_ok = pr_max < 1e-3
    verdict = (errors == 0) and (gaps == 0) and (unexpl == 0) and post_ok
    print(f"\n== VERDICT: {'PASS' if verdict else 'FAIL'} ==")
    print(f"  errors={errors} (need 0)  record_gaps={gaps} (need 0)  "
          f"unexplained_disagreements={unexpl} (need 0)  postrope_ok={post_ok} (<1e-3)")
    if verdict:
        print("  => _decide_assign reproduces production; S1/S3 counterfactuals are faithful.")
    else:
        print("  => NOT established. Exact agreement above is informative, but equivalence")
        print("     requires no errors, complete records, zero unexplained disagreements, and")
        print("     matching post-RoPE materialization. Inspect the UNEXPLAINED rows above.")
    return {"verdict": verdict, "exact": exact, "total": tot, "unexplained": unexpl,
            "errors": errors, "gaps": gaps, "postrope_max": pr_max, "by_reason": dict(reasons)}


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m litgpt.log_kv_route_equiv <dir>")
        raise SystemExit(2)
    _aggregate(sys.argv[1])
