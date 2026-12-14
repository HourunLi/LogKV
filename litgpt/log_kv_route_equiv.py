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
  Everything else is unexplained: ``hard`` (a genuine within-stage divergence),
  ``seed_mismatch`` (production opened a cluster the simulator did not, or vice
  versa -- an FPS-selection divergence), or ``ambiguous`` (production's decision
  stage cannot be established from the committed assignment -- e.g. the simulator
  orphaned t but production landed on the winner, which direct-attach and an
  orphan returning by nearest-centroid both produce; admission is NOT attributed
  there). EXACT agreement is reported separately from this tolerance analysis.
  The verdict is PASS only when: no probe errors; record completeness holds
  (contiguous flush indices per sample); every record has a positive valid-token
  count (a zero-valid-token or truncated-to-empty flush must not pass silently);
  record coverage is cross-checked against an external reference (Stage 2A dir or
  a coverage manifest) that is itself COMPLETE -- non-empty, free of probe-error
  rows, with every lane/flush carrying all three arms (PROD, S1, S3) and
  contiguous sequence/flush indices -- with no missing lanes and no truncated
  sequences; and zero unexplained disagreements. Probe errors, missing/empty
  records, a degenerate reference (empty, error-contaminated, arm-incomplete, or
  gappy) and short coverage all force FAIL.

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

Aggregate with::  python -m litgpt.log_kv_route_equiv <dir> [stage2a_dir | manifest.json]
The 2nd arg supplies the coverage reference (required for a true PASS). The
process exits 0 only on VERDICT PASS, 1 otherwise (FAIL or no records), so a
pipeline can gate on the exit status rather than scraping stdout.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from litgpt.log_kv_dual_route_sim import _ARMS, _decide_assign, _reference_seed_r2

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


def _classify_disagreement(cp_valid, sem_cs, sem_cp, admission_slack, seed_stop_slack, ambiguous, eps):
    """Classify one disagreement by the margin of the decision that diverged.

    ``admission_slack`` = s_winner - r2, passed ONLY when a direct/orphan flip is
    reliably established (else None, so admission is never attributed to an
    inactive/unknown mechanism); ``seed_stop_slack`` = coverage - r2, passed ONLY
    when seed-stop is enabled and the simulator opened cs as a seed (else None);
    ``sem_cs``/``sem_cp`` are squared distances to the post-seed centroids of the
    chosen clusters; ``cp_valid`` is False when production's cluster is not a
    simulator candidate (a seed-selection divergence); ``ambiguous`` is True when
    production's decision stage cannot be established from the committed
    assignment alone. Returns (explained: bool, reason: str); anything not
    positively explained is retained as unexplained."""
    if admission_slack is not None and abs(admission_slack) <= eps:
        return True, "admission"
    if cp_valid and abs(sem_cp - sem_cs) <= eps:
        return True, "nearest_tie"
    if seed_stop_slack is not None and abs(seed_stop_slack) <= eps:
        return True, "seed_stop"
    if not cp_valid:
        return False, "seed_mismatch"
    if ambiguous:
        return False, "ambiguous"
    return False, "hard"


def _single_step(xr, real, pos, diag, a_ss, opened, alive0, r2, eps, seed_stop, max_details):
    """Compare the single-step assignment (a_ss) to production (real) and classify
    every disagreement. Returns (summary dict, detail list).

    ``seed_stop`` is production's seed-stop flag: coverage slack is only a valid
    explanation when seed-stop is actually enabled, so we never attribute a
    disagreement to a mechanism that was not in play."""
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

    by_reason = {"admission": 0, "nearest_tie": 0, "seed_stop": 0,
                 "hard": 0, "seed_mismatch": 0, "ambiguous": 0}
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
            w = int(winner[t])
            # Establish production's decision stage only where it is CERTAIN.
            #  - sim direct-attached to cs (= its winner) but prod landed on cp != cs:
            #    direct-attach always lands on the winner, so prod could not have
            #    direct-attached to cp -> prod did not admit t. The direct/orphan
            #    status reliably flipped, so admission is a valid explanation.
            #  - sim orphaned and cp == winner: prod may have admitted (direct) OR
            #    orphaned and returned to the winner by nearest-centroid. The stage
            #    is unknowable from the committed assignment alone -> do NOT
            #    attribute admission; mark ambiguous so it stays unexplained unless
            #    nearest_tie/seed_stop positively account for it.
            #  - sim orphaned and cp != winner: prod also could not direct-attach, so
            #    both orphaned (no status flip) and admission does not apply.
            if bool(direct[t]):
                adm = float(s_winner[t] - r2)
                ambiguous = False
            else:
                adm = None
                ambiguous = (w >= 0 and cp == w)
            # coverage slack is only a real decision boundary when seed-stop is on
            # and the simulator actually opened cs as a seed.
            ss_slack = (cover[cs] - diag.get("seed_r2", r2)) if (seed_stop and cs in cover) else None
            explained, reason = _classify_disagreement(
                cp_valid, sem_cs, sem_cp, adm, ss_slack, ambiguous, eps)
            by_reason[reason] += 1
            if len(details) < max_details:
                details.append({
                    "pos": float(pos[t]), "stage": _STAGE_NAME[int(stage[t])],
                    "cs": cs, "cp": cp, "sem_cs": sem_cs,
                    "sem_cp": (sem_cp if cp_valid else None),
                    "admission_slack": adm, "seed_stop_slack": ss_slack,
                    "explained": explained, "reason": reason,
                })

    unexplained = by_reason["hard"] + by_reason["seed_mismatch"] + by_reason["ambiguous"]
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
                seed_r2 = _reference_seed_r2(cache, b, g, cache.alive[b, g])
                historical = getattr(cache, "_historical", False)
                eps = self._eps_rel * max(r2, 1e-12)
                xr = k_raw[b, g].to(torch.float64)
                real = torch.full((T,), -1, device=dev, dtype=torch.long)
                real[offs] = torch.as_tensor(assign[b, g, :cnt].astype(np.int64), device=dev)

                mu0 = cache.centroid[b, g].to(torch.float64)
                alive0 = cache.alive[b, g].to(torch.bool)
                p_hi0 = cache.p_hi_c[b, g].to(torch.float64)
                a_ss, opened_ss, diag_ss = _decide_assign(
                    xr, mu0, alive0, p_hi0, pos, r2=r2, seg_eta=seg_eta, seg_g0=seg_g0,
                    temporal=True, seed_stop=seed_stop, return_diag=True, historical=historical, seed_r2=seed_r2)
                diag_ss["seed_r2"] = seed_r2
                ss, details = _single_step(xr, real, pos, diag_ss, a_ss, opened_ss,
                                           alive0, r2, eps, seed_stop, self._max_details)
                # nearest_tie compares semantic distances only. For two live candidates
                # also record the full reference costs, without changing the verdict.
                for detail in details:
                    if detail["stage"] != "direct" or not bool(alive0[detail["cp"]]):
                        continue
                    for side in ("cs", "cp"):
                        gap = max(0.0, detail["pos"] - float(p_hi0[detail[side]]))
                        penalty = seg_eta * (gap / (gap + seg_g0))
                        detail["temporal_" + side] = penalty
                        detail["ref_cost_" + side] = detail["sem_" + side] + penalty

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
                    temporal=True, seed_stop=seed_stop, return_diag=True, historical=historical,
                    seed_r2=_reference_seed_r2(cache, b, g, st["alive"]))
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

def _observed_coverage(rows):
    """{(rank,layer,b,g,seq): n_flushes} observed in the equivalence records."""
    from collections import defaultdict
    cov = defaultdict(int)
    for r in rows:
        k = (str(r["rank"]), int(r["layer"]), int(r["b"]), int(r["g"]), int(r["seq"]))
        cov[k] = max(cov[k], int(r["flush"]) + 1)
    return dict(cov)


def _expected_coverage(path):
    """Load the expected per-lane flush coverage AND validate the reference itself.

    ``path`` is either a Stage 2A output directory (``dual_route_rank*.jsonl`` --
    the natural ground truth of which flushes happened; run it with the SAME
    LOGKV_*_LAYERS / _GROUPS filters so the dense layer ids align) or a manifest
    ``.json``. The manifest's ``coverage`` entries are ``[rank, layer, b, g, seq,
    n_flushes]`` or, to assert arm completeness, ``[rank, layer, b, g, seq,
    n_flushes, [arm, ...]]`` (the arms present at EVERY flush of that lane).

    A coverage reference can be present yet degenerate, and such a reference must
    not certify anything. Three such failures are detected here and returned in
    ``meta`` so the verdict can reject them:
      * ``arms_incomplete`` -- a lane/flush whose arm set is not the full
        ``(PROD, S1, S3)``; enumerated whenever the reference carries arms (every
        Stage 2A record does), so a PROD-only Stage 2A dir (S1/S3 collectors
        silently gone) no longer looks fully covered.
      * ``ref_errors`` -- probe-error rows in the reference; a reference that
        mixes valid records with collector errors is contaminated.
      * ``seq_gaps`` / ``flush_gaps`` -- non-contiguous sequence or flush indices,
        so a whole sequence omitted between others is caught.

    Returns ``(cov, meta)`` with ``cov = {(rank,layer,b,g,seq): n_flushes}`` and
    ``meta`` carrying ``source``, ``arms_checked``, ``arms_incomplete``,
    ``ref_errors``, ``seq_gaps``, ``flush_gaps`` and ``required_arms``."""
    import glob
    import re
    from collections import defaultdict

    required = set(_ARMS)
    cov: dict = defaultdict(int)
    arms_seen: dict = defaultdict(set)   # (rank,layer,b,g,seq,flush) -> {arm}
    flushes: dict = defaultdict(set)     # (rank,layer,b,g,seq) -> {flush}
    seqs: dict = defaultdict(set)        # (rank,layer,b,g) -> {seq}
    ref_errors = 0
    arms_checked = False

    def note(rk, ly, b, g, sq, fl):
        k = (str(rk), int(ly), int(b), int(g), int(sq))
        cov[k] = max(cov[k], int(fl) + 1)
        flushes[k].add(int(fl))
        seqs[(str(rk), int(ly), int(b), int(g))].add(int(sq))
        return k

    if os.path.isdir(path):
        source = f"stage2a:{path}"
        for p in sorted(glob.glob(os.path.join(path, "dual_route_rank*.jsonl"))):
            m = re.search(r"dual_route_rank(.+)\.jsonl$", os.path.basename(p))
            frank = m.group(1) if m else "0"
            with open(p) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    if "error" in r:
                        ref_errors += 1
                        continue
                    rk = str(r.get("rank", frank))
                    note(rk, r["layer"], r["b"], r["g"], r["seq"], r["flush"])
                    arm = r.get("arm")
                    if arm is not None:
                        arms_checked = True
                        arms_seen[(rk, int(r["layer"]), int(r["b"]), int(r["g"]),
                                   int(r["seq"]), int(r["flush"]))].add(str(arm))
    else:
        source = f"manifest:{path}"
        with open(path) as fh:
            obj = json.load(fh)
        entries = obj.get("coverage") if isinstance(obj, dict) else None
        if isinstance(entries, list):
            for e in entries:
                try:
                    rk, ly, b, g, sq, n = e[:6]
                    k = note(rk, ly, b, g, sq, int(n) - 1)
                    for fl in range(int(n)):
                        flushes[k].add(fl)
                    arm_list = e[6] if len(e) >= 7 else None
                    if arm_list:
                        arms_checked = True
                        for fl in range(int(n)):
                            arms_seen[(k[0], k[1], k[2], k[3], k[4], fl)].update(
                                str(a) for a in arm_list)
                except (TypeError, ValueError):
                    continue  # skip malformed rows; an all-malformed manifest -> {}

    cov = dict(cov)
    arms_incomplete = sorted(
        (rk, ly, b, g, sq, fl)
        for (rk, ly, b, g, sq), flset in flushes.items()
        for fl in flset
        if arms_seen.get((rk, ly, b, g, sq, fl), set()) != required) if arms_checked else []
    seq_gaps = sorted(k for k, s in seqs.items() if sorted(s) != list(range(max(s) + 1)))
    flush_gaps = sorted(k for k, s in flushes.items() if sorted(s) != list(range(max(s) + 1)))
    meta = {"source": source, "arms_checked": arms_checked, "ref_errors": ref_errors,
            "arms_incomplete": arms_incomplete, "seq_gaps": seq_gaps,
            "flush_gaps": flush_gaps, "required_arms": sorted(required)}
    return cov, meta


def _coverage_check(observed, expected):
    """missing = expected lanes absent from observed; truncated = observed has
    fewer flushes than expected; extra = observed lanes not in expected (a filter
    mismatch -- warned, never a FAIL on its own)."""
    missing = sorted(k for k in expected if k not in observed)
    truncated = sorted(k for k in expected if k in observed and observed[k] < expected[k])
    extra = sorted(k for k in observed if k not in expected)
    return missing, truncated, extra


def _aggregate(out_dir: str, coverage: str | None = None) -> None:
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

    # a record with no valid tokens cannot witness equivalence -- it must not be
    # counted as a silent PASS (a zero-valid-token or truncated-to-empty flush)
    empty_records = sum(1 for r in rows if r["ss"]["total"] <= 0)

    # coverage cross-check: missing lanes and truncated sequences are only
    # detectable against an external expectation, so a true PASS requires one --
    # AND that expectation must itself be complete (all arms, no probe errors, no
    # omitted sequence/flush), else a degenerate reference certifies nothing.
    coverage_verified = False
    missing = truncated = extra = []
    cov_source = None
    cov_empty = False
    ref_errors = 0
    arms_incomplete = seq_gaps = flush_gaps = []
    arms_checked = False
    if coverage is not None:
        observed = _observed_coverage(rows)
        expected, cov_meta = _expected_coverage(coverage)
        cov_source = cov_meta["source"]
        ref_errors = cov_meta["ref_errors"]
        arms_incomplete = cov_meta["arms_incomplete"]
        seq_gaps, flush_gaps = cov_meta["seq_gaps"], cov_meta["flush_gaps"]
        arms_checked = cov_meta["arms_checked"]
        missing, truncated, extra = _coverage_check(observed, expected)
        cov_empty = not expected
        # the reference verifies coverage only when it is non-empty AND complete:
        # no probe errors, no partial-arm or omitted-sequence/flush lanes.
        coverage_verified = (bool(expected) and ref_errors == 0 and not arms_incomplete
                             and not seq_gaps and not flush_gaps)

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
    print(f"  UNEXPLAINED (hard + seed_mismatch + ambiguous) = {unexpl}")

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

    print("\n== RECORD COVERAGE ==")
    print(f"  empty (zero-valid-token) records = {empty_records} (need 0)")
    if coverage_verified:
        print(f"  cross-checked against {cov_source}"
              + ("" if arms_checked else " [no arm info -- arm completeness NOT asserted]"))
        print(f"    missing lanes = {len(missing)} (need 0)  truncated sequences = {len(truncated)} (need 0)"
              + (f"  extra lanes = {len(extra)} [filter mismatch -- not a FAIL]" if extra else ""))
        for k in missing[:6]:
            print(f"    MISSING   rank={k[0]} layer={k[1]} b={k[2]} g={k[3]} seq={k[4]}")
        for k in truncated[:6]:
            print(f"    TRUNCATED rank={k[0]} layer={k[1]} b={k[2]} g={k[3]} seq={k[4]}")
    elif coverage is not None:
        print(f"  coverage reference {cov_source} does NOT verify:")
        if cov_empty:
            print("    EMPTY/invalid -- no coverage at all (empty dir, error-only dir, or")
            print("    empty/malformed manifest). Supply a non-empty, complete reference.")
        if ref_errors:
            print(f"    {ref_errors} probe-error row(s) in the reference -- it mixes valid")
            print("    records with collector errors and cannot be trusted as ground truth.")
        if arms_incomplete:
            print(f"    {len(arms_incomplete)} lane/flush(es) missing an arm (need all of "
                  f"{cov_meta['required_arms']}); e.g. " + ", ".join(
                      f"L{k[1]} b{k[2]} g{k[3]} seq{k[4]} flush{k[5]}" for k in arms_incomplete[:4]))
        if seq_gaps:
            print(f"    {len(seq_gaps)} lane(s) with a non-contiguous sequence index -- a")
            print("    whole sequence was omitted.")
        if flush_gaps:
            print(f"    {len(flush_gaps)} lane(s) with a non-contiguous flush index.")
    else:
        print("  coverage UNVERIFIED -- missing lanes and truncated sequences cannot be")
        print("  detected without a reference. Pass a Stage 2A dir or a coverage manifest")
        print("  as the 2nd arg; a true PASS requires it.")

    post_ok = pr_max < 1e-3
    cov_ok = coverage_verified and not missing and not truncated
    verdict = ((errors == 0) and (gaps == 0) and (unexpl == 0) and post_ok
               and (empty_records == 0) and cov_ok)
    print(f"\n== VERDICT: {'PASS' if verdict else 'FAIL'} ==")
    print(f"  errors={errors} (need 0)  record_gaps={gaps} (need 0)  "
          f"unexplained_disagreements={unexpl} (need 0)  postrope_ok={post_ok} (<1e-3)")
    print(f"  empty_records={empty_records} (need 0)  coverage_verified={coverage_verified} "
          f"(need True)  missing={len(missing)} truncated={len(truncated)} (need 0)")
    print(f"  reference: errors={ref_errors} arms_incomplete={len(arms_incomplete)} "
          f"seq_gaps={len(seq_gaps)} flush_gaps={len(flush_gaps)} (all need 0; "
          f"arms_asserted={arms_checked})")
    if verdict:
        print("  => _decide_assign reproduces production; S1/S3 counterfactuals are faithful.")
    else:
        print("  => NOT established. Exact agreement above is informative, but equivalence")
        print("     requires no errors, complete non-empty records, verified coverage with no")
        print("     missing/truncated lanes, zero unexplained disagreements, and matching")
        print("     post-RoPE materialization. Inspect the UNEXPLAINED/coverage rows above.")
    return {"verdict": verdict, "exact": exact, "total": tot, "unexplained": unexpl,
            "errors": errors, "gaps": gaps, "postrope_max": pr_max, "by_reason": dict(reasons),
            "empty_records": empty_records, "coverage_verified": coverage_verified,
            "missing": len(missing), "truncated": len(truncated),
            "ref_errors": ref_errors, "arms_incomplete": len(arms_incomplete),
            "arms_checked": arms_checked, "seq_gaps": len(seq_gaps),
            "flush_gaps": len(flush_gaps)}


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        print("usage: python -m litgpt.log_kv_route_equiv <dir> [stage2a_dir | coverage_manifest.json]")
        print("  the 2nd arg cross-checks record coverage (missing lanes / truncated")
        print("  sequences); a true PASS requires it. Run Stage 2A with the same")
        print("  LOGKV_*_LAYERS / _GROUPS filters so dense layer ids align.")
        print("  Exit code: 0 on VERDICT PASS, 1 otherwise (FAIL or no records), 2 on")
        print("  this usage error -- so a pipeline can gate on the process status.")
        raise SystemExit(2)
    result = _aggregate(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    # Propagate the verdict through the exit status: a printed "VERDICT: FAIL"
    # (or no records at all) must NOT exit 0, so automated runs detect failures.
    raise SystemExit(0 if (result is not None and result["verdict"]) else 1)
