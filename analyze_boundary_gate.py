#!/usr/bin/env python3
"""Boundary-aligned routing-pressure gate for SemanticLogKV. Python 3.8+, standard library.

Reads Stage 1 routing records (``litgpt/log_kv_routing_diag.py``, one JSONL per rank) plus a
document-boundary metadata file, and asks one question: **under a fully occupied cluster budget,
does a document boundary produce measurable routing pressure?** If it does not, reserved capacity
has nothing to capture and the reservation arms need not be run.

No model, GPU or ``litgpt`` import: the records and the boundary file are the whole input, so the
same analysis serves any routing policy (``seed_stop`` on or off, any ``K_max``) and any length.

Flush classes, from each flush's own position span against the boundary list:

* ``cold``    -- ``active_before == 0`` (all tokens are orphans by construction); excluded.
* ``pre``     -- no boundary at or before ``max_pos``; the first document's steady state.
* ``mixed``   -- a boundary falls strictly inside the span, so one FPS batch spans two documents.
* ``post<d>`` -- entirely at or after a boundary, ``d`` flushes since the first such flush.
* ``within``  -- ``d >= horizon``; steady state inside the current document.

Effects are **paired within a lane**: lane scales differ by orders of magnitude across layers, so
only within-lane ratios may be pooled. Each (rank, layer, b, g) lane is compared against two anchors,
because they fail in opposite directions:

* ``pre``   -- the lane's median over the first document (class ``pre``), which no boundary can
  contaminate. This is the anchor the verdict uses.
* ``local`` -- the lane's median over the last ``--ref-window`` steady-state flushes before this
  boundary. More local, but with only a few flushes per document a *sustained* shift leaks into it
  and cancels the effect it is meant to measure, so read it as a lower bound.

Aggregates report ratio quantiles, the fraction of lanes that moved up, and an exact two-sided sign
test. The sign test is a test of direction only -- a unanimous but negligible move is significant --
so always read it next to ``delta_p50``.

Transient vs sustained is read off the ``d`` profile against the ``pre`` anchor: a spike at
``d <= 0`` back under ``--sustained`` by the largest observed ``d`` is transient; one still above it
is a sustained shift. ``s_winner`` quantiles are normalised by each lane's ``r2 = lambda_attach * s_h``.

The nearest-neighbour fields are written only every ``LOGKV_ROUTING_DIAG_NN_STRIDE``-th flush
(default 4). With a few flushes per document that stride can land entirely on boundary flushes,
leaving ``nn_p50_n`` unpairable; run the gate's collection pass with the stride at 1.

Usage::

    python analyze_boundary_gate.py --diag <routing diag dir> --boundaries <file.json> --out <dir>

The boundary file is written by whatever builds the prompts, after tokenisation and truncation::

    {"flush_tokens": 2048,
     "sequences": [{"seq": 0, "label": "contiguous", "boundaries": [8192, 16384, 24576],
                    "documents": [{"id": "doc_a", "start": 0}, {"id": "doc_b", "start": 8192}]}]}

``seq`` indexes sequences in the order the collector saw them (it resets on a position rewind, so
the numbering matches across layers); ``boundaries`` are the positions of the first token of each
new document, strictly increasing. ``label`` and ``documents`` are optional and only label output.
"""

from __future__ import annotations

import argparse
import json
import math
from csv import DictWriter
from pathlib import Path
from statistics import median

# metric -> (record field or derived name, higher means more routing pressure)
PRESSURE = ("orphan_frac", "sw_p50_n", "sw_p90_n", "nn_p50_n")
METRICS = ("orphan_frac", "admission_rate", "sw_p10_n", "sw_p25_n", "sw_p50_n", "sw_p75_n",
           "sw_p90_n", "nn_p50_n", "attach_gap_p50")
LANE_KEYS = ("rank", "layer", "b", "g")

_lines: list[str] = []


def say(text: str = "") -> None:
    _lines.append(text)


def require(ok: object, message: str) -> None:
    if not ok:
        raise SystemExit("error: " + message)


def fmt(value: float | None, digits: int = 5) -> str:
    return "NA" if value is None or not math.isfinite(value) else f"{value:.{digits}g}"


def quantile(values, p: float) -> float | None:
    """Linear-interpolated quantile of the finite values, or None when there are none."""
    xs = sorted(v for v in values if v is not None and math.isfinite(v))
    if not xs:
        return None
    i = (len(xs) - 1) * p
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def qs(values) -> str:
    xs = list(values)
    return "/".join(fmt(quantile(xs, p)) for p in (0.1, 0.5, 0.9))


def sign_test(n_up: int, n: int) -> float | None:
    """Exact two-sided binomial p for n_up successes in n trials at p=1/2."""
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(n_up, n - n_up) + 1))
    return min(1.0, 2.0 * tail / float(2 ** n))


def save(out: Path, name: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (out / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------

def read_records(diag: Path) -> list[dict]:
    paths = sorted(diag.glob("routing_diag_rank*.jsonl"))
    require(paths, f"no routing_diag_rank*.jsonl in {diag}")
    seen: set[tuple] = set()
    records: list[dict] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for n, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                require("error" not in rec, f"{path.name}:{n} collector error: {rec.get('error')}")
                key = tuple(rec[k] for k in LANE_KEYS) + (rec["seq"], rec["flush"])
                require(key not in seen, f"{path.name}:{n} duplicate record {key}")
                seen.add(key)
                records.append(rec)
    return records


def read_boundaries(path: Path, observed: set[int]) -> dict[int, dict]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(meta.get("sequences"), list) and meta["sequences"],
            f"{path} has no non-empty 'sequences' list")
    out: dict[int, dict] = {}
    for entry in meta["sequences"]:
        seq = int(entry["seq"])
        require(seq not in out, f"{path} repeats seq {seq}")
        bounds = [int(b) for b in entry.get("boundaries", [])]
        require(all(b > 0 for b in bounds), f"seq {seq}: boundaries must be > 0 (position of a document's first token)")
        require(all(a < b for a, b in zip(bounds, bounds[1:])), f"seq {seq}: boundaries must be strictly increasing")
        out[seq] = {"boundaries": bounds, "label": entry.get("label", ""),
                    "documents": entry.get("documents", [])}
    missing = sorted(observed - set(out))
    require(not missing, f"{path} has no entry for observed sequences {missing}")
    return out


# ---------------------------------------------------------------------------
# flush geometry and classification
# ---------------------------------------------------------------------------

def flush_spans(records: list[dict]) -> dict[tuple, dict]:
    """(seq, flush) -> span, after checking every lane agrees on it."""
    spans: dict[tuple, dict] = {}
    for rec in records:
        key = (rec["seq"], rec["flush"])
        span = {"min_pos": rec["min_pos"], "max_pos": rec["max_pos"], "n_tokens": rec["n_tokens"]}
        if key in spans:
            require(spans[key] == span,
                    f"seq {key[0]} flush {key[1]}: lanes disagree on the position span "
                    f"({spans[key]} vs {span}); the records mix different inputs")
        else:
            spans[key] = span
    for (seq, flush), span in spans.items():
        require(span["max_pos"] >= span["min_pos"], f"seq {seq} flush {flush}: max_pos < min_pos")
    for seq in {k[0] for k in spans}:
        flushes = sorted(k[1] for k in spans if k[0] == seq)
        require(flushes == list(range(len(flushes))), f"seq {seq}: flush indices are not 0..n-1 ({flushes})")
        ordered = [spans[seq, f]["min_pos"] for f in flushes]
        require(all(a < b for a, b in zip(ordered, ordered[1:])), f"seq {seq}: flushes are not in increasing position order")
    return spans


def classify(spans: dict[tuple, dict], boundaries: dict[int, dict], horizon: int) -> dict[tuple, dict]:
    """(seq, flush) -> class, d (flushes since the boundary), boundary, straddle fraction."""
    out: dict[tuple, dict] = {}
    for seq, meta in boundaries.items():
        bounds = meta["boundaries"]
        flushes = sorted(k[1] for k in spans if k[0] == seq)
        # first flush lying entirely at or after each boundary
        first_after = {b: next((f for f in flushes if spans[seq, f]["min_pos"] >= b), None) for b in bounds}
        for flush in flushes:
            span = spans[seq, flush]
            current = [b for b in bounds if b <= span["max_pos"]]
            info = {"class": "pre", "d": None, "boundary": None, "straddle_frac": None}
            if current:
                b = current[-1]
                if b > span["min_pos"]:
                    width = span["max_pos"] - span["min_pos"] + 1
                    info = {"class": "mixed", "d": -1, "boundary": b,
                            "straddle_frac": (span["max_pos"] - b + 1) / width if width > 0 else None}
                else:
                    start = first_after[b]
                    d = flush - start if start is not None else None
                    info = {"class": "within" if d is not None and d >= horizon else f"post{d}",
                            "d": d, "boundary": b, "straddle_frac": None}
            out[seq, flush] = info
    return out


# ---------------------------------------------------------------------------
# per-lane metrics
# ---------------------------------------------------------------------------

def lane_metrics(rec: dict) -> dict:
    """Normalised pressure metrics for one (lane, flush) record; None where unavailable."""
    n_tokens = rec["n_tokens"]
    r2 = rec["r2"]
    scale = r2 if isinstance(r2, (int, float)) and r2 > 0 and math.isfinite(r2) else None

    def over_r2(field):
        value = rec.get(field)
        if value is None or scale is None or not math.isfinite(value):
            return None
        return value / scale

    return {
        "orphan_frac": rec["n_orphan"] / n_tokens if n_tokens else None,
        "admission_rate": rec.get("admission_rate"),
        "sw_p10_n": over_r2("s_winner_p10"),
        "sw_p25_n": over_r2("s_winner_p25"),
        "sw_p50_n": over_r2("s_winner_p50"),
        "sw_p75_n": over_r2("s_winner_p75"),
        "sw_p90_n": over_r2("s_winner_p90"),
        "nn_p50_n": over_r2("nn_p50"),
        "attach_gap_p50": rec.get("attach_gap_p50"),
    }


def build_table(records: list[dict]) -> dict[tuple, dict]:
    """(lane, seq, flush) -> {metrics, bookkeeping}."""
    table: dict[tuple, dict] = {}
    for rec in records:
        lane = tuple(rec[k] for k in LANE_KEYS)
        row = lane_metrics(rec)
        row.update(cold=bool(rec["cold_start"]), active_before=rec["active_before"],
                   n_free=rec["n_free"], new_clusters=rec["new_clusters"], K_max=rec["K_max"],
                   seed_stop=bool(rec["seed_stop"]), n_tokens=rec["n_tokens"],
                   attach_r2=rec["r2"], seed_r2=rec.get("seed_r2"),
                   historical=rec.get("historical"))
        table[lane + (rec["seq"], rec["flush"])] = row
    return table


# ---------------------------------------------------------------------------
# paired boundary effects
# ---------------------------------------------------------------------------

def lane_effects(table: dict[tuple, dict], spans: dict[tuple, dict], classes: dict[tuple, dict],
                 boundaries: dict[int, dict], ref_window: int) -> list[dict]:
    """One row per (lane, boundary, d): the metric and its ratio/delta against both anchors."""
    lanes = sorted({key[:4] for key in table})
    rows: list[dict] = []

    def med(lane, seq, flushes, metric):
        values = [table[lane + (seq, f)][metric] for f in flushes if (lane + (seq, f)) in table]
        values = [v for v in values if v is not None and math.isfinite(v)]
        return median(values) if values else None

    for lane in lanes:
        for seq, meta in boundaries.items():
            flushes = sorted(k[1] for k in spans if k[0] == seq)
            warm = [f for f in flushes if (lane + (seq, f)) in table and not table[lane + (seq, f)]["cold"]]
            # anchor 1: the first document, which no boundary can contaminate
            pre_flushes = [f for f in warm if classes[seq, f]["class"] == "pre"]
            pre_ref = {m: med(lane, seq, pre_flushes, m) for m in METRICS}
            for b in meta["boundaries"]:
                before = [f for f in warm if spans[seq, f]["max_pos"] < b]
                if not before:
                    continue
                # anchor 2: steady-state flushes only, so a post-boundary tail does not leak in
                steady = [f for f in before if classes[seq, f]["class"] in ("pre", "within")]
                fallback = not steady
                ref_flushes = (before if fallback else steady)[-ref_window:]
                local_ref = {m: med(lane, seq, ref_flushes, m) for m in METRICS}
                for flush in flushes:
                    info = classes[seq, flush]
                    key = lane + (seq, flush)
                    if info["boundary"] != b or key not in table or table[key]["cold"]:
                        continue
                    row = {"rank": lane[0], "layer": lane[1], "b": lane[2], "g": lane[3],
                           "seq": seq, "label": meta["label"], "boundary": b, "flush": flush,
                           "class": info["class"], "d": info["d"],
                           "straddle_frac": info["straddle_frac"],
                           "n_pre_flushes": len(pre_flushes), "n_local_flushes": len(ref_flushes),
                           "local_ref_fallback": fallback,
                           "active_before": table[key]["active_before"],
                           "n_free": table[key]["n_free"], "new_clusters": table[key]["new_clusters"]}
                    for metric in METRICS:
                        value = table[key][metric]
                        row[metric] = value
                        for anchor, reference in (("pre", pre_ref[metric]), ("local", local_ref[metric])):
                            row[f"{metric}_{anchor}"] = reference
                            row[f"{metric}_delta_{anchor}"] = (
                                None if value is None or reference is None else value - reference)
                            row[f"{metric}_ratio_{anchor}"] = (
                                None if value is None or reference is None or reference <= 0
                                else value / reference)
                    rows.append(row)
    return rows


def aggregate(rows: list[dict], scope: str, key_of, anchor: str) -> list[dict]:
    """Pool within-lane ratios/deltas over lanes, per (scope key, d, metric)."""
    out: list[dict] = []
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((key_of(row), row["d"]), []).append(row)
    for (key, d), items in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        for metric in METRICS:
            ratios = [r[f"{metric}_ratio_{anchor}"] for r in items if r[f"{metric}_ratio_{anchor}"] is not None]
            deltas = [r[f"{metric}_delta_{anchor}"] for r in items if r[f"{metric}_delta_{anchor}"] is not None]
            if not deltas:
                continue
            n_up = sum(1 for v in deltas if v > 0)
            n_flat = sum(1 for v in deltas if v == 0)
            out.append({
                "anchor": anchor, "scope": scope, "key": key, "d": d, "metric": metric,
                "n_lanes": len(deltas), "n_zero_ref": len(deltas) - len(ratios),
                "ratio_p10": quantile(ratios, 0.1), "ratio_p50": quantile(ratios, 0.5),
                "ratio_p90": quantile(ratios, 0.9),
                "delta_p50": quantile(deltas, 0.5),
                "frac_up": n_up / len(deltas), "n_flat": n_flat,
                "sign_p": sign_test(n_up, len(deltas) - n_flat),
            })
    return out


def verdict(agg: list[dict], metric: str, sustained: float, anchor: str = "pre") -> tuple[str, str]:
    """Spike / transient / sustained for one metric, from the pooled d profile."""
    profile = {row["d"]: row for row in agg
               if row["scope"] == "all" and row["metric"] == metric and row["anchor"] == anchor}
    if not profile:
        return "NA", "no paired observations"
    early = [profile[d]["ratio_p50"] for d in (-1, 0) if d in profile and profile[d]["ratio_p50"] is not None]
    peak = max(early) if early else None
    if peak is None:
        return "NA", f"no ratio at d<=0 against the {anchor} anchor (missing or zero reference)"
    if peak < sustained:
        return "no spike", f"peak median ratio {fmt(peak, 4)} at d<=0 is below {sustained}"
    later = sorted(d for d in profile if d is not None and d >= 1 and profile[d]["ratio_p50"] is not None)
    if not later:
        return "spike, decay unobserved", f"peak {fmt(peak, 4)}; no flush at d>=1 in this input"
    tail = profile[later[-1]]["ratio_p50"]
    if tail >= sustained:
        return "sustained", f"peak {fmt(peak, 4)}, still {fmt(tail, 4)} at d={later[-1]}"
    return "transient", f"peak {fmt(peak, 4)}, back to {fmt(tail, 4)} by d={later[-1]}"


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag", type=Path, required=True, help="directory holding routing_diag_rank*.jsonl")
    ap.add_argument("--boundaries", type=Path, required=True, help="document-boundary metadata JSON")
    ap.add_argument("--out", type=Path, default=Path("boundary_gate"), help="output directory")
    ap.add_argument("--horizon", type=int, default=2,
                    help="flushes after a boundary still called post<d>; d >= horizon is steady state (default 2). "
                         "A 32K input at 2048-token flushes gives 16 flushes, so 8K documents are 4 flushes each "
                         "and only d in {2, 3} is steady state at the default")
    ap.add_argument("--ref-window", type=int, default=2,
                    help="steady-state flushes before a boundary used as the local anchor (default 2)")
    ap.add_argument("--sustained", type=float, default=1.10, help="median ratio above which pressure counts as raised (default 1.10)")
    ap.add_argument("--require-saturated", action="store_true",
                    help="fail unless every non-cold flush has a fully occupied budget (the B-arm premise)")
    opt = ap.parse_args()
    require(opt.horizon >= 1 and opt.ref_window >= 1, "--horizon and --ref-window must be >= 1")

    records = read_records(opt.diag)
    spans = flush_spans(records)
    bounds = read_boundaries(opt.boundaries, {k[0] for k in spans})
    classes = classify(spans, bounds, opt.horizon)
    table = build_table(records)
    opt.out.mkdir(parents=True, exist_ok=True)

    policies = {(r["K_max"], bool(r["seed_stop"])) for r in records}
    say(f"{len(records)} records, {len({k[:4] for k in table})} lanes, "
        f"{len(spans)} (seq, flush) spans, policies(K_max, seed_stop)={sorted(policies)}")
    if len(policies) > 1:
        say("WARNING: the directory mixes routing policies; split it before comparing arms.")
    historical = {row["historical"] for row in table.values()}
    seeds = {phase: sorted({row["seed_r2"] / row["attach_r2"]
                            for row in table.values() if row["cold"] is (phase == "cold")
                            and row["seed_r2"] is not None and row["attach_r2"]})
             for phase in ("cold", "warm")}
    if any(seeds.values()):
        say("Seeding radius as a multiple of the lane's attach radius r2 = lambda_attach * s_h "
            f"(cold {[fmt(v, 4) for v in seeds['cold']]}, warm {[fmt(v, 4) for v in seeds['warm']]}); "
            f"history-aware coverage: {sorted(str(h) for h in historical)}")
    else:
        say("No seed_r2 field: these records predate the split seeding radius, so the arm is "
            "identified by (K_max, seed_stop) alone.")

    # the gate's premise: a fully occupied budget, so pressure cannot be relieved by opening a cluster
    warm = [(key, row) for key, row in table.items() if not row["cold"]]
    full = sum(1 for _, row in warm if row["active_before"] >= row["K_max"])
    opened = sum(row["new_clusters"] for _, row in warm)
    say(f"Warm flushes: {len(warm)}; budget fully occupied in {full} ({100 * full / max(len(warm), 1):.2f}%); "
        f"clusters opened after the cold flush: {opened}")
    if full != len(warm):
        message = ("the budget is not fully occupied on every warm flush, so this is not a clean "
                   "B-arm gate: pressure can be relieved by opening a cluster")
        require(not opt.require_saturated, message)
        say(f"WARNING: {message}.")

    say()
    say("Flush classes (seq, flush, span, class, d, boundary, straddle):")
    class_rows = []
    for (seq, flush), info in sorted(classes.items()):
        span = spans[seq, flush]
        cold = any(table[k]["cold"] for k in table if k[4:] == (seq, flush))
        label = "cold" if cold else info["class"]
        class_rows.append({"seq": seq, "label": bounds[seq]["label"], "flush": flush,
                           "min_pos": span["min_pos"], "max_pos": span["max_pos"],
                           "n_tokens": span["n_tokens"], "class": label, "d": info["d"],
                           "boundary": info["boundary"], "straddle_frac": info["straddle_frac"]})
        say(f"  seq{seq} f{flush:02} [{span['min_pos']}, {span['max_pos']}] {label}"
            + (f" d={info['d']}" if info["d"] is not None else "")
            + (f" b={info['boundary']}" if info["boundary"] else "")
            + (f" straddle={fmt(info['straddle_frac'], 3)}" if info["straddle_frac"] is not None else ""))
    save(opt.out, "flush_classes.csv", class_rows)

    effects = lane_effects(table, spans, classes, bounds, opt.ref_window)
    require(effects, "no boundary had a usable reference window; check the boundary positions against the spans")
    save(opt.out, "boundary_effect_lane.csv", effects)

    agg = [row for anchor in ("pre", "local")
           for row in (aggregate(effects, "all", lambda r: "all", anchor)
                       + aggregate(effects, "layer", lambda r: r["layer"], anchor)
                       + aggregate(effects, "group", lambda r: r["g"], anchor)
                       + aggregate(effects, "seq", lambda r: f"seq{r['seq']}", anchor))]
    save(opt.out, "boundary_effect_agg.csv", agg)

    fallbacks = sum(1 for r in effects if r["local_ref_fallback"])
    if fallbacks:
        say(f"WARNING: {fallbacks}/{len(effects)} rows had no steady-state flush before their boundary, so their "
            f"local anchor fell back to the adjacent flushes; the pre anchor is unaffected.")
    thin = [m for m in PRESSURE
            if not [r for r in agg if r["anchor"] == "pre" and r["scope"] == "all" and r["metric"] == m]]
    if thin:
        say(f"WARNING: no paired observations for {', '.join(thin)}. The nearest-neighbour fields are written "
            f"every LOGKV_ROUTING_DIAG_NN_STRIDE-th flush (default 4); with a few flushes per document that "
            f"stride can miss the reference window entirely. Re-collect with the stride at 1.")

    for anchor, note in (("pre", "the lane's first-document median (clean anchor; the verdict uses this)"),
                         ("local", f"the lane's last {opt.ref_window} steady-state flushes before the boundary "
                                   "(a sustained shift leaks in, so this reads as a lower bound)")):
        say()
        say(f"Paired within-lane ratio to {note}.")
        say("d=-1 mixed flush, d=0 first whole flush of the new document. ratio p10/50/90, frac_up, sign p.")
        say("The sign test reads direction only -- weigh it against delta50.")
        for metric in METRICS:
            rows = [r for r in agg if r["anchor"] == anchor and r["scope"] == "all" and r["metric"] == metric]
            if not rows:
                continue
            say(f"  {metric}")
            for row in sorted(rows, key=lambda r: (r["d"] is None, r["d"])):
                say(f"    d={str(row['d']):>4} n={row['n_lanes']:<5} "
                    f"{fmt(row['ratio_p10'],4)}/{fmt(row['ratio_p50'],4)}/{fmt(row['ratio_p90'],4)} "
                    f"delta50={fmt(row['delta_p50'],4)} up={row['frac_up']:.3f} p={fmt(row['sign_p'],3)}"
                    + (f" zero_ref={row['n_zero_ref']}" if row["n_zero_ref"] else ""))

    say()
    say(f"Verdict per pressure metric, against the pre anchor (raised = median ratio >= {opt.sustained}):")
    for metric in PRESSURE:
        call, why = verdict(agg, metric, opt.sustained, "pre")
        say(f"  {metric:<16} {call:<24} {why}")
    say("A 'no spike' on orphan_frac and sw_p50_n means a boundary creates no routing pressure the")
    say("existing centres cannot absorb: reserved capacity would have nothing to capture here.")

    say()
    say("Per-layer orphan_frac ratio to the pre anchor, by distance from the boundary:")
    for layer in sorted({r["layer"] for r in effects}):
        cells = {r["d"]: r for r in agg if r["anchor"] == "pre" and r["scope"] == "layer"
                 and r["key"] == layer and r["metric"] == "orphan_frac"}
        parts = " ".join(f"d{d}={fmt(cells[d]['ratio_p50'], 4)}" for d in sorted(cells) if d is not None)
        say(f"  L{layer:02} {parts}")

    report = "\n".join(_lines) + "\n"
    (opt.out / "gate_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
