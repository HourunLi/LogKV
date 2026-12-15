"""Exercise the boundary-aligned routing-pressure gate on synthetic Stage-1 records."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

import analyze_boundary_gate as gate

ROOT = Path(__file__).resolve().parents[1]
FLUSH, NFLUSH, KMAX = 2048, 16, 24
ALIGNED = [8192, 16384, 24576]          # each boundary starts a flush
MISALIGNED = [9000, 17000, 25000]       # each boundary falls inside a flush
BASE = 0.05
PROFILES = {
    "transient": {-1: 0.22, 0: 0.30, 1: 0.08, 2: 0.051, 3: 0.05},
    "sustained": {-1: 0.22, 0: 0.30, 1: 0.26, 2: 0.24, 3: 0.23},
    "flat": {},
}


def _distance(bounds, flush):
    lo, hi = flush * FLUSH, flush * FLUSH + FLUSH - 1
    at_or_before = [b for b in bounds if b <= hi]
    if not at_or_before:
        return None
    b = at_or_before[-1]
    if b > lo:
        return -1
    return flush - next(f for f in range(NFLUSH) if f * FLUSH >= b)


def write_run(folder, profile, *, seqs=None, nn_stride=1, unsaturated=()):
    """A routing_diag JSONL plus its boundary file, with `profile` injected per distance."""
    folder.mkdir(parents=True, exist_ok=True)
    seqs = seqs if seqs is not None else {0: ALIGNED, 1: MISALIGNED}
    rows = []
    for seq, bounds in seqs.items():
        for flush in range(NFLUSH):
            frac = PROFILES[profile].get(_distance(bounds, flush), BASE)
            for layer in range(4):
                for g in range(2):
                    cold = flush == 0
                    scale = 1.0 + layer      # a per-layer distance scale, as a calibrated s_h gives
                    active = 0 if cold else (20 if flush in unsaturated else KMAX)
                    row = {
                        "rank": "0", "layer": layer, "b": 0, "g": g, "seq": seq, "flush": flush,
                        "n_tokens": FLUSH, "min_pos": flush * FLUSH, "max_pos": flush * FLUSH + FLUSH - 1,
                        "n_orphan": FLUSH if cold else int(round(frac * FLUSH)),
                        "cold_start": cold, "admission_rate": 0.0 if cold else 1.0 - frac, "r2": scale,
                        "s_winner_p10": 0.2 * scale,
                        "s_winner_p50": scale * (1.0 + 4.0 * (frac - BASE)),
                        "s_winner_p90": 3.0 * scale,
                        "key_norm2": 10.0 * scale, "centroid_norm2": 9.0 * scale,
                        "active_before": active, "active_after": KMAX,
                        "new_clusters": KMAX if cold else 0, "K_max": KMAX, "seed_stop": False,
                        "s_winner_p25": 0.4 * scale, "s_winner_p75": 2.0 * scale,
                        "seed_r2": 3.0 * scale if cold else 1.75 * scale, "historical": True,
                        "attach_gap_p50": 120.0, "attach_gap_p90": 900.0,
                        "n_free": KMAX - active, "seeds_opened": KMAX if cold else 0,
                        "seed_cover": [float(KMAX - i) for i in range(KMAX - 1)] if cold else [],
                    }
                    if flush % nn_stride == 0:
                        row.update(nn_zero_frac=0.01, nn_p50=0.5 * scale, nn_p75=0.9 * scale,
                                   nn_nonzero_p10=0.2 * scale, nn_nonzero_p50=0.6 * scale,
                                   nn4_med=1.4 * scale)
                    rows.append(row)
    with (folder / "routing_diag_rank0.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    (folder / "boundaries.json").write_text(json.dumps(
        {"flush_tokens": FLUSH,
         "sequences": [{"seq": s, "label": f"seq{s}", "boundaries": b} for s, b in seqs.items()]}))
    return folder


def run(folder, out, *extra):
    proc = subprocess.run(
        [sys.executable, "analyze_boundary_gate.py", "--diag", str(folder),
         "--boundaries", str(folder / "boundaries.json"), "--out", str(out), *extra],
        cwd=ROOT, capture_output=True, text=True,
    )
    return proc


def load(folder, out, *extra):
    proc = run(folder, out, *extra)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads(line) for line in (folder / "routing_diag_rank0.jsonl").read_text().splitlines()]
    spans = gate.flush_spans(rows)
    bounds = gate.read_boundaries(folder / "boundaries.json", {k[0] for k in spans})
    classes = gate.classify(spans, bounds, 2)
    return proc.stdout, rows, spans, bounds, classes


def test_aligned_and_misaligned_boundaries_are_classified_apart(tmp_path):
    _, _, _, _, classes = load(write_run(tmp_path / "run", "flat"), tmp_path / "out")
    # a boundary at a flush start leaves no straddling flush; d counts from that flush
    assert [classes[0, f]["class"] for f in range(4, 8)] == ["post0", "post1", "within", "within"]
    assert all(classes[0, f]["straddle_frac"] is None for f in range(NFLUSH))
    # a boundary inside a flush marks it mixed, with the share of the flush past the boundary
    assert classes[1, 4]["class"] == "mixed" and classes[1, 4]["d"] == -1
    assert classes[1, 4]["straddle_frac"] == pytest.approx((10239 - 9000 + 1) / FLUSH)
    assert classes[1, 5]["class"] == "post0"
    assert [classes[s, f]["class"] for s in (0, 1) for f in (1, 2, 3)] == ["pre"] * 6


@pytest.mark.parametrize(
    ("profile", "expected"),
    [("flat", "no spike"), ("transient", "transient"), ("sustained", "sustained")],
)
def test_verdict_separates_transient_from_sustained_pressure(tmp_path, profile, expected):
    report, *_ = load(write_run(tmp_path / "run", profile), tmp_path / "out")
    lines = report.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Verdict per pressure metric"))
    line = next(ln for ln in lines[start:] if ln.strip().startswith("orphan_frac"))
    assert expected in line, report


def test_local_anchor_is_contaminated_by_a_sustained_shift(tmp_path):
    """Why the verdict uses the first-document anchor: the local one cancels a sustained shift."""
    out = tmp_path / "out"
    load(write_run(tmp_path / "run", "sustained"), out)
    with (out / "boundary_effect_agg.csv").open(encoding="utf-8-sig") as handle:
        agg = [r for r in csv.DictReader(handle)
               if r["scope"] == "all" and r["metric"] == "orphan_frac" and r["d"] == "0"]
    ratios = {r["anchor"]: float(r["ratio_p50"]) for r in agg}
    assert ratios["pre"] > 5.0, ratios            # 0.30 / 0.05, the injected shift
    assert ratios["local"] < 2.0, ratios          # the previous document's tail is already raised


def test_nn_stride_that_misses_the_reference_window_is_reported(tmp_path):
    report, *_ = load(write_run(tmp_path / "run", "transient", nn_stride=4), tmp_path / "out")
    assert "no paired observations for nn_p50_n" in report
    assert "stride at 1" in report
    # with every flush recorded the same metric pairs normally
    report, *_ = load(write_run(tmp_path / "dense", "transient", nn_stride=1), tmp_path / "out2")
    assert "no paired observations for nn_p50_n" not in report


def test_unsaturated_budget_warns_and_can_be_made_fatal(tmp_path):
    folder = write_run(tmp_path / "run", "flat", unsaturated=(5,))
    report, *_ = load(folder, tmp_path / "out")
    assert "not a clean B-arm gate" in report
    proc = run(folder, tmp_path / "out2", "--require-saturated")
    assert proc.returncode != 0 and "not a clean B-arm gate" in proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("damage", "error"),
    [("span", "lanes disagree on the position span"),
     ("missing_seq", "has no entry for observed sequences"),
     ("unsorted", "boundaries must be strictly increasing")],
)
def test_malformed_input_is_refused(tmp_path, damage, error):
    folder = write_run(tmp_path / "run", "flat")
    if damage == "span":
        path = folder / "routing_diag_rank0.jsonl"
        lines = path.read_text().splitlines()
        first = json.loads(lines[0])
        first["max_pos"] = 9999
        path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    elif damage == "missing_seq":
        (folder / "boundaries.json").write_text(json.dumps({"sequences": [{"seq": 0, "boundaries": ALIGNED}]}))
    else:
        (folder / "boundaries.json").write_text(json.dumps(
            {"sequences": [{"seq": 0, "boundaries": [8192, 4096]}, {"seq": 1, "boundaries": MISALIGNED}]}))
    proc = run(folder, tmp_path / "out")
    assert proc.returncode != 0 and error in proc.stdout + proc.stderr


def test_split_seeding_radius_is_reported_and_optional(tmp_path):
    report, *_ = load(write_run(tmp_path / "run", "flat"), tmp_path / "out")
    assert "cold ['3'], warm ['1.75']" in report, report
    assert "history-aware coverage: ['True']" in report
    # records written before the radii were split must still analyse
    folder = write_run(tmp_path / "old", "flat")
    path = folder / "routing_diag_rank0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row.pop("seed_r2"), row.pop("historical")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report, *_ = load(folder, tmp_path / "out2")
    assert "predate the split seeding radius" in report


def test_sign_test_matches_the_exact_binomial():
    assert gate.sign_test(0, 0) is None
    assert gate.sign_test(5, 10) == pytest.approx(1.0)
    assert gate.sign_test(10, 10) == pytest.approx(2.0 / 1024)
    assert gate.sign_test(0, 10) == pytest.approx(2.0 / 1024)
    assert gate.sign_test(9, 10) == pytest.approx(2.0 * 11 / 1024)


def test_gate_does_not_import_model_code():
    """The analysis must stay runnable wherever the records land, with no torch or litgpt."""
    proc = subprocess.run(
        [sys.executable, "-c",
         "import sys, analyze_boundary_gate;"
         " assert not [m for m in sys.modules if m == 'torch' or m.startswith('litgpt')], sorted(sys.modules)"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
