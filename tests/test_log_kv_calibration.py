"""Regression tests for log_kv_calibration (review pt 7): the deferred-until-set
radius interface, table round-trip, and the aggregator that builds a fillable
table from pooled percentiles."""

import json

import pytest

pytest.importorskip("torch")

from litgpt.log_kv_calibration import CalibEntry, CalibrationTable, _aggregate, _percentiles


def test_radius_inert_until_calibrated():
    e = CalibEntry(stats={"nn_sqdist": {"p50": 0.5}})
    with pytest.raises(RuntimeError):
        e.radius("attach", 1.3)
    e.attach_mult, e.reference = 2.0, "s_h"
    assert abs(e.radius("attach", 1.3) - 2.6) < 1e-9
    e.reference = "nn_sqdist.p50"          # scale a measured percentile instead of s_h
    assert abs(e.radius("attach", 1.3) - 1.0) < 1e-9


def test_table_roundtrip(tmp_path):
    t = CalibrationTable(temporal_normalize=True)
    t.set_entry(8, 0, "pre", CalibEntry(stats={"nn_sqdist": {"p50": 0.5}}, attach_mult=2.0, reference="s_h"))
    t.set_entry(8, 0, "post", CalibEntry(stats={}, seed_stop_mult=0.7))
    p = str(tmp_path / "t.json")
    t.to_json(p)
    back = CalibrationTable.from_json(p)
    assert back.temporal_normalize is True
    assert back.entry(8, 0, "pre").attach_mult == 2.0 and back.entry(8, 0, "pre").reference == "s_h"
    assert back.entry(8, 0, "post").seed_stop_mult == 0.7
    assert back.entry(8, 0, "post").attach_mult is None   # deferred


def test_percentiles():
    pc = _percentiles([float(i) for i in range(101)])
    assert abs(pc["p50"] - 50) < 1e-9 and abs(pc["p99"] - 99) < 1e-9 and pc["n"] == 101
    assert _percentiles([])["n"] == 0


def test_aggregator_builds_table(tmp_path):
    with open(tmp_path / "calib_rank0.jsonl", "w") as fh:
        for flush in range(2):
            fh.write(json.dumps({
                "rank": "0", "layer": 8, "b": 0, "g": 0, "seq": 0, "flush": flush, "n_tokens": 10,
                "seg_eta": 1.0, "seg_g0": 1.0, "lam": 1.0, "s_h": 1.1, "pos_gap": [1.0],
                "pre": {"nn_sqdist": [0.2, 0.4]}, "post": {"nn_sqdist": [0.9, 1.1]}}) + "\n")
    out = str(tmp_path / "table.json")
    _aggregate(str(tmp_path), out)
    back = CalibrationTable.from_json(out)
    assert back.entry(8, 0, "pre").stats["nn_sqdist"]["n"] == 4   # 2 vals x 2 flushes
    assert back.entry(8, 0, "post").attach_mult is None            # still deferred
