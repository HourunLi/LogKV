import numpy as np
import pytest

from litgpt.log_kv_figure4_stats import SpanStats, TrafficStats


def test_span_matches_each_mass_before_pooling():
    stats = SpanStats()
    stats.add("LogKV", [1, 3, 3, 4, 5, 65], [0] * 6, [0, 2, 3, 20, 4, 64])
    stats.add("LogKV", [3.0, 3.0], [2, 2], [6, 7])
    stats.add("Single", [3, 4, 4, 6], [0] * 4, [7, 8, 9, 10])
    rows = {(r["bin"], r["series"]): r for r in stats.rows()}
    # Each w=3 span has weight 1/4, and w=4 has total weight 1 on both sides.
    assert rows["3-4", "LogKV"] == dict(bin="3-4", series="LogKV", n=5, matched=2, p10=2, p25=3, p50=5, p75=20, p90=20)
    assert rows["3-4", "Single"] == dict(bin="3-4", series="Single", n=3, matched=2, p10=7, p25=7, p50=7, p75=8, p90=9)
    for key in [("5-8", "LogKV"), ("5-8", "Single"), ("65+", "LogKV")]:
        assert rows[key]["n"] == 1 and rows[key]["matched"] == 0 and rows[key]["p50"] is None
    assert ("65+", "Single") not in rows
    assert rows["2", "LogKV"]["n"] == 0


def test_span_merge_before_matching():
    serial, merged = SpanStats(), SpanStats()
    for series, masses, spans in [
        ("LogKV", [1, 3, 3, 65], [0, 2, 4, 64]),
        ("LogKV", [3, 3, 4], [4, 5, 8]),
        ("Single", [3, 4, 4], [6, 9, 10]),
        ("Single", [], []),
    ]:
        shard = SpanStats()
        for stats in (serial, shard):
            stats.add(series, masses, [0] * len(masses), spans)
        merged.merge(shard)
    for series in serial.counts:
        np.testing.assert_array_equal(merged.counts[series], serial.counts[series])
        for mass, hist in serial.hist[series].items():
            np.testing.assert_array_equal(merged.hist[series][mass], hist)
    assert merged.rows() == serial.rows()


def test_traffic_future_batches_all_distances_ties_and_document_weights():
    stats = TrafficStats([6, 9])
    # Earlier positions enter later. Flows 0,0,1,2,3 split into {0,0}, {1}, {2,3}.
    # Cluster 4 has two members. Counting it twice in the quantiles changes the middle tier.
    positions = np.arange(12)[::-1]
    batches = [3] * 6 + [7] * 6
    clusters = [0, 1, 2, 3, 4, 4, 2, 3, 3, 4, 4, 4]
    stats.add("a", positions, batches, clusters, [1, 2, 8, 4, 4, 8] + [1] * 6, 12)
    assert stats.rows()[0] == pytest.approx(
        dict(distance=6, low=0.5, medium=3, high=7 / 3, groups=1, n_low=2, n_medium=1, n_high=3, documents=1)
    )
    # Two additional layer/group calls. Document a has twice the groups of document b.
    stats.add("a", positions, batches, clusters, [1] * 12, 12)
    stats.add("b", positions, batches, clusters, [4] * 12, 12)
    assert stats.rows()[0] == pytest.approx(
        dict(distance=6, low=1.125, medium=1.75, high=19 / 12, groups=3, n_low=6, n_medium=3, n_high=9, documents=2)
    )
    assert stats.rows()[1] == dict(
        distance=9, low=None, medium=None, high=None, groups=0, n_low=0, n_medium=0, n_high=0, documents=0
    )
    merged = TrafficStats([6, 9])
    for doc, weights in [("a", [1, 2, 8, 4, 4, 8] + [1] * 6), ("a", [1] * 12), ("b", [4] * 12)]:
        shard = TrafficStats([6, 9])
        shard.add(doc, positions, batches, clusters, weights, 12)
        merged.merge(shard)
    merged.merge(TrafficStats([6, 9]))
    with pytest.raises(ValueError):
        merged.merge(TrafficStats([6, 10]))
    assert merged.rows() == stats.rows()


def test_missing_tier_excludes_whole_group():
    stats = TrafficStats([12])
    stats.add("d", [5, 3, 4, 1, 0], [0, 0, 0, 1, 2], [1, 2, 3, 3, 3], [1] * 5, 6)
    assert stats.rows()[0]["groups"] == stats.rows()[0]["n_low"] == 0


def test_reject_invalid_members():
    with pytest.raises(ValueError):
        SpanStats().add("LogKV", [4], [2], [4])
    with pytest.raises(ValueError):
        TrafficStats([2, 2])
    stats = TrafficStats([8])
    with pytest.raises(ValueError):
        stats.add("a", [0, 0], [0, 1], [0, 2], [1, 1], 8)
    with pytest.raises(ValueError):
        stats.add("a", [0], [0], [0], [1.5], 8)
    with pytest.raises(ValueError):
        stats.add("a", [0], [0], [0], [], 8)


def test_unsigned_inputs_and_sparse_wide_spans():
    stats = SpanStats()
    for series in ("Single", "LogKV"):
        stats.add(series, np.array([2], np.uint8), [0], np.array([2**34], np.uint64))
    assert stats.rows()[0]["p90"] == 2**34
    with pytest.raises(ValueError):
        stats.add("Single", [2], np.array([9], np.uint32), np.array([1], np.uint32))
    with pytest.raises(ValueError):
        stats.add("Single", [2], [0], np.array([2**63], np.uint64))


def test_weighted_median_at_exact_fractional_boundary():
    stats = SpanStats()
    for w, n in [(5, 7), (6, 14), (7, 9)]:
        stats.add("LogKV", [w] * 20, [0] * 20, [10] * n + [20] * (20 - n))
        stats.add("Single", [w], [0], [10])
    # 7/20 + 14/20 + 9/20 is exactly half the matched mass.
    assert stats.rows()[4]["p50"] == 10
