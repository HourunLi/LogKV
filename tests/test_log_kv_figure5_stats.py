import csv

import pytest

from litgpt.log_kv_figure5_stats import Figure5Stats


def test_paired_fidelity(tmp_path):
    first, second = Figure5Stats(), Figure5Stats()
    first.add(0, 0, [([1, 3, 3, 4, 65], [99, 2, 4, 9, 20], 1, 4), ([4, 4, 66], [8, 12, 3], 4, 4)])
    first.add(0, 0, [([], [], 8, 12), ([], [], 12, 12)])
    second.add(0, 5, [([66], [1], 0, 0), ([3], [4], 0, 0)])
    first.add(1, 0, [([4], [2], 0, 1), ([4], [4], 1, 1)])
    second.add(1, 5, [([5], [8], 1, 1), ([6], [4], 1, 1)])
    first.merge(second)
    first.write(tmp_path, 42)

    def rows(name):
        with (tmp_path / f"fig5{name}.csv").open() as stream:
            return list(csv.DictReader(stream))

    masses = {r["bin"]: r for r in rows("a")}
    assert masses["5-8"]["n"] == "0" and masses["5-8"]["semantic"] == ""
    assert masses["65+"]["semantic"] == "1.0" and masses["65+"]["lo"] == ""
    assert rows("a_documents")[1]["matched"] == "2"
    # Doc 0 matches one each of w=3,4 after merging layers. Doc 1 has equal weight.
    assert [float(masses["3-4"][k]) for k in ("semantic", "shuffled", "delta", "lo", "hi")] == [4, 5.5, 1.5, 1, 2]
    assert rows("b_documents")[1]["semantic"] == ""
    layer, single = rows("b")
    assert float(layer["semantic"]) == pytest.approx(0.375)
    assert float(layer["shuffled"]) == 1
    assert single["n"] == "1" and single["shuffled_hi"] == ""
