import math

import pytest

from plot_logkv_figure4 import draw, read_rows, span_boxes


def test_paired_quantiles_and_traffic_gap(tmp_path):
    (tmp_path / "fig4a.csv").write_text(
        "bin,series,p10,p25,p50,p75,p90,n,matched\n"
        "2,LogKV,2,4,7,9,50,10,8\n"
        "2,Single,1,1,1,1,2,8,8\n"
        "3-4,LogKV,,,,,,8,0\n"
        "3-4,Single,,,,,,7,0\n"
        "65+,LogKV,,,,,,10,0\n"
        "65+,Single,,,,,,1,0\n"
    )
    spans = read_rows(tmp_path / "fig4a.csv")
    assert list(span_boxes(spans)) == [
        (0, 0, dict(whislo=2, q1=4, med=7, q3=9, whishi=50)),
        (0, 1, dict(whislo=1, q1=1, med=1, q3=1, whishi=2)),
    ]
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    (tmp_path / "fig4b.csv").write_text(
        "distance,low,medium,high,groups,n_low,n_medium,n_high,documents\n"
        "4096,1,2,3,1,4,5,6,1\n"
        "8192,,,,0,0,0,0,0\n"
        "16384,2,3,4,1,1,2,3,1\n"
    )
    fig = draw(spans, read_rows(tmp_path / "fig4b.csv"), simulated=True)
    FigureCanvasAgg(fig).draw()
    assert fig.texts[0].get_text() == "SIMULATED"
    left, right = fig.axes
    assert left.get_yscale() == right.get_xscale() == "log"
    assert "K" not in left.yaxis.get_major_formatter()(1000)
    assert [label.get_text() for label in right.get_xticklabels()] == ["4K", "8K", "16K"]
    assert len(right.lines) == 3
    for i, line in enumerate(right.lines, 1):
        assert list(line.get_xdata()) == [4096, 8192, 16384]
        first, gap, last = line.get_ydata()
        assert (first, last) == (i, i + 1)
        assert math.isnan(gap)
