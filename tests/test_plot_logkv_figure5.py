import math

import pytest

from plot_logkv_figure5 import draw, run_label


def test_smoke_with_gaps(tmp_path):
    assert run_label(tmp_path) == "UNVERIFIED"
    run = tmp_path / "run.json"
    run.write_text('{"identity":true, "smoke":true}')
    assert run_label(tmp_path) == "IDENTITY CHECK"
    run.write_text('{"smoke":true}')
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    row = dict(semantic="0.12", shuffled="0.21", semantic_lo="", semantic_hi="", shuffled_lo="", shuffled_hi="")
    gap = dict(row, semantic="", shuffled="")
    fig = draw(
        [dict(gap, bin="2"), dict(row, bin="65+")],
        [dict(row, layer="0"), dict(gap, layer="17"), dict(row, layer="35")],
        run_label(tmp_path),
    )
    FigureCanvasAgg(fig).draw()
    assert fig.texts[0].get_text() == "SMOKE"
    left, right = fig.axes
    assert left.lines[0].get_ydata()[1] == 0.12
    assert list(right.lines[1].get_xdata()) == [0, 17, 35]
    first, missing, last = right.lines[1].get_ydata()
    assert first == last == 21
    assert math.isnan(missing)
