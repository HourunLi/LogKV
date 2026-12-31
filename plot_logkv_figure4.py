"""Plot the paired span quantiles and traffic means exported for Figure 4."""

import argparse
import csv
import math
from pathlib import Path

BINS = ("2", "3-4", "5-8", "9-16", "17-32", "33-64")
GREEN, BLUE, ORANGE = "#317952", "#2E6DA8", "#C56820"
INK, AXIS = "#1E3043", "#3D5570"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def span_boxes(rows):
    by_key = {(row["bin"], row["series"]): row for row in rows}
    for i, bucket in enumerate(BINS):
        pair = [by_key.get((bucket, series)) for series in ("LogKV", "Single")]
        if not all(row and int(row["matched"]) for row in pair):
            continue
        if pair[0]["matched"] != pair[1]["matched"]:
            raise ValueError(f"Unequal matched counts in bin {bucket}")
        for side, row in enumerate(pair):
            values = [float(row[key]) for key in ("p10", "p25", "p50", "p75", "p90")]
            if not all(math.isfinite(x) and x > 0 for x in values) or values != sorted(values):
                raise ValueError(f"Invalid span quantiles in bin {bucket}")
            yield i, side, dict(zip(("whislo", "q1", "med", "q3", "whishi"), values))


def token_label(value, pos=None):
    return f"{value / 1024:g}K" if value % 1024 == 0 else f"{value:g}"


def draw(spans, traffic, simulated):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import LogLocator

    fig = Figure(figsize=(77 / 25.4, 30 / 25.4))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.105, right=0.98, top=0.76, bottom=0.23, wspace=0.32)
    for ax, title in ((left, "(a) Positional span"), (right, "(b) Granularity by traffic")):
        ax.set_title(title, size=6, weight="bold", pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D4E0EA", linestyle="--", linewidth=0.35)
        ax.tick_params(length=1.4, width=0.45, pad=1.5, labelsize=4.3, colors=AXIS)

    styles = [dict(edgecolor=GREEN, facecolor="#91C6AA"), dict(edgecolor=BLUE, facecolor="#E6F1FC")]
    for i in range(0, len(BINS), 2):
        left.axvspan(i - 0.5, i + 0.5, color="#EFF4F8", linewidth=0, zorder=0)
    boxes = list(span_boxes(spans))
    for i, side, stats in boxes:
        line = dict(color=styles[side]["edgecolor"], linewidth=0.55)
        left.bxp(
            [stats],
            positions=[i + (-0.19, 0.19)[side]],
            widths=0.29,
            manage_ticks=False,
            patch_artist=True,
            showfliers=False,
            boxprops=dict(**styles[side], linewidth=0.55),
            medianprops=dict(color=INK, linewidth=0.7),
            whiskerprops=line,
            capprops=line,
        )
    left.set_yscale("log")
    upper = max((stats["whishi"] for _, _, stats in boxes), default=10)
    left.set_ylim(0.65, max(1.5, upper * 1.5))
    left.yaxis.set_major_locator(LogLocator(numticks=6))
    left.minorticks_off()
    left.set_xlim(-0.5, len(BINS) - 0.5)
    left.set_xticks(range(len(BINS)), [b.replace("-", "–") for b in BINS], fontsize=3.9)
    left.set(xlabel=r"Summary mass $w$", ylabel="Span (tokens)")
    legend = dict(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.25),
        frameon=False,
        fontsize=4.8,
        handlelength=1.5,
        handletextpad=0.45,
        columnspacing=1.2,
        borderaxespad=0,
    )
    left.legend([Patch(**s) for s in styles], ["LogKV", "Single cluster"], ncol=2, **legend)

    traffic = sorted(traffic, key=lambda row: int(row["distance"]))
    distances = [int(row["distance"]) for row in traffic]
    if not distances or distances[0] <= 0:
        raise ValueError("fig4b.csv requires positive distance endpoints")
    right.set_xscale("log", base=2)
    for key, marker, color in (("low", "o", GREEN), ("medium", "D", BLUE), ("high", "^", ORANGE)):
        means = [float(row[key]) if int(row["groups"]) else math.nan for row in traffic]
        right.plot(
            distances,
            means,
            color=color,
            label=key.capitalize(),
            linewidth=0.8,
            marker=marker,
            markersize=3,
            markerfacecolor=color if key == "low" else "white",
            markeredgecolor="white" if key == "low" else color,
            markeredgewidth=0.5,
        )
    ticks = [distances[round(i * (len(distances) - 1) / 3)] for i in range(4)]
    margin = max(2, distances[-1] / distances[0]) ** 0.05
    right.set_xlim(distances[0] / margin, distances[-1] * margin)
    right.set_xticks(sorted(set(ticks)))
    right.xaxis.set_major_formatter(token_label)
    right.minorticks_off()
    # Leave room for complete markers at zero and at the largest mean.
    right.update_datalim([(distances[0], 0)])
    right.margins(y=0.06)
    if right.dataLim.ymax == 0:
        right.set_ylim(-0.06, 1.06)
    right.set(xlabel="Distance to end (tokens)", ylabel=r"Mean $\log_2 w$")
    right.legend(ncol=3, **legend)
    if simulated:
        fig.text(0.51, 0.015, "SIMULATED", ha="center", size=4, color="#A75016", weight="bold")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="DIR")
    parser.add_argument("--simulated", action="store_true", help="Mark all outputs as simulated data")
    args = parser.parse_args()
    try:
        import matplotlib as mpl
    except ImportError:
        parser.error("Plotting Figure 4 requires matplotlib. Install it with python -m pip install matplotlib")
    spans = read_rows(args.directory / "fig4a.csv")
    traffic = read_rows(args.directory / "fig4b.csv")
    with mpl.rc_context(
        {
            "font.size": 5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.45,
            "axes.labelpad": 2,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig = draw(spans, traffic, args.simulated)
        for extension in ("pdf", "svg", "png"):
            fig.savefig(args.directory / f"figure4.{extension}", dpi=508)


if __name__ == "__main__":
    main()
