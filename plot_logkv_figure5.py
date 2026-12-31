"""Plot the paired attention errors exported for Figure 5."""

import argparse
import json
import math
from pathlib import Path

from plot_logkv_figure4 import AXIS, BLUE, GREEN, INK, read_rows


def run_label(directory):
    path = directory / "run.json"
    if not path.exists():
        return "UNVERIFIED"
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("simulated"):
        return "SIMULATED"
    if run.get("identity"):
        return "IDENTITY CHECK"
    smoke = run.get("smoke")
    if smoke is None:
        smoke = run["length"] < 524288 or len(run["layers"]) < 36 or run["documents"] < 2
    return "SMOKE" if smoke else ""


def draw(logits, outputs, label):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(77 / 25.4, 30 / 25.4))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.112, right=0.975, top=0.745, bottom=0.245, wspace=0.43)
    outputs = sorted(outputs, key=lambda row: int(row["layer"]))
    layers = [int(row["layer"]) for row in outputs]
    bins = [row["bin"].replace("-", "–") for row in logits]
    left.set_xticks(range(len(bins)), bins)
    left.set(xlabel=r"Summary mass $w$", ylabel="Absolute error")
    right.set_xticks(sorted({layers[round(i * (len(layers) - 1) / 5)] for i in range(6)}))
    right.set(xlabel="Model layer", ylabel="Relative error (%)")

    for ax, title, rows, x, scale in (
        (left, "(a) Logit error", logits, range(len(bins)), 1),
        (right, "(b) Output error", outputs, layers, 100),
    ):
        ax.set_title(title, size=6, weight="bold", pad=4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D4E0EA", linestyle="--", linewidth=0.35)
        ax.tick_params(length=1.4, width=0.45, pad=1.5, labelsize=4, colors=AXIS)
        if ax is left:
            ax.tick_params(axis="x", labelsize=3.55)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis="y", scilimits=(-2, 3))
        ax.yaxis.get_offset_text().set(x=-0.1, fontsize=4)
        for name, color, marker, style in (("semantic", GREEN, "o", "-"), ("shuffled", BLUE, "D", "--")):
            mid, low, high = [
                [scale * float(row[name + suffix] or math.nan) for row in rows]
                for suffix in ("", "_lo", "_hi")
            ]
            # Bands show marginal intervals. Paired difference intervals stay in the CSV.
            ax.fill_between(x, low, high, color=color, alpha=0.2, lw=0)
            ax.plot(
                x,
                mid,
                color=color,
                label=f"{name.capitalize()} routing",
                linewidth=0.8,
                linestyle=style,
                marker=marker,
                markersize=3 if marker == "o" else 2.4,
                markeredgewidth=0.45,
                markerfacecolor=color if marker == "o" else "white",
                markeredgecolor="white" if marker == "o" else color,
                markevery=1 if any(map(math.isnan, mid)) else max(1, len(x) // 5),
            )
        ax.update_datalim([(x[0], 0), (x[-1], 0)])
        ax.margins(x=0.06, y=0.08)
        if ax.dataLim.ymax == 0:
            ax.set_ylim(-0.08, 1.08)
    fig.legend(handles=left.lines, ncol=2, frameon=False, loc="upper center", fontsize=5, borderaxespad=0)
    if label:
        fig.text(0.5, 0.012, label, ha="center", size=4, color="#A75016", weight="bold")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="DIR")
    directory = parser.parse_args().directory
    try:
        import matplotlib as mpl
    except ImportError:
        parser.error("Plotting Figure 5 requires matplotlib. Install it with python -m pip install matplotlib")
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
        fig = draw(read_rows(directory / "fig5a.csv"), read_rows(directory / "fig5b.csv"), run_label(directory))
        for extension in ("pdf", "svg", "png"):
            fig.savefig(directory / f"figure5.{extension}", dpi=508)


if __name__ == "__main__":
    main()
