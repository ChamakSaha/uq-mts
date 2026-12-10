"""Shared figure style, so every figure in the repository looks the same.

Colours follow a colour-blind-checked categorical order (blue, orange, aqua, ...), a blue-grey-red
diverging map for correlations, and grey for chart chrome. Use `CAT[i]` for the i-th series and
never cycle beyond what a chart needs; charts with many variables use small multiples instead.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"                      # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SPLIT_SHADE = {"train": "#ffffff", "val": "#f1f1f1", "test": "#e2e2e2"}   # neutral, not series colours
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1757ac", "#84b9f3", "#efefef",
                                                                 "#f59a9b", "#b8262a"])


def use_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "legend.fontsize": 8, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 1.2, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, path):
    """Save as PNG (README / slides) and PDF (LaTeX report)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path.with_suffix(".png")


def caption(fig, text):
    """Small grey note under a figure (data facts, not decoration)."""
    fig.text(0.01, -0.02, text, fontsize=7.5, color=INK2, ha="left", va="top")
