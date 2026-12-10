"""
Large, readable correlation heatmaps for the paper / slides.

Reads the correlation tables written by scripts/run_eda.py
    results/eda/<DATASET>_correlation_levels.csv
    results/eda/<DATASET>_correlation_changes.csv
and saves
    figures/eda/<DATASET>_correlation_large.png / .pdf

Usage (from the repository root, e.g. in Colab):
    python scripts/plot_correlation_large.py                     # all three datasets
    python scripts/plot_correlation_large.py --datasets ETTh2     # one dataset
    python scripts/plot_correlation_large.py --changes_only       # only the one-step-change panel
    python scripts/plot_correlation_large.py --full               # full matrix instead of lower triangle
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
EDA_DIR = ROOT / "results" / "eda"
FIG_DIR = ROOT / "figures" / "eda"

# Same diverging palette as the other EDA figures: blue = negative, grey = 0, red = positive
CMAP = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f59a9b", "#b8262a"])

# Readable variable names (the raw files use codes or column numbers)
NAMES = {
    "ETTh2": {"HUFL": "HUFL", "HULL": "HULL", "MUFL": "MUFL", "MULL": "MULL",
              "LUFL": "LUFL", "LULL": "LULL", "OT": "OT"},
    # Exchange columns follow the TSLib order: 0..6 and OT (= New Zealand)
    "Exchange": {"0": "AUD", "1": "GBP", "2": "CAD", "3": "CHF",
                 "4": "CNY", "5": "JPY", "6": "SGD", "OT": "NZD"},
    "ILI": {"% WEIGHTED ILI": "Weighted ILI", "%UNWEIGHTED ILI": "Unweighted ILI",
            "AGE 0-4": "Age 0-4", "AGE 5-24": "Age 5-24", "ILITOTAL": "ILI total",
            "NUM. OF PROVIDERS": "Providers", "OT": "Total patients"},
}
TITLES = {"levels": "Levels",
          "changes": "One-step changes"}


def load(name, kind):
    """Read one correlation matrix and give its rows/columns readable names."""
    df = pd.read_csv(EDA_DIR / f"{name}_correlation_{kind}.csv", index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    names = NAMES.get(name, {})
    return df.rename(index=names, columns=names)


def heatmap(ax, corr, title, lower=True, fontsize=16):
    """Draw one heatmap with large numbers; optionally only the lower triangle."""
    M = corr.shape[0]
    values = corr.to_numpy(float)
    shown = np.tril(np.ones((M, M), bool), k=-1) if lower else np.ones((M, M), bool)
    data = np.where(shown, values, np.nan)

    im = ax.imshow(data, cmap=CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(M))
    ax.set_yticks(range(M))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=fontsize - 2)
    ax.set_yticklabels(corr.index, fontsize=fontsize - 2)
    ax.set_title(title, fontsize=fontsize + 2, fontweight="bold", pad=12)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # white grid lines between the cells
    ax.set_xticks(np.arange(-0.5, M, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    # the numbers: two decimals, white on dark cells, black on light cells
    for i in range(M):
        for j in range(M):
            if not shown[i, j]:
                continue
            v = values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=fontsize, fontweight="bold",
                    color="white" if abs(v) > 0.55 else "#1f2937")

    if lower:  # the empty upper triangle needs no diagonal labels
        ax.set_xlim(-0.5, M - 1.5)
        ax.set_ylim(M - 0.5, 0.5)
        ax.set_xticks(range(M - 1))
        ax.set_xticklabels(corr.columns[:-1], rotation=40, ha="right", fontsize=fontsize - 2)
        ax.set_yticks(range(1, M))
        ax.set_yticklabels(corr.index[1:], fontsize=fontsize - 2)
    return im


def plot(name, changes_only=False, lower=True):
    kinds = ["changes"] if changes_only else ["levels", "changes"]
    M = load(name, kinds[0]).shape[0]
    cell = 1.05 if M <= 7 else 0.95                    # inches per cell
    width = cell * M * len(kinds) + 2.2
    fig, axes = plt.subplots(1, len(kinds), figsize=(width, cell * M + 1.6), squeeze=False)
    im = None
    for ax, kind in zip(axes[0], kinds):
        im = heatmap(ax, load(name, kind), TITLES[kind], lower=lower)
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.035, pad=0.03)
    cb.set_label("Pearson correlation (training split)", fontsize=15)
    cb.ax.tick_params(labelsize=13)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "changes_large" if changes_only else "correlation_large"
    out = FIG_DIR / f"{name}_{suffix}"
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", out.with_suffix(".png"), "and .pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ETTh2", "Exchange", "ILI"])
    ap.add_argument("--changes_only", action="store_true", help="only the one-step-change panel")
    ap.add_argument("--full", action="store_true", help="show the full matrix, not only the lower triangle")
    args = ap.parse_args()
    plt.rcParams["font.family"] = "DejaVu Sans"
    for ds in args.datasets:
        plot(ds, changes_only=args.changes_only, lower=not args.full)
