"""Turn the raw experiment CSVs into report-ready tables and figures.

Reads   results/experiments/{main,ablation,sensitivity,horizon}.csv
Writes  results/tables/*.md and *.tex, results/RESULTS.md (all tables), figures/results/*.png|pdf

Runs that are identical across experiments are computed once and reused (same code, data and seed
give the same numbers): the full UQ-MTS model in the ablation table, the default lookback in the
sensitivity analysis and the H = 1 column of the horizon table all come from main.csv.

Conventions: mean ± std over seeds 0, 1, 2; best in bold, second best underlined; PICP is ranked by
its distance to the 95 % target; MPIW (interval width) is shown but not ranked, because a narrow interval is
only good at the right coverage. All metrics are computed on z-scored data.

Usage:  python scripts/summarize_results.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uqmts import plotting as P                          # noqa: E402
from uqmts.config import DATASETS, EXP_DIR, FIG_DIR, RESULTS_DIR, TABLE_DIR   # noqa: E402

MAIN_MODELS = ["VAR", "DLinear", "GPVar", "UQ-MTS"]                       # main comparison
ABL_MODELS = ["UQ-MTS", "w/o Temporal Transformer", "w/o Variable Transformer"]  # ablation study
HORIZON_MODELS = ["VAR", "GPVar", "UQ-MTS"]                                # forecast-horizon experiment
METRICS = ["MAE", "RMSE", "CRPS", "PICP", "MPIW", "ES", "NLL"]
ARROW = {"MAE": "↓", "RMSE": "↓", "CRPS": "↓", "ES": "↓", "NLL": "↓", "PICP": "→95", "MPIW": "(width)"}
ORDER = list(DATASETS)
OUT = []                                                  # Markdown sections collected for RESULTS.md


def read(name):
    p = EXP_DIR / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def score(metric, v):
    """Smaller is better for every metric once PICP is turned into |PICP - 95|."""
    return abs(v - 95) if metric == "PICP" else v


def fmt(m, s, metric):
    d = 1 if metric == "PICP" else 3 if metric not in ("NLL",) else 2
    return f"{m:.{d}f}" if pd.isna(s) or s == 0 else f"{m:.{d}f} ± {s:.{d}f}"


def emit(title, md_lines, tex_lines, stem, note=None):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join(md_lines)
    (TABLE_DIR / f"{stem}.md").write_text(text + "\n")
    (TABLE_DIR / f"{stem}.tex").write_text("\n".join(tex_lines) + "\n")
    OUT.extend([f"## {title}\n", *( [note, ""] if note else []), text, ""])
    print(f"\n## {title}\n{text}")


def comparison_table(df, models, metrics, title, stem, gain=True, note=None):
    g = df[df.model.isin(models)].groupby(["dataset", "model"])
    mean, std = g[metrics].mean(), g[metrics].std()
    head = ["Dataset", "Metric", *models] + (["UQ-MTS vs best baseline"] if gain else [])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = ["\\begin{tabular}{ll" + "c" * len(models) + "}", "\\toprule",
           "Dataset & Metric & " + " & ".join(models) + " \\\\", "\\midrule"]
    for ds in [d for d in ORDER if d in df.dataset.unique()]:
        for metric in metrics:
            vals = {m: (mean.loc[(ds, m), metric], std.loc[(ds, m), metric]) if (ds, m) in mean.index
                    else (np.nan, np.nan) for m in models}
            # MPIW (interval width) is not ranked: narrow intervals are only good at the right coverage
            ranked = [] if metric == "MPIW" else sorted([m for m in models if not pd.isna(vals[m][0])],
                                                        key=lambda m: score(metric, vals[m][0]))
            md_cells, tex_cells = [], []
            for m in models:
                v, s = vals[m]
                if pd.isna(v):
                    md_cells.append("–")
                    tex_cells.append("--")
                    continue
                t = fmt(v, s, metric)
                if ranked and m == ranked[0]:
                    md_cells.append(f"**{t}**")
                    tex_cells.append(f"\\textbf{{{t}}}")
                elif len(ranked) > 1 and m == ranked[1]:
                    md_cells.append(f"<u>{t}</u>")
                    tex_cells.append(f"\\underline{{{t}}}")
                else:
                    md_cells.append(t)
                    tex_cells.append(t)
            row = f"| {ds} | {metric} {ARROW[metric]} | " + " | ".join(md_cells) + " |"
            if gain:
                base = [m for m in ranked if m != "UQ-MTS"]
                cell = "–"
                if base and not pd.isna(vals["UQ-MTS"][0]):
                    b, u = vals[base[0]][0], vals["UQ-MTS"][0]
                    if metric == "PICP":
                        cell = f"{abs(u - 95):.1f} vs {abs(b - 95):.1f} pts from 95 ({base[0]})"
                    elif metric == "NLL":
                        cell = f"{u - b:+.2f} nats ({base[0]})"
                    else:
                        cell = f"{100 * (b - u) / abs(b):+.1f}% ({base[0]})"
                row += f" {cell} |"
            md.append(row)
            arrow = ARROW[metric].replace("↓", "$\\downarrow$").replace("→", "$\\to$")
            tex.append(f"{ds} & {metric} {arrow} & " + " & ".join(tex_cells).replace("±", "$\\pm$") + " \\\\")
        tex.append("\\midrule")
    tex[-1] = "\\bottomrule"
    tex.append("\\end{tabular}")
    emit(title, md, tex, stem, note)


def win_counts(df, models, metrics):
    """How often each model is best, per metric, across datasets (mean over seeds)."""
    mean = df[df.model.isin(models)].groupby(["dataset", "model"])[metrics].mean()
    rows = []
    for metric in metrics:
        best = mean[metric].groupby(level=0).apply(lambda s: s.map(lambda v: score(metric, v)).idxmin()[1])
        rows.append({"metric": metric, **{m: int((best == m).sum()) for m in models}})
    t = pd.DataFrame(rows)
    emit("Number of datasets on which each model is best", [t.to_markdown(index=False)],
         [t.to_latex(index=False)], "win_counts")


def efficiency(df):
    t = (df[df.model.isin(MAIN_MODELS)].groupby(["dataset", "model"])
         [["params", "epochs", "train_s_per_epoch", "infer_ms_per_window"]].mean().round(3))
    t = t.reindex([(d, m) for d in ORDER for m in MAIN_MODELS if (d, m) in t.index])
    emit("Efficiency (mean over seeds)", [t.to_markdown()], [t.to_latex()], "efficiency",
         "Training time and inference time depend on hardware; see results/experiments/*_config.json.")


def sensitivity(main, sens):
    d = pd.concat([main[main.model == "UQ-MTS"], sens[sens.model == "UQ-MTS"]])
    t = d.groupby(["dataset", "lookback"])[["MAE", "CRPS", "ES", "PICP"]].agg(["mean", "std"])
    flat = t.copy()
    flat.columns = [f"{a} {b}" for a, b in flat.columns]
    emit("Sensitivity of UQ-MTS to the lookback L", [flat.round(3).to_markdown()], [flat.round(3).to_latex()],
         "sensitivity", "Default lookback: 96 (ETTh2, Exchange), 24 (ILI).")
    present = [d for d in ORDER if d in t.index.get_level_values(0)]
    fig, axes = P.plt.subplots(1, len(present), figsize=(3.2 * len(present), 2.8), squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, present):
        s = t.loc[ds]
        ax.errorbar(s.index, s[("ES", "mean")], yerr=s[("ES", "std")], marker="o", ms=5, capsize=0,
                    color=P.CAT[0], elinewidth=1.4)
        dflt = DATASETS[ds]["lookback"]
        ax.axvline(dflt, color=P.INK2, ls=":", lw=0.8)
        ax.text(dflt, 1.01, "default", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=P.INK2)
        ax.set_title(ds, loc="left")
        ax.set_xlabel("Lookback L")
        ax.set_xticks(list(s.index))
    axes[0].set_ylabel("Energy Score (lower is better)")
    fig.suptitle("UQ-MTS: Energy Score vs. lookback (mean ± std over 3 seeds)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    P.save(fig, FIG_DIR / "results" / "sensitivity")


def horizon(main, hor):
    d = pd.concat([main[main.model.isin(HORIZON_MODELS)], hor[hor.model.isin(HORIZON_MODELS)]])
    for metric in ["ES", "CRPS", "MAE"]:
        t = d.groupby(["dataset", "horizon", "model"])[metric].agg(["mean", "std"])
        cell = (t["mean"].map("{:.3f}".format) + " ± " + t["std"].fillna(0).map("{:.3f}".format)).unstack("model")
        cell = cell[[m for m in HORIZON_MODELS if m in cell.columns]]
        cell = cell.reindex([i for d_ in ORDER for i in cell.index if i[0] == d_])
        emit(f"{metric} by forecast horizon H", [cell.to_markdown()], [cell.to_latex()], f"horizon_{metric}")
    t = d.groupby(["dataset", "horizon", "model"])["ES"].agg(["mean", "std"])
    present = [x for x in ORDER if x in t.index.get_level_values(0)]
    fig, axes = P.plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.0), squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, present):
        for k, m in enumerate(HORIZON_MODELS):
            s = t.loc[(ds, slice(None), m)] if (ds, 1, m) in t.index else None
            if s is None:
                continue
            hs = s.index.get_level_values("horizon")
            ax.errorbar(hs, s["mean"], yerr=s["std"], marker="o", ms=5, capsize=0, color=P.CAT[k], label=m,
                        elinewidth=1.2, lw=1.6)
        ax.set_title(ds, loc="left")
        ax.set_xlabel("Forecast horizon H (steps)")
        ax.set_xticks(sorted(set(hs)))
    axes[0].set_ylabel("Energy Score (lower is better)")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("Joint forecast quality as the horizon grows", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    P.save(fig, FIG_DIR / "results" / "horizon")


def main():
    P.use_style()
    main_df, abl, sens, hor = read("main"), read("ablation"), read("sensitivity"), read("horizon")
    if main_df is None:
        sys.exit("results/experiments/main.csv not found - run the experiments first (see reproduce.sh)")
    main_df = main_df[main_df.horizon == 1]
    # TABLE 1 - MAIN COMPARISON: UQ-MTS vs. VAR, DLinear, GPVar (+ gain over the best baseline)
    comparison_table(main_df, MAIN_MODELS, METRICS, "Main results (one-step forecasts)", "main")
    # TABLE 2 - WIN COUNTS: on how many datasets each model is best, per metric
    win_counts(main_df, MAIN_MODELS, ["MAE", "CRPS", "PICP", "ES", "NLL"])
    # TABLE 3 - EFFICIENCY: parameters, epochs, training time per epoch, inference time per window
    efficiency(main_df)
    # TABLE 4 - ABLATION STUDY: full UQ-MTS (from main.csv) vs. w/o Temporal and w/o Variable Transformer
    if abl is not None:
        both = pd.concat([main_df[main_df.model == "UQ-MTS"], abl])
        comparison_table(both, ABL_MODELS, ["MAE", "RMSE", "CRPS", "PICP", "MPIW", "ES", "NLL"], "Ablation study",
                         "ablation", gain=False)
    # TABLE 5 + FIGURE - SENSITIVITY ANALYSIS: UQ-MTS with different lookbacks L
    if sens is not None:
        sensitivity(main_df, sens)
    # TABLES 6-8 + FIGURE - FORECAST HORIZON: ES / CRPS / MAE for H = 1 (from main.csv) and longer horizons
    if hor is not None:
        horizon(main_df, hor)
    (RESULTS_DIR / "RESULTS.md").write_text(
        "# Results\n\n_Generated by `python scripts/summarize_results.py` from `results/experiments/*.csv`. "
        "Do not edit by hand._\n\nMean ± std over seeds 0, 1, 2. Best in **bold**, second best <u>underlined</u>. "
        "PICP is ranked by distance to the 95 % target. All metrics on z-scored data.\n\n" + "\n".join(OUT))
    print(f"\nwrote {RESULTS_DIR / 'RESULTS.md'} and tables in {TABLE_DIR}")


if __name__ == "__main__":
    main()
