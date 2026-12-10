"""Paper-style LaTeX tables (booktabs, captions, labels) for the report, built from the result CSVs.

Reads   results/experiments/{main,ablation,sensitivity,horizon}.csv, results/tables/nll_breakdown.csv,
        results/tables/correlation_check.csv, results/eda/overview.csv
Writes  results/tables/paper_tables.tex     \\input{} it in the report (needs \\usepackage{booktabs,multirow} and
                                            \\usepackage[table]{xcolor}; the rank colours are defined in the file)
        results/tables/paper_tables_preview.pdf   if pdflatex is installed (two-column page, ACM text width)

Formatting: mean with the standard deviation over seeds as a subscript. The best entries of every comparison
are marked: 1st = bold + dark shading, 2nd = underlined + medium shading, 3rd = italic + light shading
(PICP: closest to 95 %). The last-ranked entry is never marked, so with 3 candidates only 1st and 2nd are. Exchange values are tiny, so they get one more decimal.

Usage:  python scripts/make_paper_tables.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uqmts.config import EDA_DIR, EXP_DIR, TABLE_DIR        # noqa: E402

DS = ["ETTh2", "Exchange", "ILI"]
MAIN_MODELS = ["VAR", "DLinear", "GPVar", "UQ-MTS"]                        # main comparison
ABL_MODELS = ["UQ-MTS", "w/o Temporal Transformer", "w/o Variable Transformer"]  # ablation study
HORIZON_MODELS = ["VAR", "GPVar", "UQ-MTS"]                                 # forecast-horizon experiment
ABL_LABEL = {"UQ-MTS": "UQ-MTS (full)", "w/o Temporal Transformer": "w/o Temporal Transformer",
             "w/o Variable Transformer": "w/o Variable Transformer"}
METRICS = ["MAE", "CRPS", "PICP", "ES", "NLL"]
HEAD = {"MAE": "MAE$\\downarrow$", "CRPS": "CRPS$\\downarrow$", "PICP": "PICP$\\rightarrow$95",
        "ES": "ES$\\downarrow$", "NLL": "NLL$\\downarrow$", "RMSE": "RMSE$\\downarrow$"}


def decimals(ds, metric):
    if metric == "PICP":
        return 1
    if metric == "NLL":
        return 2
    return 4 if ds == "Exchange" else 3


def key(metric, v):
    return abs(v - 95) if metric == "PICP" else v


RANK_TEXT = {0: "\\textbf{{{}}}", 1: "\\underline{{{}}}", 2: "\\textit{{{}}}"}
RANK_COLOR = {0: "rankone", 1: "ranktwo", 2: "rankthree"}
RANK_NOTE = ("The best entries per comparison are marked: 1st \\textbf{bold}, 2nd \\underline{underlined}, "
             "3rd \\textit{italic}, with darker shading for better ranks (the last-ranked entry is never marked)")


def rank_of(value_key, candidates, model):
    """0, 1, 2 for the top three (smaller key is better), otherwise None.
    The last-ranked candidate is never marked (with 3 candidates only 1st and 2nd are marked)."""
    order = sorted(candidates, key=value_key)
    r = order.index(model)
    return r if r < min(3, len(order) - 1) else None


def mark(text, rank):
    if rank is None:
        return text
    return f"\\cellcolor{{{RANK_COLOR[rank]}}}" + RANK_TEXT[rank].format(text)


def cell(m, s, d, rank):
    """'0.153' with '±0.004' as subscript, styled by rank (0 = first, 1 = second, 2 = third)."""
    num = mark(f"{m:.{d}f}", rank)
    if pd.isna(s) or s == 0:
        return num
    sd = f"{s:.{d}f}".lstrip("0") if s < 1 else f"{s:.{d}f}"
    return f"{num}$_{{\\pm{sd}}}$"


def stats(df, models):
    g = df[df.model.isin(models)].groupby(["dataset", "model"])
    return g.mean(numeric_only=True), g.std(numeric_only=True)


def grouped_table(df, models, labels, caption, label, metrics, ours=None):
    """Full-width table: one block of rows per dataset (rows = models), one column per metric."""
    mean, std = stats(df, models)
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}",
         f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\begin{tabular}{ll" + "c" * len(metrics) + "}", "\\toprule",
         "Dataset & Model & " + " & ".join(HEAD[m] for m in metrics) + " \\\\", "\\midrule"]
    for ds in DS:
        rows = [m for m in models if (ds, m) in mean.index]
        for j, model in enumerate(rows):
            cells = []
            for metric in metrics:
                present = [m for m in rows if not pd.isna(mean.loc[(ds, m), metric])]
                if pd.isna(mean.loc[(ds, model), metric]):
                    cells.append("--")
                    continue
                r = rank_of(lambda m: key(metric, mean.loc[(ds, m), metric]), present, model)
                cells.append(cell(mean.loc[(ds, model), metric], std.loc[(ds, model), metric],
                                  decimals(ds, metric), r))
            name = labels.get(model, model)
            if model == ours:
                name = f"\\textbf{{{name}}}"
            first = f"\\multirow{{{len(rows)}}}{{*}}{{{ds}}}" if j == 0 else ""
            L.append(f"{first} & {name} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(L)


def dataset_table():
    ov = pd.read_csv(EDA_DIR / "overview.csv")
    split = {"ETTh2": "12/4/4 months", "Exchange": "70/10/20\\%", "ILI": "70/10/20\\%"}
    freq = {"ETTh2": "1 hour", "Exchange": "1 business day", "ILI": "1 week"}
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Dataset statistics. $M$: number of variables; $L$: lookback window.}",
         "\\label{tab:datasets}", "\\begin{tabular}{lrrlll}", "\\toprule",
         "Dataset & $M$ & Length & Frequency & Split (train/val/test) & $L$ \\\\", "\\midrule"]
    for _, r in ov.iterrows():
        L.append(f"{r.dataset} & {r.variables} & {r.timesteps:,} & {freq[r.dataset]} & {split[r.dataset]} & {r.lookback_L} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def sensitivity_table(main, sens):
    d = pd.concat([main[main.model == "UQ-MTS"], sens])
    mean = d.groupby(["dataset", "lookback"]).mean(numeric_only=True)
    cols = ["MAE", "CRPS", "ES", "PICP"]
    default = {"ETTh2": 96, "Exchange": 96, "ILI": 24}
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Sensitivity of UQ-MTS to the lookback $L$ (mean over 3 seeds; * = default, taken from prior "
         "work). " + RANK_NOTE + " (per dataset). Standard deviations are in the repository (results/RESULTS.md).}",
         "\\label{tab:sensitivity}", "\\begin{tabular}{llcccc}", "\\toprule",
         "Dataset & $L$ & " + " & ".join(HEAD[c] for c in cols) + " \\\\", "\\midrule"]
    for ds in DS:
        Ls = sorted(mean.loc[ds].index)
        for j, Lb in enumerate(Ls):
            cells = []
            for c in cols:
                r = rank_of(lambda x: key(c, mean.loc[(ds, x), c]), Ls, Lb)
                cells.append(mark(f"{mean.loc[(ds, Lb), c]:.{decimals(ds, c)}f}", r))
            first = f"\\multirow{{{len(Ls)}}}{{*}}{{{ds}}}" if j == 0 else ""
            L.append(f"{first} & {Lb}{'*' if Lb == default[ds] else ''} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def horizon_table(main, hor):
    models = HORIZON_MODELS
    d = pd.concat([main[main.model.isin(models)], hor[hor.model.isin(models)]])
    g = d.groupby(["dataset", "horizon", "model"])
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    metrics = ["ES", "MAE"]
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{Longer forecast horizons $H$ (steps ahead; ILI in weeks): Energy Score (joint uncertainty) and "
         "MAE (point accuracy), mean$_{\\pm\\text{std}}$ over 3 seeds. " + RANK_NOTE + ".}",
         "\\label{tab:horizon}", "\\begin{tabular}{ll|" + "c" * len(models) + "|" + "c" * len(models) + "}",
         "\\toprule",
         f" & & \\multicolumn{{{len(models)}}}{{c|}}{{Energy Score$\\downarrow$}} & "
         f"\\multicolumn{{{len(models)}}}{{c}}{{MAE$\\downarrow$}} \\\\",
         "Dataset & $H$ & " + " & ".join(models + models) + " \\\\", "\\midrule"]
    for ds in DS:
        Hs = sorted(mean.loc[ds].index.get_level_values(0).unique())
        for j, H in enumerate(Hs):
            cells = []
            for metric in metrics:
                cells += [cell(mean.loc[(ds, H, m), metric], std.loc[(ds, H, m), metric], decimals(ds, metric),
                               rank_of(lambda x: mean.loc[(ds, H, x), metric], models, m)) for m in models]
            first = f"\\multirow{{{len(Hs)}}}{{*}}{{{ds}}}" if j == 0 else ""
            L.append(f"{first} & {H} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(L)


def window_table():
    nb = pd.read_csv(TABLE_DIR / "nll_breakdown.csv")
    cc = pd.read_csv(TABLE_DIR / "correlation_check.csv")
    t = nb.merge(cc, on=["dataset", "model"])
    corr_col = "mean_|predicted - actual|"
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Window-level analysis of the test predictions (seed 0). Mean and median NLL over test windows; "
         "mean NLL after removing the worst 1\\% of windows; and the mean absolute difference between the predicted "
         "and the actual correlation of forecast errors (Corr.\\ err.). "
         + RANK_NOTE + " (per dataset).}",
         "\\label{tab:window}", "\\begin{tabular}{llcccc}", "\\toprule",
         "Dataset & Model & Mean NLL & Median NLL & w/o worst 1\\% & Corr.\\ err.$\\downarrow$ \\\\", "\\midrule"]
    cols = [("mean_NLL", 2), ("median_NLL", 2), ("mean_NLL_without_worst_1%", 2), (corr_col, 3)]
    for ds in DS:
        sub = t[t.dataset == ds].set_index("model").reindex(HORIZON_MODELS).dropna(how="all")
        for j, (m, r) in enumerate(sub.iterrows()):
            cells = []
            for c, dcm in cols:
                rk = rank_of(lambda x: sub.loc[x, c], list(sub.index), m)
                cells.append(mark(f"{r[c]:.{dcm}f}", rk))
            first = f"\\multirow{{{len(sub)}}}{{*}}{{{ds}}}" if j == 0 else ""
            L.append(f"{first} & {m} & " + " & ".join(cells) + " \\\\")
        L.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def efficiency_table(main):
    g = main.groupby(["dataset", "model"]).mean(numeric_only=True)
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\caption{Efficiency on ETTh2 (Tesla T4 GPU; mean over seeds): parameters, epochs until early stopping, "
         "training time per epoch (VAR: total fitting time) and inference time per window.}",
         "\\label{tab:efficiency}", "\\begin{tabular}{lrrrr}", "\\toprule",
         "Model & Params & Epochs & Train s/epoch & Infer.\\ ms/window \\\\", "\\midrule"]
    for m in MAIN_MODELS:
        r = g.loc[("ETTh2", m)]
        ep = "--" if m == "VAR" else f"{r.epochs:.1f}"
        L.append(f"{m} & {int(r.params):,} & {ep} & {r.train_s_per_epoch:.2f} & {r.infer_ms_per_window:.3f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L)


def main():
    main_df = pd.read_csv(EXP_DIR / "main.csv")
    main_df = main_df[main_df.horizon == 1]
    parts = ["% Paper-style tables generated by scripts/make_paper_tables.py - do not edit numbers by hand.",
             "% Requires \\usepackage{booktabs}, \\usepackage{multirow} and \\usepackage[table]{xcolor}.",
             "\\definecolor{rankone}{HTML}{A9CDF7}    % 1st: bold + dark shading",
             "\\definecolor{ranktwo}{HTML}{CFE3FB}    % 2nd: underline + medium shading",
             "\\definecolor{rankthree}{HTML}{EAF3FE}  % 3rd: italic + light shading", "",
             "% ---------------- Table: dataset statistics", dataset_table(),
             "% ---------------- Table: main comparison (Experiment 1)",
             grouped_table(main_df, MAIN_MODELS, {"UQ-MTS": "UQ-MTS (ours)"},
                           "One-step-ahead forecasting results (mean$_{\\pm\\text{std}}$ over 3 seeds, z-scored data). "
                           "MAE: point accuracy; CRPS, PICP (95\\% interval coverage): per-variable uncertainty; "
                           "ES (Energy Score), NLL: joint uncertainty. " + RANK_NOTE + "; "
                           "PICP is ranked by its distance to 95\\%. DLinear gives point forecasts only; VAR is "
                           "deterministic (no std).",
                           "tab:main", ["MAE", "RMSE", "CRPS", "PICP", "ES", "NLL"], ours="UQ-MTS")]
    if (EXP_DIR / "ablation.csv").exists():
        abl = pd.concat([main_df[main_df.model == "UQ-MTS"], pd.read_csv(EXP_DIR / "ablation.csv")])
        parts += ["% ---------------- Table: ablation study (Experiment 2)",
                  grouped_table(abl, ABL_MODELS, ABL_LABEL,
                                "Ablation study: full UQ-MTS vs. UQ-MTS with one Transformer branch removed (mean$_{\\pm\\text{std}}$ "
                                "over 3 seeds). " + RANK_NOTE + ".", "tab:ablation",
                                METRICS, ours="UQ-MTS")]
    if (EXP_DIR / "sensitivity.csv").exists():
        parts += ["% ---------------- Table: sensitivity to the lookback (Experiment 3)",
                  sensitivity_table(main_df, pd.read_csv(EXP_DIR / "sensitivity.csv"))]
    if (EXP_DIR / "horizon.csv").exists():
        hor = pd.read_csv(EXP_DIR / "horizon.csv")
        parts += ["% ---------------- Tables: forecast horizon (Experiment 4)",
                  horizon_table(main_df, hor)]
    if (TABLE_DIR / "nll_breakdown.csv").exists():
        parts += ["% ---------------- Table: window-level analysis", window_table()]
    parts += ["% ---------------- Table: efficiency", efficiency_table(main_df)]
    out = TABLE_DIR / "paper_tables.tex"
    out.write_text("\n".join(parts))
    print(f"wrote {out}")

    if shutil.which("pdflatex"):   # optional preview on a two-column page with the ACM text width
        tmp = TABLE_DIR / "_preview"
        tmp.mkdir(exist_ok=True)
        (tmp / "preview.tex").write_text(
            "\\documentclass[twocolumn,10pt]{article}\n"
            "\\usepackage[paperwidth=8.5in,paperheight=11in,textwidth=7in,textheight=9.25in,columnsep=0.33in]{geometry}\n"
            "\\usepackage{booktabs,multirow,amsmath}\n\\usepackage[table]{xcolor}\n\\begin{document}\n"
            f"\\input{{{out.resolve()}}}\n\\end{{document}}\n")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "preview.tex"], cwd=tmp, capture_output=True, text=True)
        if (tmp / "preview.pdf").exists():
            shutil.move(tmp / "preview.pdf", TABLE_DIR / "paper_tables_preview.pdf")
            print(f"wrote {TABLE_DIR / 'paper_tables_preview.pdf'}")
        else:
            print(r.stdout[-2000:])
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
