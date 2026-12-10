"""Exploratory data analysis (EDA): tables and figures for each dataset.

All functions are pure (data in, DataFrame/figure out) so they can be reused from the command line
(`scripts/run_eda.py`) and from the notebook (`notebooks/01_eda.ipynb`).

Conventions
-----------
* "Splits" are the chronological train / validation / test rows used by the experiments
  (`uqmts.data.split_borders`), without the L-step overlap the sliding windows add.
* z-scores always use the *training* mean and standard deviation, exactly as in the models,
  so a value of +2 in the test period means "2 training standard deviations above the training mean".
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller

from .config import DATASETS
from .data import load_frame, sha256, split_borders, DATA_DIR
from . import plotting as P

# Human-readable variable names.
VARIABLE_LABELS = {
    "ETTh2": {"HUFL": "High useful load", "HULL": "High useless load", "MUFL": "Middle useful load",
              "MULL": "Middle useless load", "LUFL": "Low useful load", "LULL": "Low useless load",
              "OT": "Oil temperature"},
    # Currency of each column, inferred from the 1990 levels (USD per unit of foreign currency, e.g.
    # 0.79 AUD, 1.61 GBP, 0.0068 JPY). In the TSLib file the last two LSTNet columns are swapped,
    # so '6' is the Singapore dollar and 'OT' the New Zealand dollar.
    "Exchange": {"0": "AUD", "1": "GBP", "2": "CAD", "3": "CHF", "4": "CNY", "5": "JPY", "6": "SGD",
                 "OT": "NZD"},
    "ILI": {"% WEIGHTED ILI": "% weighted ILI", "%UNWEIGHTED ILI": "% unweighted ILI",
            "AGE 0-4": "ILI patients aged 0-4", "AGE 5-24": "ILI patients aged 5-24",
            "ILITOTAL": "ILI patients (total)", "NUM. OF PROVIDERS": "Reporting providers",
            "OT": "Patients seen (total)"},
}

ILI_FIRST_WEEK = "2002-09-29"   # Sunday starting CDC week 2002-W40 = first row of the TSLib ILI file


# --------------------------------------------------------------------------- loading helpers ---------

def load(name, data_dir=DATA_DIR):
    """Return (frame of numeric variables, time index, split row ranges)."""
    raw = load_frame(name, data_dir)
    values = raw.drop(columns=[c for c in raw.columns if c.lower() == "date"])
    n = len(values)
    if name == "ETTh2":
        time = pd.to_datetime(raw["date"])
    elif name == "ILI":
        # The file's dates are placeholders (2002-01-01 + 7 days per row). The rows are the CDC weeks
        # 2002-W40 ... 2021-W13 (verified against a CDC ILINet download), so we rebuild that calendar.
        time = pd.Series(pd.date_range(ILI_FIRST_WEEK, periods=n, freq="7D"))
    else:
        # Exchange: no reliable calendar (placeholder dates); use the observation index.
        time = pd.Series(np.arange(n))
    b = split_borders(name, n, 0)
    splits = {"train": (0, b["train"][1]), "val": (b["train"][1], b["val"][1]), "test": (b["val"][1], b["test"][1])}
    return values, time, splits


def zscore(values, splits):
    tr = values.iloc[slice(*splits["train"])]
    return (values - tr.mean()) / tr.std(ddof=0)


def label(name, col):
    return VARIABLE_LABELS.get(name, {}).get(col, col)


# --------------------------------------------------------------------------- tables ------------------

def overview(names=tuple(DATASETS), data_dir=DATA_DIR):
    """One row per dataset: size, frequency, coverage, split sizes, file checksum status."""
    rows = []
    for name in names:
        values, time, splits = load(name, data_dir)
        cfg = DATASETS[name]
        path = f"{data_dir}/{cfg['file']}"
        used = splits["test"][1]
        rows.append({
            "dataset": name, "domain": cfg["domain"], "variables": values.shape[1],
            "timesteps": len(values), "timesteps_used": used, "frequency": cfg["frequency"],
            "coverage": cfg["coverage"], "train_rows": splits["train"][1] - splits["train"][0],
            "val_rows": splits["val"][1] - splits["val"][0], "test_rows": splits["test"][1] - splits["test"][0],
            "lookback_L": cfg["lookback"], "checksum_ok": sha256(path) == cfg["sha256"], "source": cfg["source"],
        })
    return pd.DataFrame(rows)


def quality(name, data_dir=DATA_DIR):
    """Data-quality checks. Nothing is silently fixed: the checks document what the data contain."""
    raw = load_frame(name, data_dir)
    values, time, _ = load(name, data_dir)
    num = values.apply(pd.to_numeric, errors="coerce")
    dates = pd.to_datetime(raw["date"], format="mixed")
    steps = dates.diff().dropna().value_counts()
    unchanged = (num.diff().iloc[1:] == 0).all(axis=1)
    tr = num.iloc[: split_borders(name, len(num), 0)["train"][1]]
    z = (num - tr.mean()) / tr.std(ddof=0)
    return {
        "dataset": name,
        "missing_values": int(num.isna().sum().sum()),
        "non_numeric_cells": int(num.isna().sum().sum() - values.isna().sum().sum()),
        "duplicate_timestamps": int(dates.duplicated().sum()),
        "regular_time_step": bool(len(steps) == 1),
        "time_step": str(steps.index[0]) if len(steps) else "n/a",
        "duplicate_rows": int(num.duplicated().sum()),
        "all_zero_rows": int((num == 0).all(axis=1).sum()),
        "unchanged_consecutive_rows": int(unchanged.sum()),
        "constant_columns": int((num.std() == 0).sum()),
        "negative_values": int((num < 0).sum().sum()),
        "extreme_values_|z|>5": int((z.abs() > 5).sum().sum()),
    }


def descriptive(name, data_dir=DATA_DIR):
    values, _, _ = load(name, data_dir)
    d = values.describe().T
    d["skewness"] = values.apply(lambda s: stats.skew(s))
    d["excess_kurtosis"] = values.apply(lambda s: stats.kurtosis(s))
    d["coef_variation"] = d["std"] / d["mean"].abs()
    # share of the single most frequent value: large shares reveal stuck sensors, pegs or fill values
    d["most_common_value"] = values.apply(lambda s: s.value_counts().index[0])
    d["most_common_share_%"] = values.apply(lambda s: 100 * s.value_counts(normalize=True).iloc[0])
    d.insert(0, "description", [label(name, c) for c in d.index])
    return d.drop(columns="count")


def stationarity(name, data_dir=DATA_DIR):
    """Augmented Dickey-Fuller test on levels and on first differences (H0: unit root)."""
    values, _, _ = load(name, data_dir)
    rows = []
    for c in values.columns:
        x = values[c].to_numpy(float)
        p_lvl = adfuller(x, autolag="AIC")[1]
        p_dif = adfuller(np.diff(x), autolag="AIC")[1]
        rows.append({"variable": c, "description": label(name, c), "ADF_p_level": p_lvl,
                     "ADF_p_diff": p_dif, "level_stationary_5%": p_lvl < 0.05})
    return pd.DataFrame(rows)


def split_shift(name, data_dir=DATA_DIR):
    """Mean and std of each split in training z-units: how far validation/test drift from training."""
    values, _, splits = load(name, data_dir)
    z = zscore(values, splits)
    rows = []
    for c in values.columns:
        r = {"variable": c, "description": label(name, c)}
        for s, (a, b) in splits.items():
            r[f"{s}_mean"] = z[c].iloc[a:b].mean()
            r[f"{s}_std"] = z[c].iloc[a:b].std(ddof=0)
        rows.append(r)
    return pd.DataFrame(rows)


def correlations(name, data_dir=DATA_DIR, on="train"):
    """Pearson correlation of levels and of one-step changes (first differences), on the training split.
    One-step changes are what a one-step forecaster gets wrong, so their correlation is a proxy for how
    correlated forecast errors will be - the quantity a full covariance matrix is meant to capture."""
    values, _, splits = load(name, data_dir)
    part = values.iloc[slice(*splits[on])]
    return part.corr(), part.diff().dropna().corr()


def correlation_summary(name, data_dir=DATA_DIR):
    lvl, dif = correlations(name, data_dir)
    off = ~np.eye(len(lvl), dtype=bool)
    def top(c, k=3):
        s = c.where(np.triu(off)).stack().sort_values(key=np.abs, ascending=False)
        return "; ".join(f"{label(name, a)} - {label(name, b)}: {v:+.2f}" for (a, b), v in s.head(k).items())
    return {"dataset": name, "mean_|r|_levels": float(np.abs(lvl.values[off]).mean()),
            "mean_|r|_changes": float(np.abs(dif.values[off]).mean()),
            "strongest_levels": top(lvl), "strongest_changes": top(dif)}


def seasonality(name, data_dir=DATA_DIR):
    """Autocorrelation at lag 1 and at the dominant seasonal period (if any), per variable."""
    values, _, splits = load(name, data_dir)
    per = DATASETS[name]["period"]
    rows = []
    for c in values.columns:
        x = values[c].iloc[slice(*splits["train"])].to_numpy(float)
        a = acf(x, nlags=per or 1, fft=True)
        rows.append({"variable": c, "description": label(name, c), "acf_lag1": a[1],
                     f"acf_lag{per}" if per else "acf_seasonal": (a[per] if per else np.nan)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures -----------------

def _shade_splits(ax, time, splits, labels=False):
    for s, (a, b) in splits.items():
        ax.axvspan(time.iloc[a], time.iloc[min(b, len(time) - 1)], color=P.SPLIT_SHADE[s], zorder=0, lw=0)
        if labels:
            ax.text(time.iloc[(a + b) // 2], 1.02, s, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=7.5, color=P.INK2)


def fig_series(name, data_dir=DATA_DIR):
    """Small multiples: every variable over time (training z-scores), with the splits shaded."""
    values, time, splits = load(name, data_dir)
    z = zscore(values, splits)
    M = values.shape[1]
    fig, axes = P.plt.subplots(M, 1, figsize=(9, 1.05 * M + 0.6), sharex=True)
    for i, (ax, c) in enumerate(zip(axes, values.columns)):
        _shade_splits(ax, time, splits, labels=(i == 0))
        ax.plot(time, z[c], color=P.CAT[0], lw=0.7)
        ax.set_ylabel(label(name, c), rotation=0, ha="right", va="center", fontsize=7.5)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel({"ETTh2": "Time", "ILI": "CDC week (reconstructed calendar)",
                         "Exchange": "Observation index (business days)"}[name])
    fig.suptitle(f"{name}: all variables over time (z-score, training statistics)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=P.INK)
    fig.tight_layout(h_pad=0.2)
    return fig


def fig_distributions(name, data_dir=DATA_DIR):
    """Histogram of every variable in its original units, with skewness."""
    values, _, _ = load(name, data_dir)
    M = values.shape[1]
    cols = 4
    rows = int(np.ceil(M / cols))
    fig, axes = P.plt.subplots(rows, cols, figsize=(9, 2.0 * rows))
    for ax, c in zip(axes.flat, values.columns):
        ax.hist(values[c], bins=50, color=P.CAT[0], edgecolor="white", linewidth=0.3)
        ax.set_title(f"{label(name, c)}  (skew {stats.skew(values[c]):+.2f})", fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[M:]:
        ax.set_visible(False)
    fig.suptitle(f"{name}: distribution of each variable (original units)", x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=P.INK)
    fig.tight_layout()
    return fig


def _heatmap(ax, c, name, title):
    labels = [label(name, x) if name == "Exchange" else x for x in c.columns]
    im = ax.imshow(c.values, cmap=P.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(c)), labels, fontsize=7.5)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else P.INK)
    ax.set_title(title, fontsize=9)
    return im


def fig_correlation(name, data_dir=DATA_DIR):
    """Correlation of levels (reproduces the proposal figure) next to correlation of one-step changes."""
    lvl, dif = correlations(name, data_dir)
    fig, axes = P.plt.subplots(1, 2, figsize=(10, 4.4))
    _heatmap(axes[0], lvl, name, "Levels")
    im = _heatmap(axes[1], dif, name, "One-step changes (proxy for forecast-error correlation)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Pearson correlation (training split)", color=P.INK2)
    fig.suptitle(f"{name}: how strongly the variables move together", x=0.01, ha="left", fontsize=10,
                 fontweight="bold", color=P.INK)
    return fig


def fig_acf(name, data_dir=DATA_DIR):
    """Autocorrelation of every variable (training split), small multiples."""
    values, _, splits = load(name, data_dir)
    per = DATASETS[name]["period"]
    nl = 3 * per if per else 60
    M = values.shape[1]
    cols = 4
    rows = int(np.ceil(M / cols))
    fig, axes = P.plt.subplots(rows, cols, figsize=(9, 1.9 * rows), sharey=True)
    for ax, c in zip(axes.flat, values.columns):
        a = acf(values[c].iloc[slice(*splits["train"])].to_numpy(float), nlags=nl, fft=True)
        ax.bar(range(nl + 1), a, width=0.9 if nl < 100 else 1.0, color=P.CAT[0], linewidth=0)
        if per:
            for k in range(per, nl + 1, per):
                ax.axvline(k, color=P.INK2, lw=0.6, ls=":")
        ax.axhline(0, color=P.AXIS, lw=0.6)
        ax.set_title(label(name, c), fontsize=8.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[M:]:
        ax.set_visible(False)
    unit = {"ETTh2": "hours", "Exchange": "days", "ILI": "weeks"}[name]
    note = f"; dotted lines every {per} {unit}" if per else ""
    fig.suptitle(f"{name}: autocorrelation up to {nl} {unit}{note}", x=0.01, ha="left", fontsize=10,
                 fontweight="bold", color=P.INK)
    fig.tight_layout()
    return fig


def fig_split_shift(name, data_dir=DATA_DIR):
    """Mean (dot) and +-1 std (bar) of each split in training z-units, per variable."""
    sh = split_shift(name, data_dir)
    fig, ax = P.plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(sh))
    for k, s in enumerate(["train", "val", "test"]):
        xs = x + (k - 1) * 0.22
        ax.errorbar(xs, sh[f"{s}_mean"], yerr=sh[f"{s}_std"], fmt="o", ms=5, color=P.CAT[k],
                    elinewidth=1.4, capsize=0, label={"train": "Train", "val": "Validation", "test": "Test"}[s])
    ax.axhline(0, color=P.AXIS, lw=0.8)
    ax.set_xticks(x, [label(name, c) for c in sh["variable"]], rotation=20, ha="right", fontsize=7.5)
    ax.set_ylabel("z-score (training statistics)")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{name}: level shift between training, validation and test periods", loc="left")
    fig.tight_layout()
    return fig


# --- reproductions of the three proposal figures (now on the official benchmark files) --------------

def fig_exchange_rolling(data_dir=DATA_DIR, window=250, pairs=(("0", "2"), ("3", "6"))):
    """Reproduces 'Exchange Rate: links between currencies change over time'."""
    values, _, _ = load("Exchange", data_dir)
    fig, ax = P.plt.subplots(figsize=(9, 3.6))
    full = []
    for k, (a, b) in enumerate(pairs):
        r = values[a].rolling(window).corr(values[b])
        full.append(values[a].corr(values[b]))
        ax.plot(r.index, r, color=P.CAT[k], lw=1.4,
                label=f"{label('Exchange', a)} vs {label('Exchange', b)} (full period r = {full[-1]:.2f})")
    ax.axhline(0, color=P.AXIS, lw=0.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Observation index (business days)")
    ax.set_ylabel(f"Rolling correlation ({window}-day window)")
    ax.legend(loc="lower left")
    ax.set_title("Exchange Rate: links between currencies change over time", loc="left")
    fig.tight_layout()
    return fig


def fig_ili_seasons(data_dir=DATA_DIR, cols=("% WEIGHTED ILI", "AGE 0-4", "AGE 5-24")):
    """Reproduces 'ILI: indicators peak together every flu season', with the reconstructed calendar."""
    values, time, splits = load("ILI", data_dir)
    z = zscore(values, splits)
    fig, ax = P.plt.subplots(figsize=(9, 3.8))
    _shade_splits(ax, time, splits, labels=True)
    for k, c in enumerate(cols):
        ax.plot(time, z[c], color=P.CAT[k], lw=1.2, label=label("ILI", c))
    i = int(np.argmax(z[cols[0]].iloc[:splits["train"][1]]))   # largest training peak
    ax.annotate("2009 H1N1 pandemic" if time.iloc[i].year == 2009 else "largest training peak",
                xy=(time.iloc[i], z[cols[0]].iloc[i]), xytext=(30, 10), textcoords="offset points",
                fontsize=8, color=P.INK2, arrowprops=dict(arrowstyle="-", color=P.INK2, lw=0.8))
    ax.set_ylabel("z-score (training statistics)")
    ax.set_xlabel("CDC week (reconstructed calendar)")
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("ILI: indicators peak together every flu season", loc="left", pad=14)
    fig.tight_layout()
    return fig
