"""Window-level analysis of the saved test predictions (seed 0, H = 1).

1. NLL breakdown     mean vs. median NLL per model, and how much of the mean comes from the worst 1 % of
                     test windows - a high mean NLL driven by a few windows means over-confidence on
                     rare events, not uniformly poor uncertainty.
2. Correlation check does the predicted error correlation (from Sigma) match the correlation of the
                     actual test errors? This tests the joint part of the uncertainty directly.
3. Case study        actual vs. UQ-MTS vs. a baseline with 95 % intervals: a typical period and the period
                     around UQ-MTS's worst test window (failure case).

Needs predictions written by:  python scripts/run_experiments.py ... --save_preds
Usage:                          python scripts/analyze_predictions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import MultivariateNormal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uqmts import eda, plotting as P                                    # noqa: E402
from uqmts.config import DATASETS, EXP_DIR, FIG_DIR, TABLE_DIR, RESULTS_DIR   # noqa: E402
from uqmts.metrics import Z95                                            # noqa: E402

PRED_DIR = EXP_DIR / "preds"
PROB_MODELS = ["VAR", "GPVar", "UQ-MTS"]                       # models that output a covariance
# case study: (variable to plot, baseline drawn next to UQ-MTS, number of steps shown)
CASE = {"ETTh2": ("OT", "GPVar", 168), "Exchange": ("OT", "GPVar", 120), "ILI": ("% WEIGHTED ILI", "GPVar", 52)}


def load(ds, model):
    f = PRED_DIR / f"{ds}_{model.replace('/', '').replace(' ', '_')}_L{DATASETS[ds]['lookback']}_H1.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return {"y": z["y"], "mu": z["mu"], "L": z["scale_tril"], "columns": list(z["columns"])}


def window_nll(p):
    d = MultivariateNormal(torch.tensor(p["mu"]), scale_tril=torch.tensor(p["L"]))
    return (-d.log_prob(torch.tensor(p["y"]))).numpy()


def corr_from_tril(Lm):
    S = Lm @ np.swapaxes(Lm, 1, 2)
    d = np.sqrt(np.einsum("nii->ni", S))
    return S / (d[:, :, None] * d[:, None, :])


def test_time(ds, n):
    """Calendar of the test targets (real dates for ETTh2 and ILI, index for Exchange)."""
    _, time, splits = eda.load(ds)
    start = splits["test"][0]
    return time.iloc[start:start + n].reset_index(drop=True)


def nll_breakdown():
    rows = []
    for ds in DATASETS:
        for m in PROB_MODELS:
            p = load(ds, m)
            if p is None:
                continue
            nll = window_nll(p)
            k = max(1, int(np.ceil(0.01 * len(nll))))
            worst = np.sort(nll)[-k:]
            t = test_time(ds, len(nll))
            rows.append({"dataset": ds, "model": m, "mean_NLL": nll.mean(), "median_NLL": np.median(nll),
                         "mean_NLL_without_worst_1%": np.sort(nll)[:-k].mean(),
                         "worst_window_NLL": nll.max(),
                         "worst_window_time": str(t.iloc[int(nll.argmax())])[:16]})
    return pd.DataFrame(rows)


def correlation_check():
    rows, mats = [], {}
    for ds in DATASETS:
        for m in PROB_MODELS:
            p = load(ds, m)
            if p is None:
                continue
            resid = p["y"] - p["mu"]
            emp = np.corrcoef(resid.T)
            pred = corr_from_tril(p["L"]).mean(0)
            off = ~np.eye(len(emp), dtype=bool)
            rows.append({"dataset": ds, "model": m,
                         "mean_|actual error corr|": np.abs(emp[off]).mean(),
                         "mean_|predicted corr|": np.abs(pred[off]).mean(),
                         "mean_|predicted - actual|": np.abs(pred - emp)[off].mean()})
            mats[(ds, m)] = (emp, pred, p["columns"])
    return pd.DataFrame(rows), mats


def fig_correlation_check(mats, ds="ETTh2"):
    models = [m for m in ["VAR", "GPVar", "UQ-MTS"] if (ds, m) in mats]
    emp, _, cols = mats[(ds, models[-1])]
    fig, axes = P.plt.subplots(1, len(models) + 1, figsize=(3.0 * (len(models) + 1), 3.2))
    panels = [("Actual test-error correlation", emp)] + [(f"Predicted by {m}", mats[(ds, m)][1]) for m in models]
    for ax, (title, c) in zip(axes, panels):
        im = ax.imshow(c, cmap=P.DIVERGING, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=6.5)
        ax.set_yticks(range(len(cols)), cols, fontsize=6.5)
        ax.grid(False)
        ax.set_title(title, fontsize=8.5)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    fig.suptitle(f"{ds}: do the forecasts get the cross-variable error correlation right?", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    P.save(fig, FIG_DIR / "results" / f"correlation_check_{ds}")


def fig_case(ds):
    var, base_name, length = CASE[ds]
    ours, base = load(ds, "UQ-MTS"), load(ds, base_name)
    if ours is None or base is None:
        return None
    j = ours["columns"].index(var)
    sd = lambda p: np.sqrt((p["L"] ** 2).sum(-1))[:, j]
    y, mu, s, bmu, bs = ours["y"][:, j], ours["mu"][:, j], sd(ours), base["mu"][:, j], sd(base)
    t = test_time(ds, len(y))
    nll = window_nll(ours)
    worst = int(np.argmax(nll))
    starts = [0, max(0, min(worst - length // 2, len(y) - length))]
    fig, axes = P.plt.subplots(1, 2, figsize=(10, 3.0))
    for ax, s0, title in zip(axes, starts, ["(a) Start of the test period", "(b) Around UQ-MTS's worst test window"]):
        idx = np.arange(s0, s0 + length)
        x = t.iloc[idx]
        ax.fill_between(x, bmu[idx] - Z95 * bs[idx], bmu[idx] + Z95 * bs[idx], color="#bdbdbd", alpha=0.45,
                        lw=0, label=f"{base_name} 95% interval")
        ax.fill_between(x, mu[idx] - Z95 * s[idx], mu[idx] + Z95 * s[idx], color=P.CAT[1], alpha=0.3, lw=0,
                        label="UQ-MTS 95% interval")
        ax.plot(x, mu[idx], color=P.CAT[1], lw=1.3, label="UQ-MTS mean")
        ax.plot(x, y[idx], color=P.INK, lw=1.2, label="Actual")
        if s0 == starts[1]:
            ax.axvline(t.iloc[worst], color=P.CAT[7], ls="--", lw=1)
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
    axes[0].set_ylabel(f"{eda.label(ds, var)} (z-score)")
    axes[0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.suptitle(f"{ds}: one-step forecasts with 95% intervals", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    P.save(fig, FIG_DIR / "results" / f"case_study_{ds}")
    return t.iloc[worst]


def main():
    P.use_style()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = ["# Window-level analysis of test predictions (seed 0, H = 1)\n",
           "_Generated by `python scripts/analyze_predictions.py`._\n"]
    nb = nll_breakdown()
    nb.round(3).to_csv(TABLE_DIR / "nll_breakdown.csv", index=False)
    out += ["## NLL breakdown\n", nb.to_markdown(index=False, floatfmt=".2f"), ""]
    cc, mats = correlation_check()
    cc.round(3).to_csv(TABLE_DIR / "correlation_check.csv", index=False)
    out += ["## Predicted vs. actual error correlation\n",
            "Smaller `mean_|predicted - actual|` = the predicted error correlations are closer to the real ones.\n",
            cc.to_markdown(index=False, floatfmt=".3f"), ""]
    for ds in DATASETS:
        if (ds, "UQ-MTS") in mats:
            fig_correlation_check(mats, ds)
        w = fig_case(ds)
        if w is not None:
            out.append(f"- Case study {ds}: worst UQ-MTS test window at {str(w)[:16]}")
    (RESULTS_DIR / "PREDICTION_ANALYSIS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
