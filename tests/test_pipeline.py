"""Correctness checks for the data pipeline, metrics, models and the VAR baseline.

Run with:  pytest -q          (about 30 seconds on a CPU; no training involved)
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uqmts.config import DATASETS, DATA_DIR            # noqa: E402
from uqmts.data import load_series, prepare, sha256, split_borders  # noqa: E402
from uqmts.metrics import evaluate, gaussian_crps      # noqa: E402
from uqmts.models import MODELS, build                 # noqa: E402
from uqmts.train import fit_var                        # noqa: E402


# ----------------------------------------------------------------------------------- data -------
@pytest.mark.parametrize("name", list(DATASETS))
def test_checksums_match(name):
    """The data files are byte-identical to the ones used for the reported results."""
    assert sha256(DATA_DIR / DATASETS[name]["file"]) == DATASETS[name]["sha256"]


@pytest.mark.parametrize("name", list(DATASETS))
def test_no_leakage_and_alignment(name):
    d = prepare(name)
    b = split_borders(name, len(load_series(name)[0]), d["L"])
    # validation/test windows start L rows early (inputs only), so their first target is the first
    # row after the previous split: no target is ever seen in an earlier split
    assert b["val"][0] + d["L"] == b["train"][1]
    assert b["test"][0] + d["L"] == b["val"][1]
    assert len(d["val"][0]) == b["val"][1] - b["val"][0] - d["L"]
    X, Y = d["test"]
    assert torch.allclose(Y[:-1], X[1:, :, -1])             # target of window i = last input of window i+1
    assert X.shape[1:] == (d["M"], d["L"])


@pytest.mark.parametrize("name", list(DATASETS))
def test_zscore_uses_training_statistics(name):
    d = prepare(name)
    s = torch.tensor(d["train_series"])
    assert torch.allclose(s.mean(0), torch.zeros(d["M"]), atol=1e-4)
    assert torch.allclose(s.std(0, unbiased=False), torch.ones(d["M"]), atol=1e-3)


# -------------------------------------------------------------------------------- metrics -------
def test_crps_closed_form_matches_monte_carlo():
    torch.manual_seed(0)
    mu, s, y = torch.tensor([0.3]), torch.tensor([0.7]), torch.tensor([1.1])
    X, Xp = Normal(mu, s).sample((400_000,)), Normal(mu, s).sample((400_000,))
    mc = (X - y).abs().mean() - 0.5 * (X - Xp).abs().mean()
    assert abs(gaussian_crps(mu, s, y).item() - mc.item()) < 5e-3


def test_calibrated_forecast_scores_as_expected():
    """For a correctly specified forecast, PICP ~ 95 % and NLL ~ the Gaussian entropy."""
    torch.manual_seed(1)
    A = torch.randn(4, 4)
    S = A @ A.T + torch.eye(4)
    Lc = torch.linalg.cholesky(S)
    n = 20_000
    mu = torch.zeros(n, 4)
    y = MultivariateNormal(mu, scale_tril=Lc.expand(n, 4, 4)).sample()
    r = evaluate(mu, Lc.expand(n, 4, 4), y)
    assert abs(r["PICP"] - 95) < 0.6
    assert abs(r["NLL"] - MultivariateNormal(torch.zeros(4), S).entropy().item()) < 0.05


# --------------------------------------------------------------------------------- models -------
@pytest.mark.parametrize("name", list(MODELS))
def test_model_outputs_are_valid(name):
    torch.manual_seed(0)
    m = build(name, 7, 96).eval()
    x = torch.randn(5, 7, 96)
    out = m(x)
    assert out["mu"].shape == (5, 7)
    if out["scale_tril"] is not None:
        Lm = out["scale_tril"]
        assert Lm.shape == (5, 7, 7)
        assert torch.all(torch.diagonal(Lm, dim1=1, dim2=2) > 0)          # valid Cholesky factor
        # last-value normalisation: shifting the input shifts the mean, not the uncertainty
        out2 = m(x + 3.0)
        assert torch.allclose(out["mu"] + 3.0, out2["mu"], atol=1e-4)
        assert torch.allclose(Lm, out2["scale_tril"], atol=1e-5)


def test_var_recursion_matches_statsmodels():
    from statsmodels.tsa.api import VAR
    d = prepare("ILI")
    mu, _, info = fit_var(d)
    res = VAR(d["train_series"]).fit(maxlags=d["L"] // 2, ic="aic")
    X = d["test"][0].numpy()
    for i in (0, 50, len(X) - 1):
        f = res.forecast(X[i].T[-res.k_ar:], 1)[0]
        assert np.allclose(f, mu[i].numpy(), atol=1e-4)
