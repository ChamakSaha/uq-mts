"""Evaluation metrics, all computed on the z-scored test set.

Point:          MAE, RMSE
Per-variable:   CRPS (closed form for a Gaussian marginal), PICP (95% coverage), MPIW (95% width)
Joint:          Energy Score (ES, from samples), NLL (multivariate Gaussian)
Lower is better for all except PICP, whose target is 95%.
"""
import math
import torch
from torch.distributions import MultivariateNormal, Normal

Z95 = 1.959964


# ===================================================================================================
# METRIC: CRPS (per-variable distribution accuracy), closed form for a Gaussian
# ===================================================================================================
def gaussian_crps(mu, sigma, y):
    z = (y - mu) / sigma
    n = Normal(0.0, 1.0)
    return sigma * (z * (2 * n.cdf(z) - 1) + 2 * torch.exp(n.log_prob(z)) - 1 / math.sqrt(math.pi))


# ===================================================================================================
# METRIC: Energy Score (joint, multivariate distribution accuracy)
# ===================================================================================================
def energy_score(dist, y, n_samples=100):
    """ES = E||X - y|| - 0.5 E||X - X'||, with X, X' independent draws from the forecast."""
    X = dist.sample((n_samples,))       # (S, N, M)
    Xp = dist.sample((n_samples,))
    term1 = (X - y).norm(dim=-1).mean(0)
    term2 = (X - Xp).norm(dim=-1).mean(0)
    return term1 - 0.5 * term2


@torch.no_grad()
# ===================================================================================================
# EVALUATION: all 7 metrics (MAE, RMSE, CRPS, PICP, MPIW, ES, NLL) for one model on the test set
# ===================================================================================================
def evaluate(mu, scale_tril, y, n_samples=100, seed=0):
    out = {"MAE": (mu - y).abs().mean().item(), "RMSE": ((mu - y) ** 2).mean().sqrt().item()}
    if scale_tril is None:
        return out
    torch.manual_seed(seed)
    dist = MultivariateNormal(mu, scale_tril=scale_tril)
    sigma = scale_tril.pow(2).sum(-1).sqrt()  # marginal std = sqrt(diag(L L^T))
    out.update({
        "CRPS": gaussian_crps(mu, sigma, y).mean().item(),
        "PICP": ((y - mu).abs() <= Z95 * sigma).float().mean().item() * 100,
        "MPIW": (2 * Z95 * sigma).mean().item(),
        "ES": energy_score(dist, y, n_samples).mean().item(),
        "NLL": (-dist.log_prob(y)).mean().item(),
    })
    return out
