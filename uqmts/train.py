"""Seeding, training with early stopping, the VAR baseline, and timing/size measurements."""
import copy
import os
import random
import time
import numpy as np
import torch
from torch.distributions import MultivariateNormal
from statsmodels.tsa.api import VAR as StatsVAR

from .models import build


# ===================================================================================================
# REPRODUCIBILITY: fix every random seed and use deterministic GPU kernels
# ===================================================================================================
def set_seed(seed):
    """Fix every source of randomness we control. With the same data, code, library versions and
    hardware, a run reproduces the same numbers. Across different hardware (CPU vs. GPU, or two GPU
    types), floating-point differences can change results slightly (typically in the 3rd decimal)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ===================================================================================================
# TRAINING LOSS: Gaussian negative log-likelihood (probabilistic models) or MSE (point models)
# ===================================================================================================
def loss_fn(out, y):
    if out["scale_tril"] is None:
        return ((out["mu"] - y) ** 2).mean()
    return -MultivariateNormal(out["mu"], scale_tril=out["scale_tril"]).log_prob(y).mean()


@torch.no_grad()
def predict(model, X, device, batch=512):
    model.eval()
    mus, Ls = [], []
    for i in range(0, len(X), batch):
        o = model(X[i:i + batch].to(device))
        mus.append(o["mu"].cpu())
        Ls.append(None if o["scale_tril"] is None else o["scale_tril"].cpu())
    return torch.cat(mus), (None if Ls[0] is None else torch.cat(Ls))


# ===================================================================================================
# TRAINING of every neural model (UQ-MTS, its two ablation variants, DLinear, GPVar)
# ===================================================================================================
def fit_neural(name, data, seed, device, epochs=50, patience=5, lr=1e-3, batch=64):
    """Adam, mini-batches of 64, at most `epochs` epochs; keep the weights with the lowest
    validation loss and stop after `patience` epochs without improvement."""
    set_seed(seed)
    model = build(name, data["M"], data["L"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, Ytr = data["train"]
    Xva, Yva = data["val"]
    best, best_state, wait, epoch_times = float("inf"), None, 0, []
    g = torch.Generator().manual_seed(seed)              # same batch order on every machine
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for idx in torch.randperm(len(Xtr), generator=g).split(batch):
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx].to(device)), Ytr[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.time() - t0)
        model.eval()
        with torch.no_grad():
            val = np.mean([loss_fn(model(Xva[i:i + 512].to(device)), Yva[i:i + 512].to(device)).item()
                           for i in range(0, len(Xva), 512)])
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    Xte, _ = data["test"]
    t0 = time.time()
    mu, Lm = predict(model, Xte, device)
    infer_ms = (time.time() - t0) / len(Xte) * 1000
    info = {"params": sum(p.numel() for p in model.parameters()), "epochs": ep + 1,
            "best_val_loss": float(best), "train_s_per_epoch": float(np.mean(epoch_times)),
            "infer_ms_per_window": infer_ms}
    return model, mu, Lm, info


# ===================================================================================================
# BASELINE: VAR (classical statistical model with a full covariance), fitted with statsmodels
# ===================================================================================================
def fit_var(data, max_lags=24):
    """VAR(p) fitted by OLS on the training series, lag p chosen by AIC (p <= L/2).
    H-step forecast by recursion; its Gaussian covariance is the VAR forecast-error covariance
    for step H (equal to the residual covariance Sigma_u when H = 1). Deterministic: no seed."""
    t0 = time.time()
    res = StatsVAR(data["train_series"]).fit(maxlags=min(max_lags, data["L"] // 2), ic="aic")
    fit_s = time.time() - t0
    p, H, M = res.k_ar, data["H"], data["M"]
    Xte, _ = data["test"]
    hist = Xte.numpy().transpose(0, 2, 1).copy()          # (N, L, M), oldest -> newest
    t0 = time.time()
    for _ in range(H):                                     # y_t = c + sum_k A_k y_{t-k}
        nxt = np.repeat(res.intercept[None], len(hist), 0)
        for k in range(p):
            nxt = nxt + hist[:, -1 - k] @ res.coefs[k].T
        hist = np.concatenate([hist, nxt[:, None]], 1)
    mu = hist[:, -1]
    cov = res.mse(H)[-1] if H > 1 else res.sigma_u
    Lchol = np.linalg.cholesky(np.asarray(cov) + 1e-8 * np.eye(M))
    infer_ms = (time.time() - t0) / len(hist) * 1000
    info = {"params": int(res.coefs.size + res.intercept.size), "epochs": 1, "lag_p": p,
            "best_val_loss": float("nan"), "train_s_per_epoch": fit_s, "infer_ms_per_window": infer_ms}
    return (torch.tensor(mu, dtype=torch.float32),
            torch.tensor(np.repeat(Lchol[None], len(mu), 0), dtype=torch.float32), info)
