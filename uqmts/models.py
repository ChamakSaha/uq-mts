"""UQ-MTS (transformer-based), its ablation variants, and the neural baselines.

Every model maps a window X (B, M, L) to a dict:
  "mu":         (B, M) predicted mean of the target step
  "scale_tril": (B, M, M) lower-triangular factor of the covariance Sigma = L L^T,
                or None for point forecasters (DLinear, UQ-MTS trained with MSE).
VAR is fitted with statsmodels in train.py.

UQ-MTS architecture
  Temporal Transformer  (attention over time, per variable; patches as tokens)   -> E_t (B, M, d)
  Variable Transformer  (attention over variables; each variable's window = token) -> E_v (B, M, d)
  Fusion                E = E_t * E_v (element-wise)
  Mean head             shared MLP per variable                                    -> mu (B, M)
  Covariance head       MLP on all of E -> lower-triangular L, Sigma = L L^T + s^2 I -> (B, M, M)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Same minimum predictive standard deviation (z-score units) for every probabilistic model,
# so no model can claim near-zero variance and blow up the NLL on a few test windows.
SIGMA_MIN = 0.03


# =====================================================================================================
# BUILDING BLOCKS of UQ-MTS: transformer encoder layer, Temporal Transformer, Variable Transformer
# =====================================================================================================
class EncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer that can also return its attention weights."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, w


class TemporalTransformer(nn.Module):
    """Attention over time (PatchTST-style, Nie et al. ICLR 2023). Each variable's window is cut into
    patches; the patches are the tokens; the same encoder is shared by all variables.
    Output: one d-dimensional summary of each variable's history, E_t (B, M, d)."""

    def __init__(self, L, d=32, heads=4, layers=2, dropout=0.1, n_patches=12):
        super().__init__()
        self.P = max(2, math.ceil(L / n_patches))      # patch length
        self.N = math.ceil(L / self.P)                  # number of patches
        self.pad = self.N * self.P - L                  # left-pad so L divides into patches
        self.embed = nn.Linear(self.P, d)
        self.pos = nn.Parameter(torch.randn(self.N, d) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(self.N * d, d)            # flatten head keeps the order of the patches

    def forward(self, X):
        B, M, L = X.shape
        if self.pad:
            X = torch.cat([X[:, :, :1].expand(-1, -1, self.pad), X], -1)
        z = X.reshape(B * M, self.N, self.P)            # (B*M, patches, patch length)
        z = self.embed(z) + self.pos
        for layer in self.layers:
            z, _ = layer(z)
        z = self.norm(z).reshape(B, M, -1)
        return self.head(z)                              # (B, M, d)


class VariableTransformer(nn.Module):
    """Attention over variables (iTransformer-style, Liu et al. ICLR 2024). Each variable's whole
    window plus a learned identity vector is one token; attention weights, recomputed for every
    window, show which variables inform which. Output E_v (B, M, d)."""

    def __init__(self, M, L, d=32, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.token = nn.Linear(L, d)
        self.ident = nn.Parameter(torch.randn(M, d) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer(d, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, X, return_attn=False):
        z = self.token(X) + self.ident
        attn = []
        for layer in self.layers:
            z, w = layer(z)
            attn.append(w)
        z = self.norm(z)
        return (z, attn) if return_attn else z


# =====================================================================================================
# PROPOSED MODEL: UQ-MTS  (the arguments temporal / variable / cov also create the ABLATION variants)
# =====================================================================================================
class UQMTS(nn.Module):
    """UQ-MTS. The two switches create the ABLATION variants:
    temporal=False -> 'w/o Temporal Transformer'      variable=False -> 'w/o Variable Transformer'.
    Output: mean mu (B, M) and the Cholesky factor of the full covariance Sigma (B, M, M)."""

    def __init__(self, M, L, d=32, hidden=64, temporal=True, variable=True, dropout=0.1):
        super().__init__()
        assert temporal or variable, "at least one encoder is needed"
        self.M = M
        # Temporal Transformer: attention over time inside each variable (PatchTST-style)
        self.temporal = TemporalTransformer(L, d, dropout=dropout) if temporal else None
        # Variable Transformer: attention across variables (iTransformer-style)
        self.variable = VariableTransformer(M, L, d, dropout=dropout) if variable else None
        # Mean head: shared MLP per variable -> one mean per variable
        self.mean_head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # Covariance head: M(M+1)/2 numbers -> lower-triangular Cholesky factor L
        self.cov_head = nn.Sequential(nn.Linear(M * d, hidden), nn.GELU(), nn.Linear(hidden, M * (M + 1) // 2))
        self.register_buffer("tril_idx", torch.tril_indices(M, M))

    def embed(self, X):
        Et = self.temporal(X) if self.temporal is not None else None
        Ev = self.variable(X) if self.variable is not None else None
        if Et is None:                                   # ablation: w/o Temporal Transformer
            return Ev
        if Ev is None:                                   # ablation: w/o Variable Transformer
            return Et
        return Et * Ev                                   # full model: Hadamard fusion

    def forward(self, X):
        E = self.embed(X)
        mu = self.mean_head(E).squeeze(-1)
        c = self.cov_head(E.flatten(1))
        Lm = torch.zeros(X.shape[0], self.M, self.M, device=X.device, dtype=X.dtype)
        Lm[:, self.tril_idx[0], self.tril_idx[1]] = c
        d = torch.arange(self.M, device=X.device)
        Lm[:, d, d] = F.softplus(Lm[:, d, d]) + 1e-3     # positive diagonal -> L L^T is always valid
        # isotropic floor (as GPVar's diagonal term): every eigenvalue of Sigma >= SIGMA_MIN^2
        Sigma = Lm @ Lm.transpose(1, 2) + SIGMA_MIN ** 2 * torch.eye(self.M, device=X.device)
        return {"mu": mu, "scale_tril": torch.linalg.cholesky(Sigma)}


# =====================================================================================================
# BASELINE MODELS: DLinear (point forecast), GPVar (low-rank joint uncertainty); VAR is in train.py
# =====================================================================================================
class DLinear(nn.Module):
    """Zeng et al. (AAAI 2023): moving-average decomposition + two linear layers, shared over variables."""

    def __init__(self, M, L, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.seasonal, self.trend = nn.Linear(L, 1), nn.Linear(L, 1)

    def forward(self, X):
        p = (self.kernel - 1) // 2
        xp = torch.cat([X[:, :, :1].repeat(1, 1, p), X, X[:, :, -1:].repeat(1, 1, self.kernel - 1 - p)], -1)
        trend = F.avg_pool1d(xp, self.kernel, stride=1)
        return {"mu": (self.seasonal(X - trend) + self.trend(trend)).squeeze(-1), "scale_tril": None}


class _SeriesLSTM(nn.Module):
    """Shared LSTM over each variable's own history (global univariate model, as in GPVar)."""

    def __init__(self, M, hidden=40, layers=2, emb=4, dropout=0.1):
        super().__init__()
        self.var_emb = nn.Embedding(M, emb)
        self.lstm = nn.LSTM(1 + emb, hidden, layers, batch_first=True, dropout=dropout)

    def forward(self, X):
        B, M, L = X.shape
        ids = torch.arange(M, device=X.device).repeat(B)
        x = torch.cat([X.reshape(B * M, L, 1), self.var_emb(ids)[:, None, :].expand(-1, L, -1)], -1)
        h, _ = self.lstm(x)
        return h[:, -1].view(B, M, -1)


class GPVar(nn.Module):
    """Salinas et al. (NeurIPS 2019), direct one-step version: low-rank-plus-diagonal Gaussian
    Sigma = V V^T + D, each variable's row of V produced by the shared LSTM.
    Simplification: the Gaussian-copula marginal transform is omitted (data are already z-scored)."""

    def __init__(self, M, L, hidden=40, rank=2):
        super().__init__()
        self.rnn, self.out = _SeriesLSTM(M, hidden), nn.Linear(hidden, 2 + rank)

    def forward(self, X):
        o = self.out(self.rnn(X))
        V, d = o[..., 2:], F.softplus(o[..., 1]) + SIGMA_MIN ** 2
        Sigma = V @ V.transpose(1, 2) + torch.diag_embed(d)
        return {"mu": o[..., 0], "scale_tril": torch.linalg.cholesky(Sigma)}


# =====================================================================================================
# PREPROCESSING INSIDE THE MODEL: last-value normalisation, applied to every neural model the same way
# =====================================================================================================
class LastValueNorm(nn.Module):
    """Applied to every neural model alike: subtract each variable's last observed value from its
    window and add it back to the predicted mean (as in NLinear, Zeng et al. 2023), so models
    forecast the change from the last step. The covariance is unchanged (the shift is a constant)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, X):
        last = X[:, :, -1:]
        out = self.model(X - last)
        return {"mu": out["mu"] + last.squeeze(-1), "scale_tril": out["scale_tril"]}


# =====================================================================================================
# MODEL REGISTRY - every model name used on the command line (--models ...) is defined here.
# =====================================================================================================
MODELS = {
    # ---- PROPOSED MODEL ------------------------------------------------------------------------------
    "UQ-MTS": lambda M, L: UQMTS(M, L),        # Temporal + Variable Transformer, full covariance, NLL loss

    # ---- ABLATION STUDY: UQ-MTS with exactly ONE branch removed ----------------------------------------
    "w/o Temporal Transformer": lambda M, L: UQMTS(M, L, temporal=False),  # tests: is attention over time needed?
    "w/o Variable Transformer": lambda M, L: UQMTS(M, L, variable=False),  # tests: is attention across variables needed?

    # ---- BASELINES (neural; the statistical VAR baseline is fitted in train.py) -------------------------
    "DLinear": lambda M, L: DLinear(M, L),      # point forecast only (no uncertainty)
    "GPVar": lambda M, L: GPVar(M, L),          # joint uncertainty with a low-rank covariance
}


def build(name, M, L):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from VAR, {', '.join(MODELS)}")
    return LastValueNorm(MODELS[name](M, L))
