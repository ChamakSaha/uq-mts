"""Data loading, chronological splits, standardization and sliding windows.

Splits follow the Time-Series-Library convention so results are comparable with prior work:
  * ETTh2: 12 / 4 / 4 months (train / validation / test)
  * Exchange Rate, ILI: 70 / 10 / 20 %
Validation and test segments start L steps early so their first window has a full input.
Data are z-scored with training statistics only; all metrics are computed on this scale.
"""
import hashlib
import warnings
import numpy as np
import pandas as pd
import torch

from .config import DATASETS, DATA_DIR


# ===================================================================================================
# PREPROCESSING STEP 1 - integrity check: the data files must match the pinned checksums
# ===================================================================================================
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_file(name, path):
    """Warn if a data file differs from the one used for the reported results."""
    if sha256(path) != DATASETS[name]["sha256"]:
        warnings.warn(f"{path}: checksum differs from the file used for the reported results; "
                      "results may differ.")


# ===================================================================================================
# PREPROCESSING STEP 2 - load the CSV and drop the date column
# ===================================================================================================
def load_frame(name, data_dir=DATA_DIR):
    """Raw CSV as a DataFrame (date column included), after the checksum check."""
    path = f"{data_dir}/{DATASETS[name]['file']}"
    check_file(name, path)
    return pd.read_csv(path)


def load_series(name, data_dir=DATA_DIR):
    """Numeric (T, M) array used by the models. The date column is dropped: no model uses
    calendar features, and for Exchange and ILI the dates are placeholder indices."""
    df = load_frame(name, data_dir)
    df = df.drop(columns=[c for c in df.columns if c.lower() == "date"])
    return df.values.astype(np.float32), list(df.columns)


# ===================================================================================================
# PREPROCESSING STEP 3 - chronological train / validation / test split (no shuffling)
# ===================================================================================================
def split_borders(name, n, L):
    if name.startswith("ETT"):
        # ETTh2: 12 / 4 / 4 months of hourly data (Informer protocol); the remaining rows are not used
        n_train, n_val_end, n_test_end = 12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24
    else:
        # Exchange, ILI: 70 / 10 / 20 % (Autoformer / Time-Series-Library protocol)
        n_train = int(n * 0.7)
        n_test = int(n * 0.2)
        n_val_end, n_test_end = n - n_test, n
    # validation and test start L rows early: those rows are only used as INPUT for the first window,
    # so every validation/test TARGET lies strictly after the previous split (no leakage)
    return {"train": (0, n_train), "val": (n_train - L, n_val_end), "test": (n_val_end - L, n_test_end)}


# ===================================================================================================
# PREPROCESSING STEP 5 - sliding windows: input = last L steps, target = value H steps later
# ===================================================================================================
def make_windows(segment, L, H=1):
    """segment: (T, M) -> X: (N, M, L) past window, Y: (N, M) value H steps after the window ends."""
    T = len(segment)
    idx = np.arange(T - L - H + 1)
    X = np.stack([segment[i:i + L].T for i in idx])
    Y = np.stack([segment[i + L + H - 1] for i in idx])
    return X, Y


# ===================================================================================================
# PREPROCESSING PIPELINE: steps 1-5 together (step 4 = z-score with TRAINING statistics only)
# ===================================================================================================
def prepare(name, data_dir=DATA_DIR, lookback=None, horizon=1):
    L = lookback or DATASETS[name]["lookback"]
    values, columns = load_series(name, data_dir)
    b = split_borders(name, len(values), L)
    train_raw = values[b["train"][0]:b["train"][1]]
    # PREPROCESSING STEP 4 - z-score every variable with the TRAINING mean and std only (no test information)
    mean, std = train_raw.mean(0), train_raw.std(0) + 1e-8
    norm = (values - mean) / std
    out = {"name": name, "L": L, "H": horizon, "M": values.shape[1], "columns": columns,
           "mean": mean, "std": std, "train_series": norm[b["train"][0]:b["train"][1]]}
    for part, (s, e) in b.items():
        X, Y = make_windows(norm[s:e], L, horizon)
        out[part] = (torch.tensor(X), torch.tensor(Y))
    return out
