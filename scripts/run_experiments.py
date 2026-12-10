"""ONE script runs ALL experiments. Which experiment it is depends only on the arguments:

  EXPERIMENT 1 - MAIN COMPARISON (UQ-MTS vs. the 3 baselines VAR, DLinear, GPVar)
      python scripts/run_experiments.py --models VAR DLinear GPVar UQ-MTS --save_preds \
             --out results/experiments/main.csv

  EXPERIMENT 2 - ABLATION STUDY (full UQ-MTS vs. UQ-MTS without one of its two Transformer branches)
      python scripts/run_experiments.py --models "w/o Temporal Transformer" "w/o Variable Transformer" \
             --out results/experiments/ablation.csv

  EXPERIMENT 3 - SENSITIVITY ANALYSIS (UQ-MTS with different lookback lengths L)
      python scripts/run_experiments.py --models UQ-MTS --datasets ETTh2 Exchange --lookbacks 24 48 192 \
             --out results/experiments/sensitivity.csv

  EXPERIMENT 4 - FORECAST HORIZON (forecast H steps ahead instead of 1)
      python scripts/run_experiments.py --models VAR GPVar UQ-MTS --datasets ETTh2 Exchange \
             --horizons 6 24 --out results/experiments/horizon.csv

  EFFICIENCY (parameters, training and inference time) is recorded automatically in every run.

Each run appends one row (dataset, model, seed, lookback, horizon, timing, 7 metrics) to the CSV given by --out.
A JSON file with the exact arguments and software/hardware environment is written next to each CSV.
All commands, in order, are in reproduce.sh and notebooks/00_colab_reproduce.ipynb.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS; must precede torch import

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere without installing
from uqmts.config import DATASETS, DATA_DIR, EXP_DIR, SEEDS   # noqa: E402
from uqmts.data import prepare                                  # noqa: E402
from uqmts.metrics import evaluate                              # noqa: E402
from uqmts.models import MODELS                                 # noqa: E402
from uqmts.train import fit_neural, fit_var                     # noqa: E402

# Fixed column order, so rows from models with different outputs line up in one CSV.
COLUMNS = ["dataset", "model", "seed", "lookback", "horizon", "params", "epochs", "lag_p", "best_val_loss",
           "train_s_per_epoch", "infer_ms_per_window", "MAE", "RMSE", "CRPS", "PICP", "MPIW", "ES", "NLL",
           "device", "torch"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=["VAR", "DLinear", "GPVar", "UQ-MTS"],
                    choices=["VAR", *MODELS])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--lookbacks", nargs="+", type=int, default=None,
                    help="input length L; default per dataset: 96 (ETTh2, Exchange), 24 (ILI)")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1], help="forecast H steps ahead")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--data_dir", default=str(DATA_DIR))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch (default: PyTorch's)")
    ap.add_argument("--out", default=str(EXP_DIR / "main.csv"))
    ap.add_argument("--save_preds", action="store_true", help="save seed-0 test predictions (case study)")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {"args": vars(args), "python": platform.python_version(), "torch": torch.__version__,
           "numpy": np.__version__, "pandas": pd.__version__, "device": args.device,
           "torch_threads": torch.get_num_threads(),
           "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor() or "cpu"}
    out.with_name(out.stem + "_config.json").write_text(json.dumps(env, indent=2))
    print(json.dumps(env))

    # loop over every combination requested on the command line
    for ds in args.datasets:                         # datasets
        for L in (args.lookbacks or [None]):         # lookback lengths (sensitivity analysis)
            for H in args.horizons:                  # forecast horizons (horizon experiment)
                data = prepare(ds, args.data_dir, L, H)          # preprocessing (uqmts/data.py)
                y = data["test"][1]
                for model in args.models:
                    for seed in ([0] if model == "VAR" else args.seeds):      # VAR is deterministic
                        # TRAIN (VAR: statsmodels; all others: PyTorch with early stopping)
                        if model == "VAR":
                            mu, Lm, info = fit_var(data)
                        else:
                            _, mu, Lm, info = fit_neural(model, data, seed, args.device, args.epochs, args.patience)
                        # EVALUATE on the test set and append one row to the CSV
                        row = {"dataset": ds, "model": model, "seed": seed, "lookback": data["L"], "horizon": H,
                               **info, **evaluate(mu, Lm, y, seed=seed), "device": args.device,
                               "torch": torch.__version__}
                        pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(
                            out, mode="a", header=not out.exists(), index=False)
                        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                        # save seed-0 test predictions (used by analyze_predictions.py for the case studies)
                        if args.save_preds and seed == 0:
                            pred_dir = out.parent / "preds"
                            pred_dir.mkdir(exist_ok=True)
                            tag = model.replace("/", "").replace(" ", "_")
                            np.savez_compressed(pred_dir / f"{ds}_{tag}_L{data['L']}_H{H}.npz",
                                                mu=mu.numpy(), y=y.numpy(),
                                                scale_tril=(Lm.numpy() if Lm is not None else np.zeros(0)),
                                                columns=np.array(data["columns"]))


if __name__ == "__main__":
    main()
