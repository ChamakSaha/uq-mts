"""Central configuration: repository paths, dataset metadata and shared experiment settings.

Every script imports its paths and dataset definitions from here, so a change (e.g. a new
dataset) is made in one place only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
EXP_DIR = RESULTS_DIR / "experiments"                # raw per-run results (CSV)
EDA_DIR = RESULTS_DIR / "eda"                        # EDA tables (CSV / Markdown)
TABLE_DIR = RESULTS_DIR / "tables"                   # report-ready tables (Markdown / LaTeX)
FIG_DIR = ROOT / "figures"

SEEDS = (0, 1, 2)

# The three public benchmarks, exactly as distributed with the Time-Series-Library (TSLib).
# sha256 pins the exact bytes used for the reported results (see data/README.md).
DATASETS = {
    "ETTh2": {
        "file": "ETTh2.csv",
        "sha256": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        "lookback": 96,
        "frequency": "hourly",
        "period": 24,                      # dominant seasonal period (steps) used in the EDA
        "domain": "Energy",
        "coverage": "Jul 2016 - Jun 2018 (real timestamps)",
        "dates_are_real": True,
        "source": "Zhou et al., Informer (AAAI 2021); github.com/zhouhaoyi/ETDataset",
    },
    "Exchange": {
        "file": "exchange_rate.csv",
        "sha256": "48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842",
        "lookback": 96,
        "frequency": "daily (business days)",
        "period": None,                    # no seasonality expected for exchange rates
        "domain": "Finance",
        "coverage": "1990 - 2016 (date column is a placeholder index)",
        "dates_are_real": False,
        "source": "Lai et al., LSTNet (SIGIR 2018); github.com/laiguokun/multivariate-time-series-data",
    },
    "ILI": {
        "file": "national_illness.csv",
        "sha256": "93601f64d2566dc796ca4305adad8b8560c2db1a1ff04543c3bd813a7263570a",
        "lookback": 24,
        "frequency": "weekly",
        "period": 52,
        "domain": "Public health",
        "coverage": "CDC weeks 2002-W40 to 2021-W13 (date column is a placeholder index)",
        "dates_are_real": False,
        "source": "US CDC ILINet via Wu et al., Autoformer (NeurIPS 2021)",
    },
}
