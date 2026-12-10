# UQ-MTS: A Dual-Transformer Framework for Joint Uncertainty Quantification in Multivariate Time Series

UQ-MTS forecasts several related time series together. For each forecast it predicts a mean for every
variable and a full covariance matrix, which gives the uncertainty of each variable and the correlation
between variables. A Temporal Transformer models each variable over time, and a Variable Transformer
models the relationships between variables.

Course project for IDC4290/CIS5930, Florida State University.

<p align="center"><img src="figures/architecture/UQ-MTS_architecture.png" width="90%"></p>

## 1. Setup

Python 3.10 or newer. A GPU is recommended for the full experiments.

```bash
git clone https://github.com/ChamakSaha/uq-mts.git
cd uq-mts
pip install -r requirements.txt
python scripts/download_data.py      # downloads the 3 datasets into data/raw/ and checks them
python -m pytest -q tests            # 17 tests should pass
```

**Google Colab:** open `notebooks/00_colab_reproduce.ipynb`, select a GPU runtime and run all cells.

## 2. Data

| Dataset | Domain | Variables | Length | Split (train/val/test) | Lookback L |
|---|---|---|---|---|---|
| ETTh2 | Energy | 7 | 17,420 hours (14,400 used) | 12 / 4 / 4 months | 96 |
| Exchange | Finance | 8 | 7,588 days | 70 / 10 / 20 % | 96 |
| ILI | Public health | 7 | 966 weeks | 70 / 10 / 20 % | 24 |

The data files are not stored in this repository. `scripts/download_data.py` downloads the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) versions. Sources and licences are in
[`data/README.md`](data/README.md).

## 3. Reproduce the results

Run everything at once (trains 117 models; a GPU is recommended):

```bash
bash reproduce.sh
```

Or one command per result:

| Result | Command | Output |
|---|---|---|
| Data analysis figures | `python scripts/run_eda.py` | `figures/eda/` |
| Main comparison (Table: main results) | `python scripts/run_experiments.py --models VAR DLinear GPVar UQ-MTS --save_preds --out results/experiments/main.csv` | `results/experiments/main.csv` |
| Ablation | `python scripts/run_experiments.py --models "w/o Temporal Transformer" "w/o Variable Transformer" --out results/experiments/ablation.csv` | `results/experiments/ablation.csv` |
| Lookback sensitivity | see step 5 in `reproduce.sh` | `results/experiments/sensitivity.csv` |
| Forecast horizon | see step 6 in `reproduce.sh` | `results/experiments/horizon.csv` |
| Tables and result figures | `python scripts/summarize_results.py` | `results/tables/`, `figures/results/` |
| Case studies, NLL breakdown, correlation check | `python scripts/analyze_predictions.py` | `figures/results/`, `results/tables/` |
| LaTeX tables for the paper | `python scripts/make_paper_tables.py` | `results/tables/paper_tables.tex` |

**Seeds and logs.** Every neural model is trained with seeds 0, 1 and 2 (tables report the mean).
The reported numbers are already in `results/`, and each experiment has a `*_config.json` with the
exact settings, library versions and hardware (Tesla T4 GPU).

## 4. Main results

One-step-ahead forecasts, mean over 3 seeds (lower is better, except PICP: closest to 95 % is better).

| Dataset | Model | MAE | CRPS | PICP (%) | Energy Score | NLL |
|---|---|---|---|---|---|---|
| ETTh2 | VAR | 0.167 | 0.124 | 93.2 | 0.439 | **-1.88** |
| | DLinear | 0.160 | - | - | - | - |
| | GPVar | 0.160 | 0.125 | 94.3 | 0.443 | -1.72 |
| | **UQ-MTS** | **0.153** | **0.123** | **95.6** | **0.435** | 1.36 |
| Exchange | VAR | 0.028 | **0.023** | **96.7** | 0.083 | -8.86 |
| | DLinear | 0.029 | - | - | - | - |
| | GPVar | **0.027** | **0.023** | 96.9 | **0.082** | **-10.39** |
| | **UQ-MTS** | **0.027** | **0.023** | 97.4 | **0.082** | -9.92 |
| ILI | VAR | 0.258 | 0.209 | 81.3 | 0.663 | 20.88 |
| | DLinear | 0.245 | - | - | - | - |
| | GPVar | 0.246 | 0.187 | 91.8 | 0.602 | **4.05** |
| | **UQ-MTS** | **0.236** | **0.180** | **91.9** | **0.578** | 7.27 |

Bold = best; models that tie at the shown precision are all bold. DLinear is a point-forecast model, so it has no uncertainty metrics. Full tables: `results/RESULTS.md`.

## 5. Repository structure

```
uqmts/        model, data loading, training, metrics
scripts/      one script per step (data, experiments, tables, figures)
notebooks/    Colab notebook to run everything
results/      reported numbers (CSV, Markdown and LaTeX tables)
figures/      all figures
tests/        correctness tests
```

## 6. Licence

Code: MIT (see `LICENSE`). The datasets belong to their original authors; please cite Informer (ETTh2),
LSTNet (Exchange) and Autoformer / CDC ILINet (ILI), as listed in `data/README.md`.
