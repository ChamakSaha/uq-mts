# UQ-MTS: Graph-free joint uncertainty quantification for multivariate time-series forecasting

UQ-MTS forecasts several related time series at once and returns, for every forecast, a **full
multivariate Gaussian distribution**: a mean for each variable *and* a covariance matrix Σ that says how
uncertain each variable is and **how the forecast errors of different variables are correlated**. It needs
no predefined graph between the variables: a Temporal Transformer models each variable's history and a
Variable Transformer learns the dependencies between variables from the data.

This repository contains the complete, reproducible pipeline behind the project: exploratory data analysis,
preprocessing, the model and three baselines, the evaluation protocol, all experiments, and the scripts that
turn raw results into the tables and figures below.

<p align="center"><img src="figures/architecture/UQ-MTS_architecture.png" width="95%"></p>

## Contents

1. [Research question](#1-research-question)
2. [Repository structure](#2-repository-structure)
3. [Datasets](#3-datasets)
4. [Installation](#4-installation)
5. [Quick start](#5-quick-start)
6. [Reproducing every result](#6-reproducing-every-result)
7. [Methodology](#7-methodology)
8. [Exploratory data analysis: key findings](#8-exploratory-data-analysis-key-findings)
9. [Results](#9-results)
10. [Reproducibility guidelines](#10-reproducibility-guidelines)
11. [Extending the work](#11-extending-the-work)
12. [Citation, licence and acknowledgements](#12-citation-licence-and-acknowledgements)

## 1. Research question

A forecast can say three increasingly informative things:

| Level | Output | Example question it answers | Models here |
|---|---|---|---|
| Point | one value per variable | "Oil temperature will be 31 °C." | DLinear |
| Per-variable uncertainty | a mean and a variance per variable | "...give or take 2 °C." | the per-variable part (marginals) of VAR, GPVar, UQ-MTS |
| **Joint uncertainty** | a mean vector and a full covariance matrix Σ | "...and if the load is higher than forecast, the temperature probably is too." | VAR, GPVar (low-rank), **UQ-MTS** |

Joint uncertainty matters whenever decisions depend on several variables at once (the risk that *all*
indicators exceed a threshold together, conditional "what-if" forecasts). UQGNN (Uncertainty Quantification of
Graph Neural Networks for multivariate spatio-temporal prediction) models a full covariance but needs a graph
and never evaluates the correlations it predicts. **UQ-MTS asks whether a graph-free, transformer-based model can
produce accurate *and* well-calibrated joint forecast distributions for general multivariate time series**, and
evaluates the joint part directly (Energy Score, multivariate NLL, predicted vs. actual error correlation).

## 2. Repository structure

```
uq-mts/
├── README.md                    this file
├── requirements.txt             Python dependencies
├── reproduce.sh                 runs everything (tests -> EDA -> experiments -> tables/figures)
├── LICENSE, CITATION.cff
├── data/
│   ├── README.md                sources, licences, checksums, column meanings, known quirks
│   └── raw/                     ETTh2.csv, exchange_rate.csv, national_illness.csv (unmodified)
├── uqmts/                       the Python package
│   ├── config.py                paths, dataset metadata (incl. SHA-256), seeds
│   ├── data.py                  loading, checksum check, chronological splits, z-scoring, sliding windows
│   ├── models.py                UQ-MTS, its 2 ablation variants, DLinear, GPVar, last-value normalisation
│   ├── train.py                 seeding/determinism, training with early stopping, VAR baseline
│   ├── metrics.py               MAE, RMSE, CRPS, PICP, MPIW, Energy Score, NLL
│   ├── eda.py                   exploratory-analysis tables and figures
│   └── plotting.py              shared figure style
├── scripts/
│   ├── run_eda.py               EDA + preprocessing report      -> results/eda/, figures/eda/
│   ├── run_experiments.py       trains and evaluates models      -> results/experiments/*.csv
│   ├── summarize_results.py     report tables and figures        -> results/RESULTS.md, results/tables/, figures/results/
│   ├── analyze_predictions.py   window-level NLL, correlation check, case studies -> results/PREDICTION_ANALYSIS.md
│   ├── draw_architecture.py     architecture diagram             -> figures/architecture/
│   └── make_paper_tables.py     LaTeX tables for the report      -> results/tables/paper_tables.tex
├── notebooks/
│   ├── 00_colab_reproduce.ipynb          run the whole pipeline on a free Colab GPU
│   ├── 01_exploratory_data_analysis.ipynb executed EDA with commentary
│   └── 02_results.ipynb                  results walkthrough (run after the experiments)
├── results/
│   ├── eda/                     EDA tables (CSV) and EDA_SUMMARY.md
│   ├── experiments/             one row per run (CSV), run configurations (JSON), saved predictions
│   ├── tables/                  report-ready tables (Markdown and LaTeX)
│   ├── RESULTS.md               all result tables in one file
│   └── PREDICTION_ANALYSIS.md   window-level analysis
├── figures/
│   ├── eda/  results/  architecture/      every figure as PNG (README, slides) and PDF (LaTeX)
└── tests/
    └── test_pipeline.py         17 checks: checksums, leakage, normalisation, metrics, model validity, VAR
```

### Which code performs which part of the project

| Part of the project | Code that performs it | Command |
|---|---|---|
| Exploratory data analysis | `uqmts/eda.py` (analyses), `scripts/run_eda.py` (runs them) | `python scripts/run_eda.py` |
| Preprocessing (checksum, split, z-score, windows) | `uqmts/data.py` (steps 1-5 are labelled in the code) | used automatically by every experiment |
| Last-value normalisation | `LastValueNorm` in `uqmts/models.py` | used automatically by every neural model |
| Proposed model UQ-MTS | `UQMTS` in `uqmts/models.py` | `--models UQ-MTS` |
| Baselines | VAR: `fit_var` in `uqmts/train.py`; DLinear, GPVar: `uqmts/models.py` | `--models VAR DLinear GPVar` |
| Ablation variants | `MODELS` registry in `uqmts/models.py` (section "ABLATION STUDY") | `--models "w/o Temporal Transformer" "w/o Variable Transformer"` |
| Training (seeds, early stopping) | `fit_neural`, `set_seed` in `uqmts/train.py` | - |
| Metrics | `uqmts/metrics.py` | - |
| Experiment 1: main comparison | `scripts/run_experiments.py` | `reproduce.sh` step 3 |
| Experiment 2: ablation study | `scripts/run_experiments.py` | `reproduce.sh` step 4 |
| Experiment 3: sensitivity analysis | `scripts/run_experiments.py --lookbacks ...` | `reproduce.sh` step 5 |
| Experiment 4: forecast horizon | `scripts/run_experiments.py --horizons ...` | `reproduce.sh` step 6 |
| Efficiency | recorded in every run (`params`, `train_s_per_epoch`, `infer_ms_per_window`) | - |
| Result tables and figures | `scripts/summarize_results.py` (Tables 1-8 labelled in the code) | `reproduce.sh` step 7 |
| Window-level analysis, case studies | `scripts/analyze_predictions.py` | `reproduce.sh` step 8 |
| Architecture diagram | `scripts/draw_architecture.py` | `python scripts/draw_architecture.py` |
| Paper-style LaTeX tables for the report | `scripts/make_paper_tables.py` | `reproduce.sh` step 9 |

## 3. Datasets

Three standard public benchmarks, used exactly as distributed with the
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) (the versions used by Autoformer, DLinear,
PatchTST and ProbTS). Full provenance, column meanings and known quirks are in [`data/README.md`](data/README.md).

| Dataset | Domain | Variables | Length | Frequency | Split (train/val/test) | Lookback L | Source |
|---|---|---|---|---|---|---|---|
| ETTh2 | Energy (electricity transformer) | 7 | 17,420 (14,400 used) | hourly | 12 / 4 / 4 months | 96 | Zhou et al., *Informer*, AAAI 2021 |
| Exchange Rate | Finance (8 currencies vs. USD) | 8 | 7,588 | business days | 70 / 10 / 20 % | 96 | Lai et al., *LSTNet*, SIGIR 2018 |
| ILI | Public health (US influenza-like illness) | 7 | 966 | weekly | 70 / 10 / 20 % | 24 | CDC ILINet via Wu et al., *Autoformer*, NeurIPS 2021 |

Two things to know: the `date` columns of Exchange and ILI are placeholder indices (no model uses dates), and
the ILI rows are the CDC weeks 2002-W40 to 2021-W13, so its test period contains the 2017-18 season and the
COVID-19 period.

## 4. Installation

Python 3.10 or newer. A GPU is optional (it makes the full run about 3-5x faster).

```bash
git clone https://github.com/ChamakSaha/uq-mts.git
cd uq-mts
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py                        # data -> data/raw/ (checksums checked)
python -m pytest -q tests                              # 17 passed, ~30 s
```

**Google Colab:** open `notebooks/00_colab_reproduce.ipynb`, choose a GPU runtime and run all cells.

## 5. Quick start

```bash
python scripts/run_eda.py                              # EDA tables + figures, ~1 min
python scripts/run_experiments.py --datasets ILI --models VAR UQ-MTS --seeds 0 \
       --out results/experiments/quick.csv             # one small experiment, ~2 min on a CPU
python scripts/draw_architecture.py                    # architecture diagram
```

`run_experiments.py --help` lists every option (datasets, models, seeds, lookbacks, horizons, epochs, device).

## 6. Reproducing every result

```bash
bash reproduce.sh
```

| Step | Command (inside `reproduce.sh`) | Output |
|---|---|---|
| 0 | `pytest -q tests` | 17 correctness checks |
| 1 | `scripts/run_eda.py` | `results/eda/`, `figures/eda/` |
| 2 | `scripts/draw_architecture.py` | `figures/architecture/` |
| 3 | main comparison, 4 models x 3 datasets x 3 seeds | `results/experiments/main.csv` + `preds/` |
| 4 | ablation: w/o Temporal Transformer, w/o Variable Transformer | `results/experiments/ablation.csv` |
| 5 | lookback sensitivity | `results/experiments/sensitivity.csv` |
| 6 | longer horizons (H = 6, 24 steps; ILI: 4, 12 weeks) | `results/experiments/horizon.csv` |
| 7 | `scripts/summarize_results.py` | `results/RESULTS.md`, `results/tables/`, `figures/results/` |
| 8 | `scripts/analyze_predictions.py` | `results/PREDICTION_ANALYSIS.md`, case-study and correlation figures |

**Runtime.** Steps 3-6 train 117 models (30 main, 18 ablation, 27 sensitivity, 42 horizon). A GPU is strongly
recommended: the LSTM baseline (GPVar) and the Transformer models are slow on a CPU. Each step writes its own CSV, so steps can be run separately (as in the Colab notebook).

## 7. Methodology

### 7.1 Preprocessing (identical for every model)

| Step | What | Why |
|---|---|---|
| Integrity check | SHA-256 of every file against `uqmts/config.py` | exact reproducibility |
| Drop the date column | keep numeric variables only | no model uses calendar features; Exchange/ILI dates are placeholders |
| Chronological split | ETTh2 12/4/4 months; others 70/10/20 %; no shuffling | standard benchmark protocol; no look-ahead |
| z-score | per variable, with the **training** mean and SD | common scale; metrics are reported on this scale |
| Sliding windows | input = last L steps, target = value H steps later | validation/test windows start L rows early, so no target is ever seen during training |
| Last-value normalisation | inside every neural model: subtract each variable's last observed value, add it back to the forecast mean | removes the large level shifts between training and test found in the EDA |

No imputation, outlier removal or feature engineering is applied: the files have no missing values, the
extreme values are real events that an uncertainty model must cope with, and the models learn their own
features from the raw window (see `notebooks/01_exploratory_data_analysis.ipynb`, Section 7).

### 7.2 UQ-MTS

| Block | Implementation (`uqmts/models.py`) |
|---|---|
| Temporal Transformer | each variable's window is cut into 12 patches; linear patch embedding + learned positions; 2 pre-norm encoder layers (4 heads, d = 32), shared by all variables (PatchTST-style) -> E_t (M x d) |
| Variable Transformer | each variable's whole window is one token (linear L -> d) + a learned variable embedding; 2 encoder layers attend across variables (iTransformer-style) -> E_v (M x d) |
| Fusion | element-wise product E = E_t ⊙ E_v |
| Mean head | shared MLP per variable (d -> 64 -> 1) |
| Covariance head | MLP on flatten(E) (M·d -> 64 -> M(M+1)/2) fills a lower-triangular L with a softplus diagonal; Σ = LLᵀ + σ²_min I, with σ_min = 0.03 for every probabilistic model; always symmetric positive definite |
| Loss | multivariate Gaussian negative log-likelihood −log N(y; μ, Σ) |

### 7.3 Baselines and ablations

| Model | Uncertainty | Notes |
|---|---|---|
| VAR | full Σ (residual covariance) | statsmodels, lag order by AIC (≤ L/2), fitted on the training split |
| DLinear | none (point) | Zeng et al. 2023, trained with MSE |
| GPVar | low-rank (rank 2) + diagonal Σ | shared LSTM over each variable; Gaussian-copula transform omitted because data are z-scored (re-implementation) |
| **UQ-MTS** | full Σ | Section 7.2 |

GPVar is re-implemented as a direct one-step forecaster so that every model solves the same task with the same
data pipeline and training protocol; it is not the original GluonTS implementation. The baselines cover the three
kinds of output: point forecasts (DLinear), a fixed full covariance (VAR) and a learned low-rank covariance (GPVar).

The ablation removes one Transformer branch at a time: **w/o Temporal Transformer** (no attention over time inside
each variable) and **w/o Variable Transformer** (no attention across variables). Everything else is unchanged.

### 7.4 Training protocol (all neural models)

Adam (lr 1e-3), batch 64, at most 50 epochs, early stopping on the validation loss (patience 5, best weights
restored), gradient clipping at 5, seeds 0/1/2. Hyper-parameters were fixed in advance and not tuned on the test set.

### 7.5 Metrics (computed on the z-scored test set)

| Metric | Level | Meaning | Better |
|---|---|---|---|
| MAE, RMSE | point | error of the mean forecast | lower |
| CRPS | per variable | accuracy of each variable's predictive distribution (closed form for a Gaussian) | lower |
| PICP | per variable | % of true values inside the 95 % interval | closer to 95 |
| MPIW | per variable | average width of the 95 % interval | lower, at the right coverage |
| Energy Score (ES) | **joint** | multivariate generalisation of CRPS (100 samples, fixed seed) | lower |
| NLL | **joint** | multivariate Gaussian negative log-likelihood; very sensitive to over-confident Σ | lower |

### 7.6 Experiments

| Experiment | Question | Design |
|---|---|---|
| Main comparison | Is UQ-MTS more accurate and better calibrated than existing methods? | 4 models x 3 datasets x 3 seeds, H = 1 |
| Ablation | Do both Transformer branches help? | full UQ-MTS vs. w/o Temporal Transformer vs. w/o Variable Transformer |
| Sensitivity | Does the result depend on a lucky lookback? | L ∈ {24, 48, 96, 192} (ILI: {12, 24, 36, 52}) |
| Horizon | Does it hold further ahead? | H ∈ {1, 6, 24} (ILI: {1, 4, 12}) for VAR, GPVar, UQ-MTS |
| Efficiency | What does it cost? | parameters, training time per epoch, inference time per window |
| Window-level analysis | Where does it fail, and are the predicted correlations right? | per-window NLL, predicted vs. actual error correlation, case studies |

## 8. Exploratory data analysis: key findings

Full analysis: [`notebooks/01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb) and
[`results/eda/EDA_SUMMARY.md`](results/eda/EDA_SUMMARY.md).

| | ETTh2 | Exchange | ILI |
|---|---|---|---|
| Missing values | 0 | 0 | 0 |
| Behaviour | persistent, 24-hour cycle in oil temperature | random walk (lag-1 autocorrelation ≥ 0.997) | yearly epidemic peaks, heavy tails |
| Stationary levels (ADF, 5 %) | 6 of 7 variables | 1 of 8 | 5 of 7 |
| Mean \|correlation\| of one-step changes | 0.28 | 0.32 | 0.50 |
| Strongest correlated changes | HULL-MULL 0.90 | AUD-NZD 0.80 | % weighted - % unweighted ILI 0.94 |
| Test-period shift (training SDs) | HULL -2.6, MULL -2.9 | CHF +2.9, SGD +2.4, NZD +1.7 | ILI total +2.0 (max +11.3) |
| Change SD / level SD | 0.24 | 0.045 | 0.23 |
| Notable | plateaus: HULL = 0 in 22 % of hours, LULL = 0 in 33 % | CNY managed rate (flat stretches, jumps) | test = Jul 2017 - Mar 2021 (2017-18 season, COVID-19) |

<p align="center">
<img src="figures/eda/ETTh2_correlation.png" width="49%">
<img src="figures/eda/Exchange_rolling_correlation.png" width="49%">
<img src="figures/eda/ILI_seasonal_peaks.png" width="70%">
</p>

What this means for the modelling:

1. **One-step changes are correlated across variables in every dataset**, so forecast errors will be correlated:
   a full covariance Σ is warranted, not only per-variable variances.
2. **The dependence changes over time** (AUD-CAD: full-period r = 0.91, yearly rolling r from -0.8 to +0.99), so Σ
   should be predicted from each input window rather than fixed by a graph.
3. **Large level shifts between training and test** in all three datasets motivate last-value normalisation.
4. **Non-Gaussian features** (ETTh2 plateaus, ILI heavy tails) mean Gaussian forecasts will be miscalibrated in
   some periods, so calibration (PICP) and failure cases are reported, not only averages.
5. **ILI's test period is unusually severe**, so the largest errors are expected there for every model.

## 9. Results

The results are produced by running the pipeline (Section 6), for example in Colab with
`notebooks/00_colab_reproduce.ipynb`. After the run you will find:

| What | Where |
|---|---|
| All result tables in one file (main comparison, win counts, efficiency, ablation, sensitivity, horizons) | `results/RESULTS.md` |
| The same tables, one file each, as Markdown and LaTeX (for the report) | `results/tables/*.md`, `*.tex` |
| Sensitivity and horizon figures | `figures/results/sensitivity.png`, `figures/results/horizon.png` |
| Per-window NLL breakdown, predicted vs. actual error correlation | `results/PREDICTION_ANALYSIS.md`, `results/tables/nll_breakdown.csv`, `correlation_check.csv` |
| Case studies (typical period and failure case) and correlation heat maps | `figures/results/case_study_*.png`, `correlation_check_*.png` |
| Paper-style LaTeX tables (dataset statistics, main, ablation, sensitivity, horizon, window-level, efficiency) | `results/tables/paper_tables.tex` (`\input` it; needs `booktabs`, `multirow`) |
| Raw per-run results and the exact run configuration | `results/experiments/*.csv`, `*_config.json` |
| Walkthrough of all results | `notebooks/02_results.ipynb` (run it after the experiments) |

How to read the tables: mean ± std over seeds 0, 1, 2; best value in **bold**, second best underlined; PICP is
ranked by its distance to 95 %; MPIW is shown but not ranked; the last column of the main table compares UQ-MTS
with the best baseline for that metric.


## 10. Reproducibility guidelines

* **Seeds.** Every neural model is trained with seeds 0, 1 and 2; tables report mean ± std. `uqmts.train.set_seed`
  fixes Python, NumPy and PyTorch seeds, the mini-batch order (a seeded `torch.Generator`), and enables
  deterministic cuDNN/cuBLAS kernels (`CUBLAS_WORKSPACE_CONFIG` is set before PyTorch is imported). Energy Score
  samples use a fixed seed too. VAR is deterministic.
* **Data integrity.** The SHA-256 of every data file is pinned in `uqmts/config.py`; the code warns if a file
  differs, and `pytest` fails.
* **Recorded environment.** Each results CSV has a `*_config.json` with the exact command-line arguments, library
  versions, device and thread count; each row records the device and PyTorch version.
* **What "reproducible" means here.** Same data + code + library versions + hardware -> identical numbers.
  Different hardware (CPU vs. GPU, two GPU models) or library versions can change floating-point results
  slightly (typically the third decimal) and can change the epoch at which early stopping fires; conclusions
  should not change. Report the environment recorded in `results/experiments/main_config.json` together with
  your numbers.
* **No tuning on the test set.** All hyper-parameters were fixed in advance (standard lookbacks from prior work,
  one shared training protocol); early stopping and model selection use the validation split only.
* **Runs computed once and reused.** The full UQ-MTS rows of the ablation table, the default lookback of the
  sensitivity analysis and the H = 1 column of the horizon table are taken from `main.csv` (they are the same
  runs with the same seeds), which saves about a quarter of the compute.

## 11. Extending the work

* **A new dataset:** put the CSV in `data/raw/`, add an entry to `DATASETS` in `uqmts/config.py` (file, checksum,
  lookback, frequency, ...) and, if it is not a 70/10/20 split, a rule in `uqmts.data.split_borders`.
  Every script picks it up automatically.
* **A new model:** implement a `torch.nn.Module` that maps a window `(B, M, L)` to
  `{"mu": (B, M), "scale_tril": (B, M, M) or None}` and register it in `MODELS` in `uqmts/models.py`.
  It is wrapped in last-value normalisation, trained, evaluated and tabulated like every other model.
* **A new metric:** add it to `uqmts.metrics.evaluate` and to `COLUMNS` in `scripts/run_experiments.py`.
* **Ideas for future work:** correlation shrinkage or a low-rank-plus-diagonal Σ for more robust likelihoods
  under distribution shift; multi-step joint forecasts (covariance across time as well as variables);
  conditional "what-if" forecasts from Σ; non-Gaussian (copula) marginals for heavy-tailed data such as ILI.

## 12. Citation, licence and acknowledgements

Code: MIT licence (see `LICENSE`); cite via `CITATION.cff`. The datasets belong to their original authors (see
`data/README.md`). Please cite: Zhou et al. (Informer, AAAI 2021) for ETTh2; Lai et al. (LSTNet, SIGIR 2018) for
Exchange Rate; the US CDC ILINet and Wu et al. (Autoformer, NeurIPS 2021) for ILI. Model components follow
PatchTST (Nie et al., ICLR 2023), iTransformer (Liu et al., ICLR 2024), DLinear/NLinear (Zeng et al., AAAI 2023)
and GPVar (Salinas et al., NeurIPS 2019); the evaluation follows Gneiting &
Raftery (JASA 2007) for proper scoring rules and the Energy Score.

This project was carried out for IDC4290/CIS5930 at Florida State University.
