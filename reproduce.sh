#!/usr/bin/env bash
# =====================================================================================================
# reproduce.sh - runs the WHOLE project, in order, and regenerates every table and figure.
# Run from the repository root:      bash reproduce.sh
# Fixed seeds (0, 1, 2). Same data + code + library versions + hardware -> identical numbers.
# A GPU is strongly recommended (the experiments train 117 models; slow on a CPU).
# In Google Colab, use notebooks/00_colab_reproduce.ipynb instead (same commands, one step per cell).
# =====================================================================================================
set -euo pipefail
cd "$(dirname "$0")"
RUN="python scripts/run_experiments.py"
EXP=results/experiments

# DATA - download the three benchmark files if they are missing (checksums checked)
echo "== DATA: download"
python scripts/download_data.py

# STEP 0 - TESTS: 17 correctness checks (data checksums, no leakage, metrics, model outputs, VAR). ~30 s
echo "== STEP 0: tests"
python -m pytest -q tests

# STEP 1 - EXPLORATORY DATA ANALYSIS + PREPROCESSING REPORT -> results/eda/, figures/eda/. ~1 min
echo "== STEP 1: exploratory data analysis"
python scripts/run_eda.py

# STEP 2 - ARCHITECTURE DIAGRAM -> figures/architecture/
echo "== STEP 2: architecture figure"
python scripts/draw_architecture.py

rm -rf "$EXP"; mkdir -p "$EXP"           # start the experiments from a clean folder

# STEP 3 - MAIN COMPARISON: UQ-MTS vs. 3 baselines (VAR, DLinear, GPVar),
#          3 datasets x 3 seeds, one-step forecasts. Also saves test predictions for the case studies.
echo "== STEP 3: main comparison (UQ-MTS vs. baselines)"
$RUN --models VAR DLinear GPVar UQ-MTS --save_preds --out $EXP/main.csv

# STEP 4 - ABLATION STUDY: full UQ-MTS vs. UQ-MTS without the Temporal Transformer and
#          UQ-MTS without the Variable Transformer. (The full UQ-MTS rows are reused from main.csv.)
echo "== STEP 4: ablation study"
$RUN --models "w/o Temporal Transformer" "w/o Variable Transformer" --out $EXP/ablation.csv

# STEP 5 - SENSITIVITY ANALYSIS: UQ-MTS with different lookback lengths L.
#          (The default L = 96 / 24 is reused from main.csv.)
echo "== STEP 5: sensitivity analysis (lookback L)"
$RUN --models UQ-MTS --datasets ETTh2 Exchange --lookbacks 24 48 192 --out $EXP/sensitivity.csv
$RUN --models UQ-MTS --datasets ILI --lookbacks 12 36 52 --out $EXP/sensitivity.csv

# STEP 6 - FORECAST HORIZON: forecast 6 and 24 steps ahead (ILI: 4 and 12 weeks).
#          (H = 1 is reused from main.csv.)
echo "== STEP 6: forecast-horizon experiment"
$RUN --models VAR GPVar UQ-MTS --datasets ETTh2 Exchange --horizons 6 24 --out $EXP/horizon.csv
$RUN --models VAR GPVar UQ-MTS --datasets ILI --horizons 4 12 --out $EXP/horizon.csv

# STEP 7 - RESULT TABLES AND FIGURES (main, win counts, efficiency, ablation, sensitivity, horizon)
#          -> results/RESULTS.md, results/tables/*.md|tex, figures/results/
echo "== STEP 7: tables and figures"
python scripts/summarize_results.py

# STEP 8 - WINDOW-LEVEL ANALYSIS: NLL breakdown, predicted vs. actual error correlation, case studies
#          -> results/PREDICTION_ANALYSIS.md, figures/results/
echo "== STEP 8: window-level analysis"
python scripts/analyze_predictions.py

# STEP 9 - PAPER-STYLE LATEX TABLES for the report (booktabs, captions, labels)
#          -> results/tables/paper_tables.tex (+ paper_tables_preview.pdf if pdflatex is installed)
echo "== STEP 9: paper-style LaTeX tables"
python scripts/make_paper_tables.py

echo "Done. See results/RESULTS.md, results/PREDICTION_ANALYSIS.md, results/tables/paper_tables.tex and figures/."
