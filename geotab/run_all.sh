#!/usr/bin/env bash
# Full pipeline, in dependency order.  Roughly 6-8 hours on an Apple M4 (MPS,
# no CUDA); the foundation-model tracks dominate.
#
#   ./run_all.sh            run everything
#   ./run_all.sh --quick    skip the expensive foundation-model tracks
set -euo pipefail
cd "$(dirname "$0")/src"
source ../.venv/bin/activate
QUICK=${1:-}
run() { echo; echo "### $* ###"; python -u "$@"; }

# --- Phase A/B -- understand the data, then control leakage before modelling --
run step01_data_audit.py
run step02_leakage_audit.py
run step03_adjudicate.py          # freezes configs/features.json -- the gate
run step04_splits.py
run step05_leakage_sanity.py
run step05b_core_diagnostic.py

# --- Phase C/D -- baselines, then establish that geographic shift bites -------
run step06_baseline_screen.py
# FT-Transformer runs in its own process: torch and the boosting libraries each
# load an OpenMP runtime and deadlock on the join barrier if combined.
run step07_iid_ood.py --models LogisticRegression,LightGBM,CatBoost --out iid_ood_classical
OMP_NUM_THREADS=1 python -u step07_iid_ood.py --models FT-Transformer --sets X_core --out iid_ood_ft
run step19_region_ood.py
run step16_matched_eval.py --fset X_core --eval-cap 400

# --- Phase F -- shift characterisation (needed by every retrieval experiment) -
run step08_shift.py

if [ "$QUICK" != "--quick" ]; then
  # --- Phase E -- foundation models under matched context budgets ------------
  run step09_tfm_context.py --track budget --models TabPFN --budgets 2000,8000,32000 --eval-cap 400 --folds 0,1,2 --out tfm_budget_tabpfn
  run step09_tfm_context.py --track budget --models TabICL --budgets 2000,8000,32000 --eval-cap 400 --folds 0,1,2 --out tfm_budget_tabicl

  # --- Phase H -- context selection.  Tuning first: it may only see val folds -
  run step09c_tune_sacr.py --model TabPFN --budget 2000 --folds 0,1 --eval-cap 200
  run step09d_sacr_stage2.py --model TabPFN --budget 2000 --tune-folds 0,1 --eval-cap 300
  run step09_tfm_context.py --track retrieval --models TabPFN,CtxLogReg --budgets 2000 --eval-cap 300 --out tfm_retrieval_tabpfn
  run step09_tfm_context.py --track retrieval --models TabDPT --budgets 2000 --eval-cap 300 --folds 0,1,2 --out tfm_retrieval_tabdpt
  run step09b_sacr_inductive.py --models TabPFN --budget 2000 --eval-cap 300

  # --- Phase G -- few-shot adaptation ---------------------------------------
  run step10_fewshot.py --models LightGBM,TabPFN --n-countries 15 --eval-cap 400
  # K=512 needs a 2,000-row evaluation subsample, so it runs on the largest
  # countries with its own matched reference and is reported separately.
  run step10_fewshot.py --models LightGBM,TabPFN --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 512 --out fewshot_k512
  run step10_fewshot.py --models LightGBM,TabPFN --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 8,32,128 --out fewshot_k512ref
  run step10b_fix_calibration.py

  run step18_compute.py --part classical
  run step18_compute.py --part tfm
fi

# --- Phase I/J/K/L -- robustness, statistics, interpretation ------------------
run step11_missingness.py --models LightGBM,CatBoost --folds 0,1,2 --out missingness_full
run step12_quality.py
run step13_stats.py
run step23_retrieval_stats.py
run step14_interpretation.py

# --- Outputs -----------------------------------------------------------------
run step15_figures.py
run step17_report.py
run step20_paper.py
run step22_leakage_certificate.py
run step25_crispdm_report.py
run step24_pdf.py                 # needs xelatex on PATH
run step21_coverage.py

echo; echo "### done -- see paper/, figures/, results/, PLAN_COVERAGE.md ###"
