# GeoTabShift

A leakage-controlled, country-held-out benchmark for tabular foundation models
under geographic and missingness distribution shift, built on
**A Census of the World's Local-Government Websites** (Zenodo record 21765576, version 1.2.1).

## What this repository contains

| Path | Contents |
|---|---|
| `metadata/` | frozen dataset version, schema audit, leakage report, single-feature screen, missingness report, feature roles, country folds, quality filters |
| `configs/` | frozen `X_core` / `X_context` feature sets, split definition, shift weights |
| `src/` | the pipeline, one script per CRISP-DM stage |
| `results/` | per-country predictions, metric tables, statistical tests |
| `figures/` | paper figures |
| `RESULTS_REPORT.md` | the generated results report |
| `paper/GeoTabShift_CRISPDM_Report.pdf` | **the single consolidated report, organised by the six CRISP-DM phases** |
| `paper/*.pdf` | typeset manuscript, results report and leakage certificate |

## Dataset

The census is **not** redistributed here. Download it from
<https://zenodo.org/records/21765576> into `data/raw/`:

```
local_web_census_merged.parquet   sha256 497f6614e89ec9c155f7ec15a27e0e26...
quality_matrix.json
CODEBOOK.docx  USAGE_CAVEATS.docx  DEPOSIT_COLUMNS.docx  manifest.sha256.json
```

The census is released under the Open Database License; unit geometry and a large
share of the URLs derive from OpenStreetMap, so the ODbL attribution and
share-alike terms bind derived work.

## Reproducing

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cd src

# --- Phase A/B: understand the data, then control leakage before modelling ---
python step01_data_audit.py           # freeze version, de-duplicate, schema audit
python step02_leakage_audit.py        # leakage checks A-D + missingness leakage
python step03_adjudicate.py           # rules V/S/R; freeze X_core and X_context
python step04_splits.py               # country folds, quality subsets, IID split
python step05_leakage_sanity.py       # leaky vs leakage-safe
python step05b_core_diagnostic.py     # decompose the leakage-safe IID score

# --- Phase C/D: baselines, then establish that geographic shift bites ---
python step06_baseline_screen.py      # conventional-classifier screen
python step07_iid_ood.py              # IID + country-held-out (run FT separately:
                                      #   --models FT-Transformer, own process)
python step19_region_ood.py           # region-held-out ladder
python step16_matched_eval.py         # classical baselines on the TFM eval rows

# --- Phase E/F: foundation models and shift characterisation ---
python step08_shift.py                # country profiles, distances, clusters
python step09_tfm_context.py --track budget    # equal-context comparison
python step18_compute.py --part classical      # compute table (two processes:
python step18_compute.py --part tfm            #   torch and LightGBM OpenMP clash)

# --- Phase G/H: adaptation and context selection ---
python step09c_tune_sacr.py           # SACR stage 1: tune R, lambda on val folds
python step09d_sacr_stage2.py         # stage 2: tune diversity/class-balance,
                                      #   then evaluate the frozen configuration
python step09_tfm_context.py --track retrieval # baselines + SACR ablations
python step09b_sacr_inductive.py      # SACR-I vs SACR-T
python step10_fewshot.py              # K-shot adaptation (K <= 128)
# large-K regime: a 512-row support set needs a 2,000-row evaluation subsample
python step10_fewshot.py --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 512 --out fewshot_k512
python step10_fewshot.py --n-countries 8 --min-country-rows 3000 --eval-cap 2000 --ks 8,32,128 --out fewshot_k512ref
python step10b_fix_calibration.py     # slope-constrained Platt recalibration

# --- Phase I/J/K/L: robustness, statistics, interpretation ---
python step11_missingness.py          # MCAR and country-shaped masking
python step12_quality.py              # label-quality robustness
python step13_stats.py                # bootstrap, paired tests, shift regressions
python step23_retrieval_stats.py      # paired tests for context strategies
python step14_interpretation.py       # IID vs OOD importance, error analysis

# --- Outputs ---
python step15_figures.py              # figures and the main tables
python step17_report.py               # RESULTS_REPORT.md, README, requirements
python step20_paper.py                # paper/geotabshift_draft.md
python step22_leakage_certificate.py  # LEAKAGE_AUDIT.md
python step21_coverage.py             # PLAN_COVERAGE.md
python step25_crispdm_report.py       # the consolidated CRISP-DM report
python step24_pdf.py                  # typeset PDFs (pandoc + xelatex)
```

Two ordering constraints are load-bearing. `step03` must run before any model is
fitted, because it is what freezes the feature sets. `step09c`/`step09d` must run
before the retrieval track, because they select SACR's hyper-parameters on
validation-fold countries and the test folds must stay unseen.

FT-Transformer and the gradient-boosting libraries each load their own OpenMP
runtime; running them in one process deadlocks on this platform, so `step07`
is invoked once per model family and `step18` is split into two parts.

## Key design decisions

1. **De-duplication before anything keyed on country.** The deposit contains
   15,916 non-primary duplicate rows whose `country_iso3`
   is the country of the map extract rather than of the unit. All work uses
   `relation_primary == 1` (739,775 rows, 185 countries).

2. **Leakage control precedes modelling.** Every column whose source layer is
   populated only for units that already carry a URL is removed. A naive model
   that keeps them reaches AUROC 1.0000.

3. **Three adjudication rules** decide the borderline survivors: near-zero
   information (rule V), country-constancy (rule S, a domain proxy), and residual
   within-(country, tier) missingness leakage (rule R).

4. **Countries are the evaluation units.** Metrics are macro-averaged over
   countries and confidence intervals bootstrap countries, not rows.

## Limitations

- The target is *observed* official web presence, not ground truth. Country-level
  label precision varies from 59% to 99% in the deposit's own audit; the
  `Quality80` / `Quality90` subsets test sensitivity to this.
- Geographic domain is one kind of shift; temporal and vendor shift are not tested.
- Compute comparisons are hardware-specific
  (arm, MPS, no CUDA).
- FT-Transformer is trained on a 200,000-row stratified subsample and the
  foundation-model track scores a seeded per-country subsample; `step16` provides
  matched-row classical baselines for a like-for-like comparison.

## Ethics

Low observed web presence does not imply poor governance. All associations here
are observational; nothing in this repository supports a causal or normative
ranking of municipalities or countries.
