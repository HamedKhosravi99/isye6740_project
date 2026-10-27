# ISYE 6740 — Project repository

> ## ⚠️ The project has pivoted to weather data
>
> **Current direction: ERA5 hourly weather for all 159 Georgia counties, 2020–2022**
> (Catherine Wang, Oct 2026). See [`ER5_data/`](ER5_data/) — data, collection and EDA
> notebooks, and [`ER5_data/DATA_CHECK.md`](ER5_data/DATA_CHECK.md) for an independent
> verification of the upload. Proposed topic:
> [`valentine_weather_proposed_project_topic.md`](valentine_weather_proposed_project_topic.md).
>
> **`git-lfs` is required** — the `.nc` files are LFS-tracked and a plain clone will not
> fetch them:
> ```bash
> brew install git-lfs && git lfs install && git lfs pull
> ```
>
> Everything below documents **GeoTabShift**, the earlier phase of this project
> (tabular foundation models on a local-government web census). It is complete and
> self-contained in [`geotabshift/`](geotabshift/); kept for reference and because the
> methodology — leakage auditing, held-out-domain evaluation, country-level statistics —
> carries over directly to the weather work.

---

## GeoTabShift (earlier phase — complete)

**Stress-testing tabular foundation models under geographic, missingness and domain shift.**

A leakage-controlled, country-held-out benchmark built on
*A Census of the World's Local-Government Websites*
([Zenodo 21765576](https://zenodo.org/records/21765576), v1.2.1),
following the **CRISP-DM** methodology end to end.

> **Start here:** [`geotabshift/paper/GeoTabShift_CRISPDM_Report.pdf`](geotabshift/paper/GeoTabShift_CRISPDM_Report.pdf)
> — the single 24-page report, organised by the six CRISP-DM phases.

---

## 🔧 Housekeeping

A few small things that make this much easier for everyone — nothing strict, just
habits worth keeping.

**If you change something or run an analysis, it would be really helpful if you could
mention it, so nobody has to dig through the git log to work out what happened.**

1. **A short `what_yourname_did.md`** at the repo root would be lovely — just a few
   bullets: what you changed, what you ran, what you found.
   [`what_hamed_did.md`](what_hamed_did.md) shows the kind of thing.
2. **Adding to it as you go** is easier than writing it all up at the end. One line
   per session is plenty.
3. **Please do give everyone a heads-up** if you touch something the rest of the repo
   depends on — especially `configs/features.json` (the frozen feature sets), the
   country folds, or anything in `metadata/`. Every result downstream is built on
   those, so a quiet change there quietly invalidates a lot.
4. **If you change results, it'd be great to regenerate the report** so the PDFs still
   match the CSVs:
   ```bash
   cd geotabshift/src && python step15_figures.py && python step25_crispdm_report.py && python step24_pdf.py
   ```
5. **Please don't commit the raw census** — it's ODbL with OpenStreetMap share-alike,
   so we link to it rather than redistribute. `.gitignore` already handles this.

Thanks — it makes picking the project back up weeks later far less painful.

---

## Where things are (short version)

| I want… | Go to |
|---|---|
| **The report** | [`geotabshift/paper/GeoTabShift_CRISPDM_Report.pdf`](geotabshift/paper/GeoTabShift_CRISPDM_Report.pdf) — 24pp, all six CRISP-DM phases |
| The paper-style write-up | [`geotabshift/paper/geotabshift_draft.pdf`](geotabshift/paper/geotabshift_draft.pdf) |
| "Is there leakage left?" | [`geotabshift/LEAKAGE_AUDIT.md`](geotabshift/LEAKAGE_AUDIT.md) |
| Who did what | `what_*_did.md` at the repo root |
| The numbers | `geotabshift/results/*.csv` — start with `TABLE_main.csv` |
| The figures | `geotabshift/figures/` |
| A tour of the data | [`geotabshift/notebooks/01_data_exploration.ipynb`](geotabshift/notebooks/01_data_exploration.ipynb) — renders on GitHub, outputs included |
| The code | `geotabshift/src/` — run order in `geotabshift/run_all.sh` |
| What the plan asked for vs. what exists | [`geotabshift/PLAN_COVERAGE.md`](geotabshift/PLAN_COVERAGE.md) |

Full directory tree is [further down](#layout).

---

## Working on this (no dataset or GPU needed)

You've been added as a collaborator, so **don't fork** — just clone and push.

```bash
git clone https://github.com/HamedKhosravi99/isye6740_project.git
cd isye6740_project/geotabshift
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-light.txt      # 6 packages, ~25 s
python analysis_starter.py
```

You should see the headline table, then `macro-country AUROC : 0.8572` and
`worst country : 0.2096 (CMR)`. If you do, you're set up.

**New to the project?** Start with
[`notebooks/01_data_exploration.ipynb`](geotabshift/notebooks/01_data_exploration.ipynb). It is
committed with all outputs and figures, so it reads on GitHub without running anything — the shape
of the data, the duplicate-row trap, the bimodal coverage that *is* the leakage problem, and how
prevalence varies by country and administrative tier. Re-running it needs the census (below);
reading it does not.

This works because **every result is committed**: 2,056 per-country prediction files
(`country_iso3, y, p`) plus 59 metric tables. You can compute new metrics, run new
statistical tests and draw new figures without the 63 MB census, a GPU, or any of the
model libraries — `requirements-light.txt` deliberately excludes torch, LightGBM,
CatBoost and TabPFN. `analysis_starter.py` shows how to load everything and ends with
a list of things worth trying.

*(Verified from a clean clone and empty virtualenv: 23 s to install, starter runs
without error.)*

Push straight to `main` for small changes, or use a branch + PR if several people
are editing the same files:

```bash
git checkout -b yourname-topic && git push -u origin yourname-topic
```

**Only if you need to re-run the pipeline** (new models, changed features) do you
need the census and the full environment — see [Getting the data](#getting-the-data)
and [Running it](#running-it).

---

## The question

Tabular foundation models are almost always evaluated on IID splits, which says
little about deployment into a domain absent from training. Here the **country is
an explicit deployment domain**: 739,775 administrative units across
185 countries, held out whole.

## Headline results (14-feature leakage-controlled set)

| Model | IID | Country-OOD | Δ | OOD ECE | Worst country |
|---|---|---|---|---|---|
| LightGBM | 0.940 | 0.857 | -0.083 | 0.165 | 0.540 |
| CatBoost | 0.928 | 0.854 | -0.075 | 0.173 | 0.523 |
| FT-Transformer | 0.917 | 0.857 | -0.059 | 0.189 | 0.514 |
| LogisticRegression | 0.866 | 0.850 | -0.016 | 0.157 | 0.548 |

*Macro-averaged over countries; countries, not rows, are the bootstrap unit.*

1. **The dataset is a leakage trap.** 88 of 129 columns exist only
   because a website was already found. Keeping them gives **AUROC 1.0000**.
2. **A high leakage-safe IID score is still not a good benchmark.** The controlled
   set reaches 0.9853 IID — but a bare (country × tier) lookup supplies 0.9686 of it.
3. **Model ranking collapses under shift.** A 0.074
   IID spread becomes 0.007 out-of-domain.
   No pairwise difference survives Holm correction.
4. **Calibration fails before discrimination**, and *missingness* distance predicts
   it (ρ 0.24–0.31, p<0.05 all models) where overall domain distance does not.
5. **Shift-aware retrieval fails.** Our proposed method (SACR) is significantly
   *worse* than a stratified random context (Holm p = 0.011), replicated on TabDPT.
6. **Foundation models win on scarce target labels only** — far ahead at K=8,
   behind boosting when a large source pool is available.
7. **Calibration is repairable with 8 labels**, ranking provably unchanged
   (identical AUROC in 195/195 paired fits).

---

## Layout

```
isye6740_project/
├── geotabshift_crispdm_research_plan.md    the original research plan this executes
├── what_hamed_did.md                       author contribution note
└── geotabshift/
    ├── run_all.sh                  full pipeline in dependency order
    ├── requirements.txt            84 pinned packages
    │
    ├── paper/
    │   ├── GeoTabShift_CRISPDM_Report.pdf   ★ the consolidated report (24pp)
    │   ├── geotabshift_draft.pdf            paper-style manuscript (13pp)
    │   ├── RESULTS_REPORT.pdf               all result tables (7pp)
    │   └── LEAKAGE_AUDIT.pdf                leakage certificate (3pp)
    │
    ├── LEAKAGE_AUDIT.md            per-feature certificate: does any leakage remain?
    ├── RESULTS_REPORT.md           every table, generated from results/
    ├── PLAN_COVERAGE.md            maps each numbered plan step to its artefact
    ├── README.md                   pipeline-level readme
    │
    ├── configs/
    │   ├── features.json           frozen X_core / X_context  ← the modelling gate
    │   ├── splits.json             fold definition
    │   └── sacr.json               SACR hyper-parameters, selected on val folds only
    │
    ├── metadata/                   the audit trail
    │   ├── dataset_version.json    frozen version + verified SHA-256
    │   ├── schema_audit.csv        dtype, missingness, cardinality per column
    │   ├── feature_roles.csv       role + reason for all 129 columns
    │   ├── leakage_report.csv      checks B/C/D per column
    │   ├── single_feature_screen.csv
    │   ├── missingness_report.csv  check E: missingness-only predictive power
    │   ├── adjudication_diagnostics.csv   rules V/S/R outcome per feature
    │   ├── country_folds.csv       the 5 country folds
    │   ├── country_regions.csv     geographic macro-regions
    │   └── quality_filters.csv     label-quality subsets
    │
    ├── src/                        one script per CRISP-DM stage (see run_all.sh)
    │   ├── common.py               loading, typing, missing-value semantics
    │   ├── feature_semantics.py    leakage check A: provenance classification
    │   ├── features.py             derived pre-outcome features
    │   ├── modeling.py             matrices, metrics, macro-country aggregation
    │   ├── runners.py              model runners
    │   ├── ft_transformer.py       FT-Transformer wrapper
    │   ├── tfm.py                  foundation models + context selection + SACR
    │   ├── tfm_data.py             shared views for the in-context track
    │   └── step01..step25          the pipeline
    │
    ├── results/
    │   ├── TABLE_main.csv          the headline table
    │   ├── *.csv                   59 metric tables
    │   ├── preds/                  per-country predictions, IID + country-OOD
    │   ├── preds_tfm/              foundation-model predictions
    │   ├── preds_matched/          classical models on the identical eval rows
    │   └── preds_region/           region-held-out predictions
    │
    ├── notebooks/
    │   └── 01_data_exploration.ipynb   EDA, executed with outputs (needs the census to re-run)
    ├── figures/                    12 figures (PNG + PDF)
    └── data/raw/                   ← the census goes here (not redistributed)
```

## Getting the data

The census is **not** in this repository. It is released under the Open Database
Licence; unit geometry and many URLs derive from OpenStreetMap, so ODbL
attribution and share-alike bind derived work.

```bash
mkdir -p geotabshift/data/raw && cd geotabshift/data/raw
for f in local_web_census_merged.parquet quality_matrix.json CODEBOOK.docx \
         USAGE_CAVEATS.docx DEPOSIT_COLUMNS.docx manifest.sha256.json; do
  curl -sLO "https://zenodo.org/records/21765576/files/$f?download=1"
done
```

`step01_data_audit.py` verifies the parquet's SHA-256 against the deposit's own
manifest and aborts on mismatch.

## Running it

```bash
cd geotabshift
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
./run_all.sh              # or ./run_all.sh --quick to skip the TFM tracks
```

Two ordering constraints are load-bearing:

* **`step03_adjudicate.py` must run before any model is fitted** — it is what
  freezes the feature sets. Nothing downstream is interpretable without it.
* **`step09c`/`step09d` must run before the retrieval track** — they select
  SACR's hyper-parameters on validation-fold countries, and test folds must stay
  unseen.

FT-Transformer and the gradient-boosting libraries each load their own OpenMP
runtime and deadlock if combined in one process, so `step07` is invoked once per
model family and `step18` is split in two.

## Notes on scope

* PDF generation needs `xelatex` on PATH (pandoc is vendored via `pypandoc-binary`).
* TabPFN is pinned to **2.2.1**; version 8.x requires an external account and API
  token to download weights.
* TabPFN cannot run a 32,000-row context on a 17 GB unified-memory host — it
  exhausts GPU memory. That cell in the compute table is a hardware limit, not a
  design choice, and is reported as such.

## Reproducibility

`PLAN_COVERAGE.md` maps every numbered step of the research plan to the file that
discharges it: **56/56 artefacts present**. All
figures, tables and both reports regenerate deterministically from `results/`.

## Ethics

Low observed web presence does not imply poor governance or low state capacity.
The same conditions that make a municipality hard to find online make it hard for
the instrument to see. Every association here is observational; none supports a
causal claim, and none should be used to rank municipalities or countries.
