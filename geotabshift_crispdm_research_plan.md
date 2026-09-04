# GeoTabShift Research Plan — CRISP-DM Methodology
## Stress-Testing Tabular Foundation Models Under Geographic, Missingness, and Domain Shift

---

# 0. Project Summary

## Working research question

> **Do modern tabular foundation models generalize across previously unseen countries, and can shift-aware context selection improve zero-shot and few-shot performance under geographic and missingness distribution shift?**

The project uses the global local-government web census as a real-world structured-data benchmark.

The project is **not** primarily about obtaining the highest accuracy for website prediction. The dataset is used as a realistic multi-domain test bed for:

- tabular foundation models,
- geographic out-of-distribution (OOD) generalization,
- missingness shift,
- few-shot adaptation,
- retrieval/context selection,
- model calibration,
- domain similarity,
- and robustness to label-quality differences.

The methodology follows **CRISP-DM**:

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment / Reproducibility

A major design principle is:

> **Leakage detection comes before serious model comparison.**

---

# 1. BUSINESS UNDERSTANDING

## 1.1 Real-world problem

The application target is:

```text
observed_official_web_presence
```

which indicates whether the census observed an official website for a local-government unit.

This can serve as a measurable proxy for differences in public-sector digital presence.

However, the primary ML contribution is broader:

> evaluating whether tabular models that perform well under IID conditions continue to work when deployed in previously unseen geographic domains.

---

## 1.2 Main scientific questions

### RQ1 — Leakage and shortcut sensitivity

> How much apparent predictive performance comes from target-derived or post-outcome variables?

### RQ2 — IID vs geographic OOD

> How much performance is lost when countries are held out completely?

### RQ3 — Model ranking stability

> Do tabular foundation models retain their advantage over strong tree-based methods under country-level OOD shift?

### RQ4 — Missingness shift

> Does country-specific missingness explain OOD degradation?

### RQ5 — Few-shot adaptation

> How efficiently can models adapt to a new country using only a small number of labeled target examples?

### RQ6 — Context selection

> Does shift-aware retrieval improve in-context prediction for tabular foundation models?

### RQ7 — Calibration

> Which models remain well calibrated when deployed in unseen countries?

### RQ8 — Label quality

> Are results robust to restricting the benchmark to countries with stronger audited website-label quality?

---

## 1.3 Primary contribution target

The intended contribution is approximately:

> **A leakage-controlled, country-held-out benchmark for tabular foundation models under real geographic and missingness shift, together with zero-shot/few-shot adaptation experiments and a shift-aware context-retrieval method.**

Possible method name:

**SACR — Shift-Aware Context Retrieval**

---

## 1.4 Success criteria

A successful paper does **not** require SACR to beat everything.

Any of the following can be a meaningful result:

- TFMs win IID but lose under OOD.
- Model ranking changes substantially under country-held-out evaluation.
- Missingness shift explains performance collapse.
- TFMs adapt faster than boosting with 8–32 target labels.
- TFMs remain discriminatively strong but become overconfident OOD.
- SACR improves zero-shot or few-shot prediction.
- Domain-aware retrieval only helps under severe shift.
- Label-quality filtering changes model ranking.
- Classical boosting remains stronger than TFMs on large-scale OOD data.

Negative findings are acceptable if the evaluation is rigorous.

---

# 2. DATA UNDERSTANDING

## 2.1 Dataset

Dataset:

**A Census of the World's Local-Government Websites**

Zenodo:

```text
https://zenodo.org/records/21765576
```

Use a single frozen dataset version for all experiments.

---

## 2.2 Main file

Use:

```text
local_web_census_merged.parquet
```

This is the main modeling table.

Load with:

```python
import pandas as pd

df = pd.read_parquet("local_web_census_merged.parquet")

print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
```

---

## 2.3 Other files required

Download:

```text
CODEBOOK.docx
USAGE_CAVEATS.docx
quality_matrix.json
```

Optional:

```text
croissant.json
manifest.sha256.json
local_web_census_merged.csv.gz
```

Do not use the country ZIP as the main modeling source unless specifically required.

---

## 2.4 Freeze dataset metadata

Store:

```text
dataset name
Zenodo DOI
version
download date
Parquet checksum
row count
column count
```

Example:

```yaml
dataset:
  name: "A Census of the World's Local-Government Websites"
  version: "1.2.1"
  file: "local_web_census_merged.parquet"
  sha256: "..."
```

---

## 2.5 Initial schema audit

Create:

```python
schema = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "missing_count": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
    "n_unique": df.nunique(dropna=False)
})

schema.to_csv("schema_audit.csv")
```

The schema audit should include:

| Column | Type | Missing % | Unique | Definition | Initial Role |
|---|---|---:|---:|---|---|
| feature | numeric | ... | ... | ... | REVIEW |

---

# 3. DATA PREPARATION

# 3.1 Filter duplicated geographic representations first

Inspect:

```python
print(df["relation_primary"].value_counts(dropna=False))
print(df["relation_duplicated"].value_counts(dropna=False))
```

Then retain primary records using the actual encoding found in the dataset.

Conceptually:

```python
df = df[df["relation_primary"] == True].copy()
```

This happens **before any train/test split**.

---

# 3.2 Construct the target

Target:

```text
observed_official_web_presence
```

Identify the exact official-website field(s) from the codebook.

Then:

```python
website_cols = [
    # exact field names from CODEBOOK.docx
]

df["observed_official_web_presence"] = (
    df[website_cols]
    .notna()
    .any(axis=1)
    .astype("int8")
)
```

Do not call it simply `has_website` in the paper.

The target describes what was **observed by the dataset construction process**, not perfect ground-truth existence.

---

# 3.3 Mandatory leakage audit BEFORE modeling

This is the most important preparation stage.

Do **not** immediately train XGBoost, TabPFN, or any other high-capacity model.

First create a leakage report for every column.

The leakage audit should use **four complementary checks**:

1. semantic/provenance inspection,
2. direct target association,
3. single-feature predictive power,
4. identifier/cardinality inspection.

A feature is removed as confirmed leakage only after considering these together.

---

# 3.4 Leakage Check A — Semantic / Provenance Leakage

Manually classify every feature using the codebook.

Automatically quarantine anything conceptually observed **after** discovering the website.

Examples likely to be leakage for the main target:

```text
website URL
domain
website provenance
sitemap
robots.txt
AI crawler policy
llms.txt
structured data
HTTPS
TLS
certificate information
HSTS
hosting information
hosting jurisdiction
operator information
site emergence date
governance page depth
e-service depth
machine-legibility indicators
```

These cannot be predictors of website presence because they exist only after website discovery.

Assign:

```text
TARGET_DERIVED_LEAKAGE
```

or:

```text
POST_OUTCOME_FEATURE
```

and remove them from the primary feature set.

---

# 3.5 Leakage Check B — Individual Feature Association With Target

For each numeric feature, compute:

- Pearson correlation with target,
- Spearman correlation with target,
- point-biserial correlation where appropriate.

Example:

```python
from scipy.stats import pointbiserialr, spearmanr
import pandas as pd

target = "observed_official_web_presence"

results = []

for col in numeric_cols:
    tmp = df[[col, target]].dropna()

    if tmp[col].nunique() > 1:
        pb_r, pb_p = pointbiserialr(tmp[target], tmp[col])
        sp_r, sp_p = spearmanr(tmp[target], tmp[col])

        results.append({
            "feature": col,
            "point_biserial_r": pb_r,
            "point_biserial_p": pb_p,
            "spearman_r": sp_r,
            "spearman_p": sp_p
        })

corr_report = pd.DataFrame(results)
```

---

# 3.6 Leakage Check C — Categorical Association

For categorical features calculate:

- Cramér's V,
- mutual information,
- target rate by category,
- category cardinality.

Example outputs:

```text
feature
n_categories
Cramers_V
mutual_information
max_category_target_rate
min_category_target_rate
```

High-cardinality categoricals require special scrutiny.

---

# 3.7 Leakage Check D — Single-Feature Predictive Power

Correlation alone can miss nonlinear leakage.

For **every candidate feature**, train a model using that feature alone.

For numeric features:

```text
single-feature logistic regression
single-feature decision tree
```

For categorical features:

```text
simple encoded classifier
```

Measure cross-validated:

```text
AUROC
AUPRC
Balanced Accuracy
```

Create:

```text
single_feature_screen.csv
```

Example:

| Feature | AUROC | AUPRC | Correlation | MI | Status |
|---|---:|---:|---:|---:|---|
| feature_A | 0.52 | ... | ... | ... | KEEP |
| feature_B | 0.81 | ... | ... | ... | REVIEW |
| feature_C | 0.999 | ... | ... | ... | LIKELY LEAKAGE |

---

# 3.8 Suspicious Feature Thresholds

Do **not** automatically delete every feature with high correlation.

A genuinely important structural feature may legitimately correlate with the target.

Instead use thresholds as **review triggers**.

Suggested leakage flags:

```text
|Pearson or point-biserial r| >= 0.80
OR
|Spearman r| >= 0.80
OR
single-feature AUROC >= 0.90
OR
single-feature AUPRC extremely high relative to prevalence
OR
mutual information is an extreme outlier
OR
feature nearly deterministically separates classes
```

A more severe flag:

```text
single-feature AUROC >= 0.97
```

should be treated as probable leakage until proven otherwise.

---

# 3.9 Confirmed-Leakage Removal Rule

For every flagged feature ask:

### Question 1

Could this variable only exist after the target event/observation?

If yes:

```text
REMOVE
```

### Question 2

Is it mathematically or procedurally derived from the target?

If yes:

```text
REMOVE
```

### Question 3

Is it effectively a target proxy?

Example:

```text
website_valid = 1
```

when target means a website was observed.

If yes:

```text
REMOVE
```

### Question 4

Is it an identifier that encodes a near-perfect country/entity lookup?

If yes:

```text
REMOVE
```

### Question 5

Is it merely strongly associated but genuinely available before the outcome?

If yes:

```text
KEEP
```

and note it for ablation.

---

# 3.10 Leakage-Screening Feature Categories

Create:

```text
feature_roles.csv
```

with columns:

```text
column
description
dtype
missing_pct
correlation
mutual_information
single_feature_auroc
single_feature_auprc
role
reason
```

Allowed roles:

```text
TARGET
USE_CORE
USE_CONTEXT
DOMAIN
FILTER
QUALITY_ONLY
IDENTIFIER_DROP
LEAKAGE_DROP
HIGH_ASSOCIATION_KEEP
UNKNOWN_REVIEW
```

This file becomes part of the reproducibility package.

---

# 3.11 Check Feature-Feature Correlation Separately

Do not confuse **feature-target correlation** with **feature-feature redundancy**.

For numerical predictors:

```python
corr = X_numeric.corr(method="spearman").abs()
```

Flag pairs:

```text
|rho| >= 0.95
```

For highly redundant pairs:

- keep the more interpretable feature,
- keep the feature with less missingness,
- or test both in an ablation.

This is mainly for stability/interpretability, not leakage.

Tree models often tolerate correlated predictors, so do not aggressively remove useful features without reason.

---

# 3.12 Target Leakage Sanity Experiment

Run two preliminary models:

## Model A — intentionally leaky

Include all columns except the literal target.

## Model B — leakage-controlled

Use only approved `USE_CORE` features.

If:

```text
Leaky AUROC ≈ 0.99
Leakage-safe AUROC ≈ substantially lower
```

this confirms that leakage was a serious issue.

This comparison can be useful in the appendix as a cautionary result.

---

# 3.13 Missing Values

Never globally do:

```python
df = df.fillna(0)
```

Missingness is potentially informative and domain-dependent.

For each feature calculate:

```text
overall missing rate
missing rate by country
missing rate by target class
```

Create:

```text
missingness_report.csv
```

---

# 3.14 Target-Dependent Missingness Check

For every feature test:

\[
P(M_j=1|Y=1)
\]

vs.

\[
P(M_j=1|Y=0)
\]

where \(M_j\) is the missingness indicator.

If a feature is almost always measured only when the website exists, its **missingness itself can leak the target**.

This is extremely important.

For each feature calculate:

```text
missing_rate_target_0
missing_rate_target_1
absolute_gap
```

Flag:

```text
absolute missingness gap >= 0.50
```

for manual leakage review.

Also calculate AUROC using **only the missingness indicator**.

If:

```text
AUROC(missingness_indicator_j) >= 0.90
```

then investigate whether the observation process leaks the target.

---

# 3.15 Primary Feature Set

After leakage review define:

```text
X_core
```

using only features available independently of website discovery.

Possible categories:

```text
resident population
settlement class
administrative level
administrative type
hierarchy information
pre-existing structural context
```

Country itself should generally be kept as:

```text
DOMAIN
```

not as a primary predictor.

---

# 3.16 Context Feature Ablation

Create:

```text
X_core
X_core_plus_context
```

This tests whether richer contextual information improves IID performance but creates geographic shortcuts.

---

# 3.17 Label-Quality Filtering

Join `quality_matrix.json` at country level.

Create at least:

```text
Full
Quality80
Quality90
```

Example:

```text
Quality80:
audited precision >= 0.80
audit n >= 50
country rows >= 500
positive rows >= 50
negative rows >= 50
```

Freeze thresholds before final model comparisons.

---

# 4. MODELING

# 4.1 Modeling philosophy

Use **few serious models** in the main paper.

Do not clutter the central analysis with 20 conventional classifiers.

Use a quick conventional screen to establish baseline difficulty, then focus compute and discussion on:

```text
strong boosting
neural tabular transformer
modern tabular foundation models
retrieval/context adaptation
proposed SACR method
```

---

# 4.2 Fast Baseline Screen Using LazyPredict

Use LazyPredict only during early benchmarking.

Select approximately 8–10 conventional models.

Suggested screen:

```text
Logistic Regression
Ridge Classifier
Linear SVM
Random Forest
Extra Trees
HistGradientBoosting
XGBoost
LightGBM
CatBoost
k-Nearest Neighbors
```

If LazyPredict does not support a specific model cleanly at dataset scale, run it separately.

The purpose is **not** to report all of these as the main contribution.

The purpose is:

> determine which conventional baselines are worth keeping.

---

# 4.3 Baseline Selection Rule

After the quick screen retain only:

```text
1 simple baseline
+
2 strong conventional baselines
```

Recommended final classical models:

### Simple

```text
Logistic Regression
```

### Strong

```text
CatBoost
LightGBM
```

Optional:

```text
XGBoost
```

only if it adds genuinely different behavior.

Do not carry ten trivial models through every expensive OOD/few-shot experiment.

---

# 4.4 Main Model Suite

Recommended final model set:

| Role | Model |
|---|---|
| Simple baseline | Logistic Regression |
| Strong baseline | CatBoost |
| Strong baseline | LightGBM |
| Neural tabular | FT-Transformer |
| Tabular FM | TabPFN |
| Tabular FM | TabICL |
| Tabular FM | TabFM, if reproducible |
| Retrieval baseline | TabDPT or equivalent |
| Proposed method | SACR + strongest compatible TFM |

This is the core model set.

---

# 4.5 Why FT-Transformer Is Included

FT-Transformer helps distinguish:

```text
Transformer architecture effect
```

from:

```text
foundation-model pretraining/in-context-learning effect
```

It is more scientifically useful than adding several more ordinary classifiers.

---

# 4.6 IID Experiment

Create conventional stratified:

```text
70% train
10% validation
20% test
```

Purpose:

- establish conventional performance
- provide reference for OOD degradation
- identify misleading IID gains

---

# 4.7 Country-OOD Experiment

Define:

```text
country = domain
```

Countries cannot overlap between train and test.

Create approximately five country folds.

Example:

```text
Round 1
Train: folds C,D,E
Validation: B
Test: A
```

Rotate folds.

Store:

```text
country_folds.csv
```

Country assignment should balance:

```text
country count
row count
positive prevalence
quality level
geographic diversity
```

---

# 4.8 Primary OOD Metrics

Report:

```text
Macro-country AUROC
Macro-country AUPRC
Brier Score
```

Secondary:

```text
Balanced Accuracy
Macro F1
Log Loss
ECE
Median-country AUROC
10th percentile AUROC
Worst-country AUROC
```

Avoid making accuracy the headline metric.

---

# 4.9 OOD Drop

Define:

\[
\Delta_{OOD}
=
Metric_{OOD}
-
Metric_{IID}
\]

Also report relative drop.

The interesting question is not only:

```text
who has highest score?
```

but:

```text
who degrades least under domain shift?
```

---

# 4.10 Country Profiles

For each country construct:

\[
\phi_c
\]

using:

```text
numeric distribution summaries
categorical frequencies
missingness vector
```

Numeric summaries can include:

```text
mean
std
median
IQR
quantiles
```

---

# 4.11 Domain Shift Metrics

Use:

### Numeric

Wasserstein distance.

### Categorical

Jensen-Shannon divergence.

### Missingness

\[
D_{miss}(s,t)
=
\frac{1}{d}
\sum_j |m_{s,j}-m_{t,j}|
\]

### Combined

\[
D_{domain}(s,t)
=
\alpha D_{numeric}
+
\beta D_{categorical}
+
\gamma D_{missing}
\]

Tune weights using validation countries only.

---

# 4.12 Shift-Severity Analysis

For each held-out country:

```text
domain distance
missingness distance
OOD AUROC
OOD AUPRC
OOD Brier
performance drop
```

Then test:

\[
D_{domain}
\rightarrow
OOD\ degradation
\]

and:

\[
D_{miss}
\rightarrow
OOD\ degradation
\]

Use:

```text
Spearman correlation
robust regression
country-level confidence intervals
```

---

# 4.13 Few-Shot Adaptation

For every held-out country evaluate:

```text
K = 0
K = 8
K = 32
K = 128
K = 512
```

Optional for large countries:

```text
K = 2048
```

At each K:

1. sample K labeled target rows
2. keep all remaining target rows as test data
3. repeat at least 10 times with different support samples

---

# 4.14 Adaptation for Classical Models

For CatBoost/LightGBM test:

```text
Source Only
Target Only K
Source + K Target
Source Model + Calibration on K
```

This prevents an unfair comparison in which only TFMs are allowed to adapt.

---

# 4.15 Adaptation for TFMs

Test:

```text
Source context
Source + K target examples
Target-only K context
Retrieved source + K target
```

Measure how much each target example helps.

---

# 4.16 Adaptation Efficiency Metric

Define:

\[
Recovery(K)
=
\frac{Metric_K-Metric_0}
{Metric_{IID}-Metric_0}
\]

This measures the fraction of the OOD gap recovered with \(K\) target labels.

Plot:

```text
K vs Recovery(K)
```

---

# 4.17 Proposed Method — SACR

**Shift-Aware Context Retrieval**

Goal:

> Select context examples that match an unseen target domain in both observed feature distribution and missingness structure.

---

# 4.18 SACR Stage 1 — Domain-Level Retrieval

For target country \(t\), estimate an unlabeled domain profile:

\[
\phi_t
\]

For source country \(s\):

\[
D_{domain}(s,t)
=
\alpha D_{feature}(s,t)
+
\beta D_{missing}(s,t)
\]

Select:

```text
R = 3, 5, or 10 nearest source countries
```

Tune R using validation countries only.

---

# 4.19 SACR Stage 2 — Instance-Level Retrieval

Within selected countries compute:

\[
D(i,j)
=
\lambda D_{observed}(i,j)
+
(1-\lambda)D_{mask}(i,j)
\]

where:

\[
D_{mask}(i,j)
=
\frac{1}{d}
\sum_k
\mathbb{1}[M_{ik}\neq M_{jk}]
\]

Retrieve the most relevant source examples for each target query.

---

# 4.20 SACR Stage 3 — Diversity

Pure nearest neighbors may be redundant.

Use either:

```text
clustering + representative sampling
```

or:

```text
Maximal Marginal Relevance (MMR)
```

Example:

\[
Score(j)
=
Similarity(j,target)
-
\eta
\max_{k\in Selected}
Similarity(j,k)
\]

---

# 4.21 SACR Stage 4 — Add Few-Shot Target Support

If K target labels exist:

```text
retrieved source context
+
K target support examples
```

Build the final TFM context.

---

# 4.22 SACR Variants

### SACR-I

Inductive.

Uses only each target row.

### SACR-T

Transductive.

Uses the unlabeled target-country batch to estimate:

```text
feature distribution
missingness distribution
```

No target test labels may be used.

---

# 4.23 Retrieval Baselines

Compare:

```text
Random Global
Random Similar-Domain
Feature-NN
Missingness-NN
Feature + Missingness NN
Diversity-aware NN
TabDPT / established retrieval baseline
SACR
```

---

# 4.24 SACR Ablations

Run:

```text
Full SACR
SACR - domain selection
SACR - missingness
SACR - feature similarity
SACR - diversity
SACR - class-balance control
```

This is essential for showing *why* the method works.

---

# 4.25 Equal-Context TFM Comparison

Run a fair context-budget track.

Suggested budgets:

```text
2,000
8,000
32,000
64,000
```

Optionally:

```text
100,000
```

Compare:

```text
TabPFN
TabICL
TabFM
TabDPT
SACR
```

with identical or clearly documented context budgets.

---

# 4.26 Best-Feasible-Performance Track

Separately allow each model to use its practical maximum.

Report:

```text
number of rows used
context size
runtime
GPU memory
performance
```

Do not confuse this with the equal-context comparison.

---

# 4.27 Missingness Experiments

## Natural Missingness

Use the observed per-country missingness patterns.

## MCAR Stress Test

Artificially mask:

```text
10%
30%
50%
```

of selected complete features.

## Country-Shaped Missingness

Impose the empirical missingness profile of a target country onto a more complete evaluation set.

Question:

> Is degradation caused mainly by feature shift, missingness shift, or their interaction?

---

# 4.28 Calibration

Evaluate:

```text
Brier score
log loss
ECE
reliability diagrams
```

Compare:

```text
IID
country OOD
few-shot adapted
SACR adapted
```

A model may retain AUROC while becoming dangerously overconfident.

---

# 4.29 Clustering

Use clustering as analysis, not the primary contribution.

Cluster **countries** using:

```text
feature distributions
missingness profiles
administrative composition
```

Methods:

```text
hierarchical clustering
HDBSCAN
```

Use PCA/UMAP only for visualization.

Question:

> Are target countries harder when their domain cluster is poorly represented in training?

---

# 4.30 Model-Selection Strategy

The full workflow should be:

```text
LazyPredict / quick baseline screening
        ↓
keep 1 simple baseline
        ↓
keep 2 strong conventional baselines
        ↓
focus experiments on
FT-Transformer
TabPFN
TabICL
TabFM
TabDPT
SACR
```

This avoids wasting the paper on routine model comparisons.

---

# 5. EVALUATION

# 5.1 Main Table

| Model | IID AUROC | Country-OOD AUROC | OOD Drop | OOD AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | | | | | | |
| CatBoost | | | | | | |
| LightGBM | | | | | | |
| FT-Transformer | | | | | | |
| TabPFN | | | | | | |
| TabICL | | | | | | |
| TabFM | | | | | | |
| Retrieval baseline | | | | | | |
| SACR + TFM | | | | | | |

---

# 5.2 Leakage Table

Report:

| Feature | Association | Single-Feature AUROC | Missingness AUROC | Decision | Reason |
|---|---:|---:|---:|---|---|
| ... | ... | ... | ... | DROP | post-outcome |
| ... | ... | ... | ... | KEEP | legitimate predictor |

This makes the benchmark defensible.

---

# 5.3 IID vs Leakage-Safe Comparison

Include:

```text
all available columns
vs.
leakage-controlled features
```

as a diagnostic.

Do **not** use the leaky model as a serious benchmark.

Its purpose is to demonstrate why the leakage audit matters.

---

# 5.4 Few-Shot Figure

Plot:

```text
X = K target labels
Y = Macro-country OOD AUROC
```

for:

```text
CatBoost
LightGBM
TabPFN
TabICL
TabFM
Retrieval baseline
SACR
```

---

# 5.5 Shift-Severity Figure

Plot:

```text
domain distance vs OOD drop
```

and:

```text
missingness distance vs calibration degradation
```

This may be one of the most important scientific figures.

---

# 5.6 Country Heatmap

Rows:

```text
countries
```

Columns:

```text
models
```

Cells:

```text
AUROC / AUPRC / Brier
```

Sort countries by:

```text
domain distance
missingness distance
domain cluster
```

---

# 5.7 Statistical Testing

Countries should be treated as the major independent evaluation units.

For models A and B:

\[
d_c = Metric_A(c)-Metric_B(c)
\]

Report:

```text
mean paired difference
median paired difference
country-bootstrap 95% CI
Wilcoxon signed-rank
```

Use Holm correction for multiple pairwise tests.

---

# 5.8 Bootstrap Countries, Not Rows

Do not pretend hundreds of thousands of municipalities are independent deployment domains.

Bootstrap countries.

Example:

```python
countries = country_scores["country"].unique()

for b in range(10000):
    sampled = np.random.choice(
        countries,
        size=len(countries),
        replace=True
    )
```

Compute macro-country performance for each bootstrap replicate.

---

# 5.9 Label-Quality Robustness

Repeat headline experiments on:

```text
Full
Quality80
Quality90
High-confidence provenance subset
```

Measure model-ranking stability.

---

# 5.10 Compute Efficiency

For each major model report:

```text
training time
inference time
peak GPU memory
peak CPU memory if available
training/context rows
number of features
```

Performance should be interpreted alongside compute cost.

---

# 5.11 Feature Importance

For CatBoost/LightGBM:

```text
SHAP
permutation importance
```

For TFMs:

```text
permutation importance
feature masking
reliable model-specific attribution if available
```

Compare:

```text
IID importance
vs.
OOD importance
```

Question:

> Are IID models relying on shortcuts that disappear OOD?

---

# 5.12 No Causal Claims

Do not write:

```text
Population causes lack of digital access.
```

Write:

```text
Population is associated with observed web presence.
```

This is observational data.

---

# 6. DEPLOYMENT / REPRODUCIBILITY

# 6.1 Repository Structure

```text
geotabshift/
│
├── README.md
├── requirements.txt
├── environment.yml
│
├── metadata/
│   ├── dataset_version.yaml
│   ├── feature_roles.csv
│   ├── country_folds.csv
│   ├── leakage_report.csv
│   ├── single_feature_screen.csv
│   └── quality_filters.csv
│
├── src/
│   ├── data_audit/
│   ├── leakage/
│   ├── preprocessing/
│   ├── splits/
│   ├── baselines/
│   ├── foundation_models/
│   ├── retrieval/
│   ├── metrics/
│   └── statistics/
│
├── configs/
│   ├── models.yaml
│   ├── experiments.yaml
│   └── splits.yaml
│
├── experiments/
│   ├── iid/
│   ├── country_ood/
│   ├── few_shot/
│   ├── missingness/
│   ├── retrieval/
│   └── quality/
│
├── results/
├── figures/
└── paper/
```

---

# 6.2 Reproducibility Files to Release

Release:

```text
feature_roles.csv
leakage_report.csv
single_feature_screen.csv
country_folds.csv
quality_filters.csv
model configs
support-set IDs
per-country predictions
per-country metrics
bootstrap code
retrieval code
figure code
environment specification
```

Avoid redistributing the raw dataset if its license or terms recommend linking users to the source instead.

---

# 7. END-TO-END EXECUTION ORDER

## Phase A — Business and Data Understanding

1. Freeze dataset version.
2. Download Parquet, codebook, caveats, quality matrix.
3. Inspect schema.
4. Verify duplicates.
5. Understand website-provenance fields.
6. Define target carefully.

---

## Phase B — Leakage First

7. Build `feature_roles.csv`.
8. Remove obvious semantic/post-outcome leakage.
9. Compute feature-target correlations.
10. Compute categorical association.
11. Compute mutual information.
12. Run single-feature predictive screening.
13. Run missingness-only predictive screening.
14. Flag suspiciously predictive features.
15. Manually review flagged variables using the codebook.
16. Remove confirmed leakage.
17. Check feature-feature redundancy.
18. Freeze `X_core`.
19. Freeze `X_context`.

**No serious model comparison should begin before this stage is complete.**

---

## Phase C — Quick Baseline Screen

20. Run LazyPredict or an equivalent quick benchmark on a manageable stratified subset.
21. Screen approximately 8–10 standard classifiers.
22. Identify the strongest conventional models.
23. Retain only:
   - Logistic Regression
   - CatBoost
   - LightGBM
   for the main paper.

---

## Phase D — Establish the OOD Problem

24. Run leakage-safe IID baselines.
25. Create country-held-out folds.
26. Run leakage-safe country-OOD baselines.
27. Quantify OOD degradation.
28. Verify that geographic shift is meaningful.

If OOD degradation is negligible, reconsider the benchmark before expensive TFM experiments.

---

## Phase E — Foundation Models

29. Run FT-Transformer.
30. Run TabPFN.
31. Run TabICL.
32. Run TabFM if reproducible.
33. Compare equal context budgets.
34. Compare best-feasible performance.

---

## Phase F — Shift Analysis

35. Build country domain profiles.
36. Calculate feature-distribution distance.
37. Calculate missingness distance.
38. Relate shift severity to model degradation.
39. Cluster countries.
40. Identify low-coverage target domains.

---

## Phase G — Few-Shot Adaptation

41. Run K=0.
42. Run K=8.
43. Run K=32.
44. Run K=128.
45. Run K=512.
46. Repeat target support sampling across seeds.
47. Calculate Recovery(K).

---

## Phase H — Retrieval

48. Random global context.
49. Similar-country random context.
50. Feature-NN retrieval.
51. Missingness-NN retrieval.
52. Feature + missingness retrieval.
53. Existing retrieval baseline.
54. SACR-I.
55. SACR-T.
56. SACR ablations.

---

## Phase I — Missingness Robustness

57. Natural missingness analysis.
58. MCAR masking.
59. Country-shaped masking.
60. Compare model robustness.

---

## Phase J — Label Quality

61. Full benchmark.
62. Quality80.
63. Quality90.
64. High-confidence provenance.
65. Compare ranking stability.

---

## Phase K — Calibration and Statistics

66. Brier score.
67. ECE.
68. Reliability diagrams.
69. Country bootstrap.
70. Paired statistical tests.
71. Multiple-comparison correction.
72. Worst-domain analysis.

---

## Phase L — Interpretation

73. Feature importance.
74. Shortcut analysis.
75. Error analysis.
76. Domain-cluster analysis.
77. Analyze failures in highly shifted countries.

---

# 8. Recommended Full Manuscript Structure

## Abstract

Summarize:

- problem,
- dataset scale,
- country-OOD design,
- leakage-control strategy,
- models,
- missingness finding,
- adaptation finding,
- SACR result if successful.

---

## 1. Introduction

Cover:

- tabular foundation models,
- limitations of IID evaluation,
- importance of deployment under domain shift,
- geographic heterogeneity,
- naturally varying missingness,
- main research questions,
- contributions.

---

## 2. Related Work

### 2.1 Tabular Foundation Models
### 2.2 Tabular Transformers
### 2.3 OOD Generalization
### 2.4 Test-Time and Few-Shot Adaptation
### 2.5 Retrieval for In-Context Learning
### 2.6 Missing Data and Missingness Shift
### 2.7 Geographic Domain Generalization
### 2.8 Digital-Government Data

---

## 3. Dataset and Task Construction

Include:

- dataset source/version,
- row/domain counts,
- duplicate handling,
- target construction,
- label uncertainty,
- quality matrix,
- feature taxonomy.

---

## 4. Leakage Audit

This deserves its own section.

Include:

- semantic leakage,
- target correlation,
- single-feature predictive power,
- missingness leakage,
- identifier leakage,
- final feature set.

Potential figure/table:

```text
Top suspicious variables before leakage removal
```

---

## 5. Benchmark Design

Include:

- IID split,
- country-OOD split,
- region OOD,
- macro-country metrics,
- quality subsets.

---

## 6. Models

Focus mainly on:

```text
CatBoost
LightGBM
FT-Transformer
TabPFN
TabICL
TabFM
retrieval baseline
SACR
```

Mention LazyPredict only as an initial baseline-selection tool.

Do not devote major paper space to the 8–10 quick baselines.

---

## 7. Distribution Shift Characterization

Define:

- feature shift,
- categorical shift,
- missingness shift,
- country-domain distance,
- domain clusters.

---

## 8. Few-Shot Adaptation

Define:

- K-shot protocol,
- support sampling,
- Recovery(K),
- adaptation for classical and foundation models.

---

## 9. Shift-Aware Context Retrieval

Describe SACR:

- domain retrieval,
- row retrieval,
- missingness-aware similarity,
- diversity,
- target-support integration,
- inductive/transductive variants.

---

## 10. Experimental Setup

Include:

- preprocessing,
- hyperparameters,
- seeds,
- context sizes,
- hardware,
- software versions,
- statistical tests.

---

## 11. Main Results

Show:

- IID vs OOD,
- model ranking changes,
- macro-country performance,
- worst-domain behavior.

---

## 12. Few-Shot Adaptation Results

Show:

- K-shot curves,
- recovery rate,
- country-level variation.

---

## 13. Missingness and Shift Analysis

Show:

- missingness distance vs degradation,
- domain distance vs degradation,
- natural vs controlled missingness.

---

## 14. Retrieval and SACR Results

Show:

- context-selection baselines,
- SACR,
- ablations,
- when retrieval helps.

---

## 15. Calibration

Show:

- Brier,
- ECE,
- reliability plots,
- IID vs OOD confidence.

---

## 16. Label-Quality Sensitivity

Compare:

```text
Full
Quality80
Quality90
High-confidence
```

---

## 17. Scaling and Compute

Show:

```text
context size
performance
latency
memory
```

---

## 18. Error Analysis

Analyze:

- hardest countries,
- false positives,
- false negatives,
- high-shift domains,
- low-quality domains.

---

## 19. Discussion

Focus on:

- where TFMs succeed,
- where they fail,
- whether IID benchmarks overstate robustness,
- whether missingness is a major failure mode,
- whether retrieval helps under severe shift.

---

## 20. Limitations

Include:

- target is observed web presence, not perfect ground truth,
- heterogeneous country-level label quality,
- geographic domain is only one kind of shift,
- missingness mechanisms may be complex,
- transductive methods assume access to unlabeled target batches,
- compute comparisons depend on implementation/hardware.

---

## 21. Ethical Considerations

State clearly:

- low observed web presence does not imply poor governance,
- model outputs should not be used to rank municipalities normatively,
- observational associations are not causal,
- country-level disparities may partly reflect source-data quality.

---

## 22. Conclusion

Summarize:

- leakage findings,
- OOD findings,
- TFM ranking,
- adaptation,
- missingness,
- SACR,
- broader implications for structured-data evaluation.

---

# 9. Core Experimental Story

The final research story should read approximately:

```text
Start with a large new tabular dataset
        ↓
perform rigorous leakage detection
        ↓
show that naive modeling is artificially easy
        ↓
construct leakage-safe predictors
        ↓
compare IID and country-held-out evaluation
        ↓
show whether model rankings change
        ↓
evaluate modern tabular foundation models
        ↓
measure geographic and missingness shift
        ↓
perform zero-shot and few-shot country adaptation
        ↓
compare context-retrieval strategies
        ↓
introduce SACR
        ↓
analyze calibration, quality robustness, and compute
```

This is substantially stronger than:

```text
try many classifiers
pick the one with highest accuracy
```

---

# 10. Immediate Next Deliverable

Before any main-model training, create these five files:

```text
schema_audit.csv
feature_roles.csv
leakage_report.csv
single_feature_screen.csv
missingness_report.csv
```

The **go/no-go gate** for modeling is:

> every column has been reviewed, suspicious target proxies have been investigated, and `X_core` is frozen.

Only then begin IID/OOD model experiments.
