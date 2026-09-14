# Modelling summary

**Task.** Predict `observed_official_web_presence` for 739,775 local-government units
in 185 countries. Prevalence 0.205. The point is not accuracy — it is how models behave
when a whole **country** is held out.

## Before modelling: the feature set

88 of 129 columns are post-outcome (they exist only because a website was found).
Keeping them gives **AUROC 1.0000**. After removing them and adjudicating the
survivors by three rules, `X_core` = 14 pre-outcome features; `X_context` = 24.

## Models tried

**Screen (10 classifiers, IID, X_core).** LightGBM .983 · XGBoost .982 · CatBoost .981 ·
HistGB .981 · RandomForest .978 · kNN .963 · ExtraTrees .959 · LogReg .928 ·
LinearSVM .928 · Ridge .921. Kept three: LogReg (simple), LightGBM + CatBoost (strong).

**Main suite.** LogReg · LightGBM · CatBoost · FT-Transformer (isolates architecture
from pretraining) · TabPFN · TabICL · TabDPT · in-context logistic control · SACR (ours).

## Experiments

IID 70/10/20 · 5-fold country-held-out · 6-fold region-held-out · matched evaluation set ·
context budgets 2k/8k/32k · 8 retrieval strategies + 6 SACR ablations · K-shot
(K = 0…512, 4 adaptation regimes) · MCAR + country-shaped missingness · label-quality
subsets · country bootstrap + Holm-corrected paired tests.

## Results

**Ranking collapses under geographic shift** (macro-country AUROC):

| Model | IID | Country-OOD | Δ | OOD ECE | Worst country |
|---|---|---|---|---|---|
| LightGBM | .940 | .857 | −.083 | .165 | .540 |
| FT-Transformer | .917 | .857 | −.059 | .189 | .514 |
| CatBoost | .928 | .854 | −.075 | .173 | .523 |
| LogReg | .866 | .850 | −.016 | .157 | .548 |

A .074 IID spread becomes .007 out-of-domain — **no pairwise difference survives Holm
correction**. Region-held-out is no harder (.845–.864). Calibration degrades 1.3–6× while
AUROC falls <0.09, and *missingness* distance predicts it (ρ .24–.31, p<.05) where overall
domain distance does not.

**More context does not help.** TabPFN .852 → .840 (2k → 8k); TabICL .847 → .847 → .828
(2k → 8k → 32k). TabPFN OOMs at 32k on 17 GB.

**Retrieval hurts.** Random global context .849 beats every shift-aware alternative,
including our SACR (.794, Holm p = .011) and its tuned variant (.800). Replicated on
TabDPT. Ablation: removing feature similarity is worst (.754); the components that
*narrow* the context toward the target are the ones that cost accuracy.

**Foundation models win on scarce labels only.** From an equal zero-shot base
(TabPFN .810 / LightGBM .832), with 8 target labels and nothing else TabPFN reaches
**.833 vs .688**. The gap closes by K=128; with a large source pool on big countries,
boosting is ahead at every K.

**Calibration is repairable with 8 labels** — Brier .166 → .103, AUROC identical in
195/195 paired fits (slope-constrained Platt).

**Compute** (train + predict): LightGBM 5 s · LogReg 7 s · CatBoost 38 s ·
FT-Transformer 560 s for the *same* OOD AUROC. TabDPT is flat in pool size (6.0 → 4.8 s
from 2k → 32k) because it retrieves per query.

**Generative-model check (MICE, 2026-09-13).** Tested whether marginalising over
missing values repairs OOD calibration — the mechanism a generative foundation model
would rest on. It does not: pure multiple imputation is significantly *worse* than
native NaN handling (AUROC −.027, p=.010), and the one arm that beats native is
indistinguishable from a 10-seed ensemble (p>.69). The missingness→miscalibration
correlation gets stronger, not weaker. Mechanism falsified; proposal not pursued on
that basis. Detail: `geotabshift/results/MICE_BASELINE_VERDICT.md`.

**Domain fine-tuning check (2026-09-13).** Fine-tuned TabPFN on 50 real source
countries per fold (episode = one country, context/query), epoch selected on validation
countries with stock always a candidate. In 3/5 folds nothing beat stock; held-out on
15 countries, paired: Source+K −.004 to −.008 (1/15 countries improve at K≥32),
TargetOnlyK +.001 (p>.6). The synthetic prior wins. Fourth and last mechanism closed —
retrieval, context budget, marginalisation, weight adaptation all hurt or do nothing.
Detail: `geotabshift/results/FINETUNE_VERDICT.md`.

## Takeaway

Do not select models on an IID split. Report worst-domain, not just the average. Budget a
few target labels and spend them on calibration first. Do not narrow an in-context
learner's context toward the target.

---
*Full detail: `geotabshift/paper/GeoTabShift_CRISPDM_Report.pdf`.*
