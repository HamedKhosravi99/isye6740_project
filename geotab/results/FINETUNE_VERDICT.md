# Does a country-meta-learned prior beat TabPFN's synthetic prior at few-shot? — No.

**Question.** The one place foundation models win on this benchmark is scarce target
labels (K=8, target-only: TabPFN 0.833 vs LightGBM 0.688). TabPFN's prior is learned
from *synthetic* data. If a prior adapted on 150+ real countries were better for the
next one, a "domain foundation model" would have a reason to exist.

**Design.** Fine-tune TabPFN 2.2.1 (`fit_from_preprocessed` / `forward`, Adam, lr
5e-5, gradient clipping) on training-fold countries only; each episode is one country
split into a log-uniform-sized context (16–1000 rows) and a query set, so the
objective is exactly "predict a municipality from other municipalities of its
country." Epoch selection on validation-fold countries, **with the stock model
always a candidate**. Held-out evaluation is the step10 few-shot protocol on the same
15-country subset, stock vs fine-tuned, paired over countries.

**Validation curves.** Fine-tuning helped in 2 of 5 folds by +0.002 to +0.003 after
one epoch, and every further epoch made things worse. In 3 of 5 folds no epoch beat
stock at all.

| fold | stock | epoch 1 | epoch 2 | epoch 3 | selected |
|---|---|---|---|---|---|
| 0 | .832 | **.834** | .824 | .818 | 1 |
| 1 | **.871** | .864 | .851 | — | stock |
| 2 | .925 | **.928** | — | — | 1 |
| 3 | **.837** | .833 | — | — | stock |
| 4 | **.927** | .926 | — | — | stock |

**Held-out, 15 countries, paired.**

| regime | K | stock | fine-tuned | diff | p | improved |
|---|---|---|---|---|---|---|
| Source+K | 8 | .896 | .889 | −.007 | .74 | 4/15 |
| Source+K | 32 | .923 | .915 | −.008 | .06 | 1/15 |
| Source+K | 128 | .933 | .929 | −.004 | .06 | 1/15 |
| TargetOnlyK | 8 | .833 | .833 | +.001 | .74 | 4/15 |
| TargetOnlyK | 32 | .889 | .891 | +.001 | .61 | 3/15 |
| TargetOnlyK | 128 | .926 | .927 | +.001 | .87 | 4/15 |

## Verdict

Adapting the weights to this domain does not improve few-shot transfer to unseen
countries. With source context it is directionally harmful (worse at every K; one
country in fifteen improves at K≥32). With target-only context it is a rounding error.

This is the fourth mechanism closed on this benchmark, and they all point the same way:

| mechanism | result |
|---|---|
| retrieval: narrow the context toward the target | significantly worse (Holm p=.011), ×3 architectures |
| context budget: give it more rows | flat or worse, 2k → 32k |
| generative: marginalise over missing values | significantly worse; calibration link strengthens |
| **weights: adapt the prior to the domain** | **no gain; harmful with source context** |

Every attempt to make the model *more specific to these data* costs accuracy. The
synthetic prior is the right prior. On this benchmark the foundation-model paper is
the benchmark itself, not a model.

*Note on compute: a 10× slowdown mid-run was traced to macOS GPU throttling at 10%
battery, not to the method; epochs took 190–300 s on AC power.*

*Artefacts: `finetune_tabpfn.csv`, `finetune_tabpfn_tests.csv`,
`finetune_tabpfn_trainlog.csv`. Script: `src/step27_finetune_tabpfn.py`.*
