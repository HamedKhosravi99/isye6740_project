# Does marginalising over missingness repair OOD calibration? — No.

**Question.** The generative-foundation-model proposal rested on one mechanism:
discriminative models treat a missing cell as a *value*, that value means
something different under missingness shift, and a model that *integrates over*
what the cell could have been should therefore calibrate better out-of-domain.
Multiple imputation is the cheapest thing with that property, so it is the test.

**Design.** Five country-held-out folds, 69 evaluation countries, `X_core`.
Imputer (`IterativeImputer`, Bayesian ridge, 10 sweeps) fitted on source
countries only, never sees the label. Arms differ *only* in how missingness
reaches LightGBM.

| Arm | What it does | AUROC | Brier | ECE | worst |
|---|---|---|---|---|---|
| native | NaN passed to LightGBM | .856 | .134 | .166 | .544 |
| native-ens | native, 10-seed ensemble (control) | .859 | .133 | .166 | .527 |
| single | one deterministic imputation | .834 | .146 | .179 | .463 |
| **mice** | **10 posterior draws, averaged** | **.830** | **.145** | **.179** | **.456** |
| mice+ind | as mice, missingness indicators restored | .861 | .133 | .166 | .532 |

**Paired Wilcoxon over countries, vs native:**

| | AUROC | Brier | ECE |
|---|---|---|---|
| mice (pure marginalisation) | −.027, p = .010 ✗ | +.011, p = .015 ✗ | +.013, p = .051 |
| mice+ind vs native-ens | +.002, p = .88 | −.000, p = .70 | +.000, p = .71 |

**Does the missingness→miscalibration link weaken?** No — it *strengthens*:
ρ(ECE, missingness distance) is .305 for native and **.355 for mice**. ECE in the
20% most missingness-shifted countries: native .289, mice .314.

## Verdict

1. **Pure marginalisation is significantly worse on every metric.** The missingness
   indicator is real, structural signal — a populated GHS-POP cell means "governing-tier
   unit in a country whose geometry resolved" — and integrating it away discards it.
2. **The only arm that beats native (mice+ind) is indistinguishable from a seed
   ensemble** (all p > .69). Its entire gain is averaging ten models. Imputation
   contributes nothing detectable.
3. **Marginalising does not repair calibration in the shifted countries.** It makes
   the correlation with missingness distance *larger*, not smaller.

**Consequence for the proposal.** The mechanism is falsified. A generative model
whose selling point is "integrate over missing values for better OOD calibration"
would fail on this benchmark the same way MICE does, and a reviewer running this
one-day test would find that out. Do not build it on that premise.

**What the result reframes.** "Missingness distance predicts miscalibration" was a
correlation. This experiment shows it is *not* because of how missingness is
handled: changing the handling does not change the correlation. Missingness distance
is a proxy for how different a country is, and the miscalibration comes from that
difference. Any generative proposal has to be motivated by something other than the
missingness channel.

*Artefacts: `mice_baseline.csv`, `mice_baseline_per_country.csv`,
`mice_baseline_tests.csv`, `mice_baseline_calibration_vs_shift.csv`,
`preds_mice/`. Script: `src/step26_mice_baseline.py`.*
