# Baselines and results handoff

Existing src/baselines.py implements persistence (repeat previous H-hour total)
and train-only per-county month/hour climatology. The own transformer is the
architecture-matched temporal control. tests/test_shared.py checks shared data,
targets, splits and scoring; these acceptance tests are different from forecast
baselines. No 2022 model test results have been imported yet.

Run the new notebook's final baseline cell after setup. Existing checkouts now
pull this branch during authenticated setup. Already completed transformer runs
resume and export rather than retraining; you can skip training cells entirely
when only computing baselines and comparisons.

From repository root:

```bash
python -m wca_transformer.run_baselines --output '/content/drive/MyDrive/ISYE6740 Transformer' --transformer-root '/content/drive/MyDrive/ISYE6740 Transformer' --horizon 6
```

This writes baseline predictions and CSV scores plus paired bootstrap contrasts
against available transformer files. It groups seeds with matching configs and
rejects ambiguous duplicate runs. Validation p-values are screening diagnostics;
Holm adjustment is over the headline metrics of all available declared contrasts.
For frozen test evaluation use --split test_common --final-test explicitly.

Package results with the notebook cell or package_results module. Raw .nc and
.pt checkpoint files stay in Drive. Parquet files must be imported into shared
results/preds with Git LFS. The JSON reports/logs already in this branch are not
a substitute for the required prediction files; that LFS transfer is pending.

New training exports structured score JSON and CSV rather than a JSON string.
Historical reports are preserved without modification. New scripts were syntax
checked and ZIP packaging exercised locally; baseline scoring was not run locally
because weather data is held in the Colab environment. No model training run.
