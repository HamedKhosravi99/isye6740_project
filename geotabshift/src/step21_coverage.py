"""Map every numbered step of the research plan to the artefact that discharges it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import FIGURES, META, RESULTS, ROOT

# (phase, plan step, description, artefact path relative to repo root)
ITEMS = [
    ("A", "1", "Freeze dataset version", "metadata/dataset_version.json"),
    ("A", "2", "Download parquet, codebook, caveats, quality matrix", "data/raw/local_web_census_merged.parquet"),
    ("A", "3", "Inspect schema", "metadata/schema_audit.csv"),
    ("A", "4", "Verify duplicates (relation_primary filter)", "metadata/dataset_version.json"),
    ("A", "5-6", "Website provenance understood; target defined", "metadata/feature_roles.csv"),
    ("B", "7", "Build feature_roles.csv", "metadata/feature_roles.csv"),
    ("B", "8", "Remove semantic / post-outcome leakage", "metadata/leakage_report.csv"),
    ("B", "9", "Feature-target correlations", "metadata/leakage_report.csv"),
    ("B", "10", "Categorical association (Cramer's V)", "metadata/leakage_report.csv"),
    ("B", "11", "Mutual information", "metadata/leakage_report.csv"),
    ("B", "12", "Single-feature predictive screening", "metadata/single_feature_screen.csv"),
    ("B", "13", "Missingness-only predictive screening", "metadata/missingness_report.csv"),
    ("B", "14-16", "Flag, review and remove confirmed leakage", "metadata/adjudication_diagnostics.csv"),
    ("B", "17", "Feature-feature redundancy", "metadata/feature_redundancy.csv"),
    ("B", "18-19", "Freeze X_core and X_context", "configs/features.json"),
    ("B", "3.12", "Leaky vs leakage-safe sanity experiment", "results/leakage_sanity.csv"),
    ("B", "3.12+", "Decomposition of the leakage-safe IID score", "results/core_iid_decomposition.csv"),
    ("C", "20-22", "Quick screen of 10 conventional classifiers", "results/baseline_screen.csv"),
    ("C", "23", "Retain LogReg + LightGBM + CatBoost", "results/baseline_screen.csv"),
    ("D", "24", "Leakage-safe IID baselines", "results/iid_ood_all.csv"),
    ("D", "25", "Country-held-out folds", "metadata/country_folds.csv"),
    ("D", "26-28", "Country-OOD baselines and degradation", "results/ood_drop.csv"),
    ("D", "5.x", "Region-held-out split", "results/region_ood.csv"),
    ("E", "29", "FT-Transformer", "results/iid_ood_ft.csv"),
    ("E", "30", "TabPFN", "results/tfm_budget_tabpfn.csv"),
    ("E", "31", "TabICL", "results/tfm_budget_tabicl.csv"),
    ("E", "32", "TabDPT (retrieval foundation model)", "results/tfm_retrieval_tabdpt.csv"),
    ("E", "33", "Equal context budgets", "results/tfm_budget_tabicl.csv"),
    ("E", "34", "Best-feasible / compute track", "results/compute_efficiency.csv"),
    ("E", "4.25", "Matched-row classical baselines", "results/matched_eval.csv"),
    ("F", "35", "Country domain profiles", "results/country_distance_combined.csv"),
    ("F", "36", "Feature-distribution distance", "results/country_distance_numeric_wasserstein.csv"),
    ("F", "37", "Missingness distance", "results/country_distance_missingness_l1.csv"),
    ("F", "38", "Shift severity vs degradation", "results/shift_severity_regression.csv"),
    ("F", "39-40", "Country clustering / low-coverage domains", "results/country_clusters.csv"),
    ("G", "41-47", "K-shot adaptation and Recovery(K)", "results/fewshot.csv"),
    ("H", "48-53", "Retrieval baselines", "results/tfm_retrieval_tabpfn.csv"),
    ("H", "54-55", "SACR-I and SACR-T", "results/sacr_variants.csv"),
    ("H", "56", "SACR ablations", "results/tfm_retrieval_tabpfn.csv"),
    ("I", "57-60", "Natural / MCAR / country-shaped missingness", "results/missingness.csv"),
    ("J", "61-65", "Label-quality subsets and ranking stability", "results/quality_ranking_stability.csv"),
    ("K", "66-68", "Brier, ECE, reliability diagrams", "figures/fig11_reliability.png"),
    ("K", "69", "Country bootstrap", "results/bootstrap_macro_auroc.csv"),
    ("K", "70-71", "Paired tests with Holm correction", "results/paired_tests.csv"),
    ("K", "72", "Worst-domain analysis", "results/TABLE_main.csv"),
    ("L", "73", "Feature importance", "results/feature_importance_iid_vs_ood.csv"),
    ("L", "74", "Shortcut analysis (IID vs OOD importance)", "results/shortcut_analysis.csv"),
    ("L", "75-77", "Error analysis on hardest / shifted countries", "results/error_analysis_countries.csv"),
    ("Deploy", "6.1", "Repository structure", "README.md"),
    ("Deploy", "6.2", "Reproducibility package", "requirements.txt"),
    ("Deploy", "8", "Manuscript draft", "paper/geotabshift_draft.md"),
    ("Deploy", "report", "Results report", "RESULTS_REPORT.md"),
    ("Deploy", "0", "Consolidated CRISP-DM report",
     "paper/GeoTabShift_CRISPDM_Report.pdf"),
    ("Deploy", "8", "Manuscript, typeset", "paper/geotabshift_draft.pdf"),
    ("Deploy", "report", "Results report, typeset", "paper/RESULTS_REPORT.pdf"),
    ("Deploy", "4", "Leakage certificate, typeset", "paper/LEAKAGE_AUDIT.pdf"),
]


def main():
    rows = []
    for phase, step, desc, art in ITEMS:
        p = ROOT / art
        ok = p.exists()
        size = p.stat().st_size if ok else 0
        rows.append({"phase": phase, "plan_step": step, "deliverable": desc,
                     "artefact": art, "present": ok, "bytes": size})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "plan_coverage.csv", index=False)
    done = int(df.present.sum())
    print(f"plan coverage: {done}/{len(df)} artefacts present\n")
    miss = df[~df.present]
    if len(miss):
        print("MISSING:")
        print(miss[["phase", "plan_step", "deliverable", "artefact"]].to_string(index=False))
    else:
        print("all planned artefacts present")
    lines = ["# Plan coverage\n",
             f"{done}/{len(df)} artefacts present.\n",
             df.to_markdown(index=False)]
    (ROOT / "PLAN_COVERAGE.md").write_text("\n".join(lines))
    print("\nwrote PLAN_COVERAGE.md")


if __name__ == "__main__":
    main()
