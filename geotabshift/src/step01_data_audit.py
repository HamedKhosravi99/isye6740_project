"""Phase A - Business & Data Understanding.

Freezes the dataset version, applies the documented de-duplication filter,
constructs the target and writes the schema audit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (DOMAIN, META, PARQUET, PROC, RAW, RESULTS, ROOT, TARGET,
                    add_target, load_raw, save_csv, save_json, sha256)


def main() -> None:
    print("[1] freezing dataset version")
    with open(RAW / "manifest.sha256.json") as fh:
        manifest = json.load(fh)
    ver = {
        "name": "A Census of the World's Local-Government Websites",
        "zenodo_record": 21765576,
        "concept_doi": "10.5281/zenodo.21313769",
        "version_doi": "10.5281/zenodo.21765576",
        "version": "1.2.1",
        "download_date": "2026-09-03",
        "file": "local_web_census_merged.parquet",
        "sha256": sha256(PARQUET),
        "sha256_expected": manifest["files"]["local_web_census_merged.parquet"]["sha256"],
    }
    ver["sha256_match"] = ver["sha256"] == ver["sha256_expected"]
    assert ver["sha256_match"], "parquet checksum mismatch against deposit manifest"

    print("[2] loading (all rows, then primary filter)")
    raw_all = pd.read_parquet(PARQUET, columns=["relation_primary", "relation_duplicated",
                                                "osm_relation_id", "country_iso3"])
    ver["rows_raw"] = int(len(raw_all))
    ver["rows_duplicated_flag"] = int((raw_all["relation_duplicated"] == "1").sum())
    ver["rows_non_primary_dropped"] = int((raw_all["relation_primary"] != "1").sum())

    df = load_raw(primary_only=True)
    df = add_target(df)
    ver["rows_primary"] = int(len(df))
    ver["n_columns"] = int(df.shape[1] - 1)
    ver["n_countries"] = int(df[DOMAIN].nunique())
    ver["target"] = TARGET
    ver["target_positive"] = int(df[TARGET].sum())
    ver["target_prevalence"] = float(df[TARGET].mean())

    with open(META / "dataset_version.yaml", "w") as fh:
        for k, v in ver.items():
            fh.write(f"{k}: {v!r}\n")
    print(f"  wrote metadata/dataset_version.yaml")
    save_json(ver, META / "dataset_version.json")

    print("[3] schema audit")
    schema = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "missing_count": df.isna().sum().values,
        "missing_pct": (df.isna().mean().values * 100).round(3),
        "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    # coverage of the deposit inventory, for cross-checking
    schema["coverage_pct"] = (100 - schema["missing_pct"]).round(3)
    save_csv(schema, META / "schema_audit.csv")

    print("[4] country summary")
    g = df.groupby(DOMAIN, observed=True)
    csum = pd.DataFrame({
        "n_rows": g.size(),
        "n_pos": g[TARGET].sum(),
        "prevalence": g[TARGET].mean(),
        "n_admin_tiers": g["admin_tier"].nunique(),
        "pop_coverage": g["ghs_pop_2020"].apply(lambda s: s.notna().mean()),
    }).reset_index().sort_values("n_rows", ascending=False)
    save_csv(csum, META / "country_summary.csv")

    print("[5] caching typed frame")
    df.to_parquet(PROC / "census_primary.parquet", index=False)
    print(f"  wrote data/processed/census_primary.parquet  ({df.shape})")

    print("\n=== SUMMARY ===")
    for k in ["rows_raw", "rows_non_primary_dropped", "rows_primary", "n_countries",
              "target_positive", "target_prevalence", "sha256_match"]:
        print(f"  {k:28s} {ver[k]}")
    print(f"  countries with >=500 rows   {(csum.n_rows >= 500).sum()}")
    print(f"  countries with >=50 pos     {(csum.n_pos >= 50).sum()}")


if __name__ == "__main__":
    main()
