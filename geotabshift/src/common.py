"""Shared utilities for the GeoTabShift benchmark.

Everything downstream imports from here so that dataset loading, typing and
missing-value semantics are identical across every experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
META = ROOT / "metadata"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _p in (PROC, META, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

PARQUET = RAW / "local_web_census_merged.parquet"
TARGET = "observed_official_web_presence"
DOMAIN = "country_iso3"
SEED = 20260903

# ---------------------------------------------------------------- typing ----

# Columns that are genuinely numeric once the empty-string sentinel is removed.
NUMERIC_COLS = [
    "population", "lat", "lon", "ghs_pop_2020", "n_cells", "pop_res_m",
    "n_out_links", "sitemap_pages", "days_to_expiry", "gov_score",
    "esvc_score", "p_gov_page", "http_status", "host_asn", "emergence_year",
    "robots_n_snapshots", "dv_samples_fetched", "rollup_distance",
    "te_wcag_alt_ratio", "te_wcag_label_ratio", "te_wcag_landmarks",
    "te_transfer_bytes", "first_wayback", "te_favicon_mmh3",
]

# Columns whose values are 'True'/'False' or '1'/'0' strings.
BOOL_COLS = [
    "own_present", "effective_present", "relation_duplicated", "relation_primary",
    "has_sitemap", "robots_blocks_ai", "llms_txt", "structured_data",
    "links_parent", "https_ok", "cert_expired", "hsts", "http_to_https",
    "gov_budget", "gov_council", "gov_transparency", "gov_minutes",
    "gov_procurement", "gov_privacy", "gov_aipolicy", "esvc_forms",
    "esvc_pay", "esvc_permit", "absence_probe", "is_cdn_cloud",
    "registry_absent", "domain_holding", "no_domain", "sovereignty_contested",
    "rollup_into_claimant", "te_wcag_skip_link", "te_robots_blanket",
    "te_llms_txt_strict", "te_security_txt", "te_title_present",
    "te_robots_ai_agents", "dns_dmarc", "dns_dnssec", "hosting_foreign_operator",
    "email_foreign_operator", "dns_foreign_operator", "cisa_security_contact",
    "robots_ai_ever_blocks", "contested_de_facto",
]

_TRUE = {"true", "t", "yes", "y", "1", "1.0"}
_FALSE = {"false", "f", "no", "n", "0", "0.0"}


def _to_bool(s: pd.Series) -> pd.Series:
    low = s.astype("string").str.strip().str.lower()
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[low.isin(_TRUE)] = True
    out[low.isin(_FALSE)] = False
    return out


def load_raw(primary_only: bool = True) -> pd.DataFrame:
    """Load the deposit, normalise the empty-string sentinel to NA and coerce types.

    `primary_only=True` applies the deposit's documented de-duplication filter
    (`relation_primary == 1`); on duplicated rows `country_iso3` is wrong, so this
    must happen before anything keyed on country.
    """
    df = pd.read_parquet(PARQUET)
    # The deposit stores everything as strings with '' as the missing sentinel.
    # (pandas >=3 loads these as the `str` dtype, pandas 2 as `object`.)
    obj = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])
           or df[c].dtype == object]
    for c in obj:
        s = df[c].astype("string").str.strip()
        df[c] = s.mask(s.eq("") | s.str.lower().isin({"nan", "none", "null", "na"}))

    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = _to_bool(df[c])
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if primary_only:
        df = df.loc[df["relation_primary"] == True].copy()  # noqa: E712
        df = df.reset_index(drop=True)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the modelling target.

    `own_present` is the deposit's own flag for "this unit carries its own
    official URL".  We rebuild it from `official_url` so that the definition is
    explicit, and assert the two agree.
    """
    from_url = df["official_url"].notna().astype("int8")
    if "own_present" in df.columns:
        dep = df["own_present"].fillna(False).astype("int8")
        disagree = int((dep != from_url).sum())
        if disagree:
            print(f"[warn] own_present disagrees with official_url on {disagree} rows")
    df[TARGET] = from_url
    return df


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing_mask(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df[list(cols)].isna().astype("int8")


def save_csv(obj: pd.DataFrame, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj.to_csv(path, index=False, **kw)
    print(f"  wrote {path.relative_to(ROOT)}  ({len(obj)} rows)")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    print(f"  wrote {path.relative_to(ROOT)}")
