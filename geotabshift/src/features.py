"""Derived pre-outcome features and the frozen feature sets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DOMAIN, TARGET

TIER_ORDER = {f"L{i}": i for i in range(2, 12)}

# ---- derived feature definitions -------------------------------------------
# (name, kind, set) where set in {"core", "context"}
DERIVED = [
    ("admin_tier_num",        "num", "core"),
    ("log_population",        "num", "core"),
    ("log_ghs_pop_2020",      "num", "core"),
    ("log_n_cells",           "num", "core"),
    ("log_pop_density",       "num", "core"),
    ("name_len_latin",        "num", "core"),
    ("name_len_native",       "num", "core"),
    ("name_n_tokens_latin",   "num", "core"),
    ("name_is_latin_script",  "num", "core"),
    ("abs_lat",               "num", "core"),
    # knowledge-base / discovery-instrument coverage
    ("has_wikidata_qid",      "num", "context"),
    ("has_parent_qid",        "num", "context"),
    ("has_geonames_id",       "num", "context"),
    ("has_national_code",     "num", "context"),
    ("has_admin_parent",      "num", "context"),
    ("has_population",        "num", "context"),
    # transductive country-level aggregates (unlabeled target batch only)
    ("country_n_units_log",   "num", "context"),
    ("tier_rel_depth",        "num", "context"),
    ("tier_share_in_country", "num", "context"),
]

CORE_CAT = ["admin_tier", "language", "name_script", "urbanisation", "smod_class",
            "contested_basis", "contested_claimants", "osm_assigned_iso3",
            "contested_territory"]
CORE_NUM_RAW = ["lat", "lon", "population", "ghs_pop_2020", "n_cells", "pop_res_m",
                "sovereignty_contested", "contested_de_facto", "rollup_into_claimant"]
CONTEXT_CAT = ["national_code_scheme"]


def _safe_log(s: pd.Series) -> pd.Series:
    v = pd.to_numeric(s, errors="coerce")
    return np.log1p(v.clip(lower=0))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach derived pre-outcome features in place-ish (returns the frame)."""
    df = df.copy()
    df["admin_tier_num"] = df["admin_tier"].map(TIER_ORDER).astype("Float64")
    df["log_population"] = _safe_log(df["population"])
    df["log_ghs_pop_2020"] = _safe_log(df["ghs_pop_2020"])
    df["log_n_cells"] = _safe_log(df["n_cells"])

    area_km2 = pd.to_numeric(df["n_cells"], errors="coerce") * \
        (pd.to_numeric(df["pop_res_m"], errors="coerce") ** 2) / 1e6
    dens = pd.to_numeric(df["ghs_pop_2020"], errors="coerce") / area_km2.replace(0, np.nan)
    df["log_pop_density"] = np.log1p(dens.clip(lower=0))

    nl = df["name_latin"].astype("string")
    nn = df["name_native"].astype("string")
    df["name_len_latin"] = nl.str.len().astype("Float64")
    df["name_len_native"] = nn.str.len().astype("Float64")
    df["name_n_tokens_latin"] = nl.str.count(r"\s+").astype("Float64") + 1
    df["name_is_latin_script"] = (df["name_script"] == "Latin").astype("float64")
    df["abs_lat"] = pd.to_numeric(df["lat"], errors="coerce").abs()

    for src, new in [("wikidata_qid", "has_wikidata_qid"), ("parent_qid", "has_parent_qid"),
                     ("geonames_id", "has_geonames_id"), ("national_code", "has_national_code"),
                     ("admin_parent", "has_admin_parent"), ("population", "has_population")]:
        df[new] = df[src].notna().astype("float64")

    # Transductive country aggregates: derived from unlabeled rows only.
    g = df.groupby(DOMAIN, observed=True)
    df["country_n_units_log"] = np.log1p(g[DOMAIN].transform("size").astype("float64"))
    cmin = g["admin_tier_num"].transform("min")
    df["tier_rel_depth"] = (df["admin_tier_num"] - cmin).astype("Float64")
    tier_ct = df.groupby([DOMAIN, "admin_tier"], observed=True)[DOMAIN].transform("size")
    df["tier_share_in_country"] = (tier_ct / g[DOMAIN].transform("size")).astype("float64")
    return df


def feature_sets() -> dict:
    core_num = CORE_NUM_RAW + [n for n, k, s in DERIVED if s == "core"]
    ctx_num = [n for n, k, s in DERIVED if s == "context"]
    return {
        "core": {"num": core_num, "cat": CORE_CAT},
        "context": {"num": core_num + ctx_num, "cat": CORE_CAT + CONTEXT_CAT},
    }
