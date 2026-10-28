"""Leakage Check A - semantic / provenance classification of every deposit column.

Roles are assigned from the deposit's own column inventory (DEPOSIT_COLUMNS.docx),
the codebook and the usage caveats.  The governing question is the one from the
plan: *could this variable exist before the census observed a website?*

Source layers that are populated only for the 151,478 units carrying a URL are
post-outcome by construction; their coverage in the inventory is <= 20.2%, i.e.
bounded by the target prevalence itself.
"""

# --------------------------------------------------------------- roles ------
TARGET_COLS = ["official_url", "own_present"]

# Provenance of the address itself: exists because a URL was (or was not) found.
PROVENANCE = [
    "url_status", "source", "source_detail", "confidence", "collector",
    "collected_at", "inherited_quality", "notes", "p_gov_page",
]

# C1 crawl signals - only measurable once a site has been fetched.
CRAWL = [
    "first_wayback", "http_status", "has_sitemap", "robots_blocks_ai", "llms_txt",
    "structured_data", "page_lang", "n_out_links", "links_parent", "https_ok",
    "tls_version", "cert_issuer_org", "cert_expired", "days_to_expiry", "hsts",
    "http_to_https", "sitemap_pages", "absence_probe",
]

# Governance-depth / e-service: sitemap-gated, therefore doubly post-outcome.
GOVDEPTH = [
    "gov_budget", "gov_council", "gov_transparency", "gov_minutes",
    "gov_procurement", "gov_privacy", "gov_aipolicy", "gov_score",
    "esvc_forms", "esvc_pay", "esvc_permit", "esvc_score",
]

TRACK_E = [
    "te_platform", "te_platform_family", "te_favicon_mmh3", "te_wcag_alt_ratio",
    "te_wcag_label_ratio", "te_wcag_skip_link", "te_wcag_landmarks",
    "te_robots_ai_agents", "te_robots_blanket", "te_llms_txt_strict",
    "te_security_txt", "te_http_version", "te_transfer_bytes",
    "te_sitemap_lastmod_max", "te_title_present",
]

DNS_HOST = [
    "dns_dmarc", "dns_spf_qualifier", "dns_dnssec", "dns_ns_operator",
    "dns_mx_operator", "dns_mx_sovereignty", "dns_foreign_operator",
    "host_asn", "host_as_org", "host_country", "is_cdn_cloud",
    "host_operator_jurisdiction", "mx_operator_jurisdiction",
    "ns_operator_jurisdiction", "hosting_foreign_operator", "email_foreign_operator",
    "cisa_type", "cisa_security_contact",
    "gov_tld_class", "gov_tld_enforcement_level",
    "dv_best_cms", "dv_best_cdn", "dv_vendor_categories", "dv_samples_fetched",
]

EMERGENCE = [
    "emergence_date", "emergence_year", "robots_first_block_date",
    "robots_ai_ever_blocks", "robots_adoption_agents", "robots_n_snapshots",
]

# Graded absence: the deposit's *record of the negative class*.  Definitionally
# the complement of the target.
ABSENCE = ["absence_grade", "registry_absent", "absence_class",
           "domain_holding", "no_domain"]

# Roll-up presence: computed from own_present of the unit and its ancestors.
ROLLUP = ["effective_present", "effective_url", "served_by_jurisdiction_id",
          "rollup_distance"]

# Row keys / free text with near-row-unique cardinality.
IDENTIFIERS = ["jurisdiction_id", "osm_relation_id", "name_native", "name_latin",
               "admin_parent", "wikidata_qid", "parent_qid", "geonames_id",
               "national_code"]

FILTERS = ["relation_primary", "relation_duplicated"]

DOMAIN_COL = ["country_iso3"]

# Pre-outcome, world-describing.  Available for a unit that has never been
# crawled and whose website status is unknown.
CORE_RAW = [
    "admin_tier", "language", "name_script", "lat", "lon", "population",
    "ghs_pop_2020", "n_cells", "pop_res_m", "smod_class", "urbanisation",
    "sovereignty_contested", "contested_territory", "contested_de_facto",
    "contested_basis", "contested_claimants", "osm_assigned_iso3",
    "rollup_into_claimant",
]

# Constant-or-missing provenance stamps of the population layer: they carry no
# information beyond the missingness of ghs_pop_2020 itself.
REDUNDANT = ["pop_source", "pop_method", "pop_epoch"]

# Discovery-process / knowledge-base-coverage indicators.  These *are* available
# before a site is found, but they describe the reach of the instrument (Wikidata
# and gazetteer coverage) rather than the unit.  Kept out of X_core, tested in
# X_context.
CONTEXT_RAW = ["national_code_scheme"]

REASONS = {
    "PROVENANCE": "provenance of the discovered address; exists only as a record of the search outcome",
    "CRAWL": "C1 crawl signal; measurable only after a site was found and fetched",
    "GOVDEPTH": "sitemap-gated governance/e-service depth; post-outcome and doubly conditioned",
    "TRACK_E": "Track-E re-crawl measurement of an existing site",
    "DNS_HOST": "DNS/hosting/vendor panel keyed on the site's registrable domain",
    "EMERGENCE": "certificate-transparency / Wayback history of an existing domain",
    "ABSENCE": "graded-absence ledger; definitionally the complement of the target",
    "ROLLUP": "effective-presence roll-up computed from own_present of the unit and its ancestors",
    "IDENTIFIERS": "row key or near-unique free text; presence is retained as a derived indicator",
    "FILTERS": "de-duplication flag, applied before splitting",
    "REDUNDANT": "constant-or-missing stamp; identical information to the ghs_pop_2020 missingness indicator",
}


def semantic_roles() -> dict:
    """column -> (role, reason)"""
    r = {}
    for c in TARGET_COLS:
        r[c] = ("TARGET", "the target itself / its literal source column")
    for group, cols in [("PROVENANCE", PROVENANCE), ("CRAWL", CRAWL),
                        ("GOVDEPTH", GOVDEPTH), ("TRACK_E", TRACK_E),
                        ("DNS_HOST", DNS_HOST), ("EMERGENCE", EMERGENCE),
                        ("ABSENCE", ABSENCE), ("ROLLUP", ROLLUP)]:
        for c in cols:
            r[c] = ("LEAKAGE_DROP", REASONS[group])
    for c in IDENTIFIERS:
        r[c] = ("IDENTIFIER_DROP", REASONS["IDENTIFIERS"])
    for c in FILTERS:
        r[c] = ("FILTER", REASONS["FILTERS"])
    for c in REDUNDANT:
        r[c] = ("REDUNDANT_DROP", REASONS["REDUNDANT"])
    for c in DOMAIN_COL:
        r[c] = ("DOMAIN", "evaluation domain; never a predictor")
    for c in CORE_RAW:
        r[c] = ("USE_CORE", "pre-outcome attribute of the administrative unit")
    for c in CONTEXT_RAW:
        r[c] = ("USE_CONTEXT", "knowledge-base coverage indicator; pre-outcome but instrument-describing")
    # Quality columns double as label-quality filters even though they are leakage.
    for c in ["source", "confidence", "inherited_quality", "url_status", "p_gov_page"]:
        r[c] = ("QUALITY_ONLY", "leakage as a predictor; used only to define label-quality subsets")
    return r
