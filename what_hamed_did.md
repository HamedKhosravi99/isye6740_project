# Author contribution

**Hamed Khosravi** — ISYE 6740

- Conceived the project and selected the dataset (the Zenodo local-government web census)
  as a test bed for geographic distribution shift.
- Authored the research plan (`geotabshift_crispdm_research_plan.md`): the CRISP-DM
  structure, research questions RQ1–RQ8, the leakage-first design principle, the
  country-as-domain evaluation protocol, macro-country metrics with country-level
  bootstrapping, the SACR method specification, and the success criteria — including the
  decision that a rigorous negative result would count as success.
- Set the thresholds and gates: leakage flag levels, country eligibility, label-quality
  subsets, and the rule that no model comparison begins until the feature set is frozen.
- Directed and reviewed execution.

**Implementation note.** The pipeline, experiments and reports were implemented with AI
assistance (Claude) working from the plan above. Methodological decisions that arose
during execution — the three adjudication rules (V/S/R), the in-context logistic control,
and the two-stage validation-only tuning of SACR — were extensions to the plan made during
implementation and are documented as such in the report.
