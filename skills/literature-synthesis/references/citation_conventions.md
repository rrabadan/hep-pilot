# PageIndex Citation & Query Conventions

## Citation Format
Every quantitative claim in `research_briefs/lit_*.md` and `METHODOLOGY_SPEC.md` must end with a bracketed citation:
- Section + Table: `[core_cms_z_mumu_an §2 | Table 1]`
- Section + Equation: `[core_cms_z_mumu_an §3 | Eq. 2]`
- PDG / Broad parameter: `[broad_pdg_z_boson §1 | Table 1]`

## Conflict Resolution
1. If a `broad` reference conflicts with a pinned `core` reference on analysis-specific binning or object working points, follow the `core` reference and log the alternative in `DECISION_LOG.jsonl`.
2. If a `core` reference omits a fundamental constant (e.g., $\Gamma_Z$, $m_Z$), source it from `broad` PDG tables.
