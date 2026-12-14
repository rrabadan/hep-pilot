---
name: plot-inspection
description: Structured visual QA checklist for HEP plots (axis labels, ratio panels, empty bins, overflow handling, data/MC agreement in control regions).
---

# Plot Inspection Visual QA Checklist

Use this skill during Tier-2 `Adversarial Reviewer` audits of diagnostic histograms and fit plots.

## Visual QA Rubric
1. **Axes & Units:** X-axis and Y-axis have clear physics variable names and physical units (e.g., `m_mumu [GeV]`, `Events / 2 GeV`).
2. **Luminosity & Collision Info:** Plot header/annotation states dataset identity, center-of-mass energy, or integrated luminosity.
3. **Binning & Empty Bins:** Mass/kinematic range matches `METHODOLOGY_SPEC.md` (no truncated sidebands); no unexplained empty interior bins or zero-variance artifacts.
4. **Overflow / Underflow Handling:** Verify whether underflow/overflow entries are folded or explicitly annotated.
5. **Ratio Panel & Control Region Agreement:** When Data and MC are overlaid, inspect `(Data / MC)` or `(Data - Fit) / sigma` ratio panel for slopes, edge biases, or mis-normalized scale factors.
6. **Publication Style & Readability:** Plots follow publication-quality HEP styling (`mplhep` experiment style where applicable, readable fonts, clear uncertainty bands, crisp rendering) with no overlapping text or truncated labels.
