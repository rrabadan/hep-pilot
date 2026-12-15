---
name: hep-plotting
description: How to make note-grade HEP figures (mplhep experiment style, physics labels and units, uncertainties, pull/ratio panels, dataset labels, multi-panel layout rules, a shared style helper). Read before writing any plotting code.
---

# HEP Plotting Skill

Use this skill whenever a node writes figures to `phases/<node_id>/plots/`. Which figures a phase needs is set by the role ("Note-grade figures"); this skill says how to draw them. The reviewer checks them with `plot-inspection`, against the same rules.

## 1. Shared style helper (once per workspace)
- Put the style in `src/plotting.py` (create it if missing, otherwise reuse it; never change its behaviour once an approved node uses it). At minimum it provides:
  - `set_style()`: `mplhep.style.use(<experiment>)` (`LHCb2`, `CMS`, `ATLAS`; `ROOT` if the experiment is unknown).
  - `label(ax, status, data=..., extra=...)`: the experiment label with a status (`Preliminary`, `Simulation`, `Sideband only`, `Internal`) plus dataset, run period, √s and luminosity when known (e.g. "2018 MagDown", "J/ψ window").
  - `save(fig, path)`: `fig.savefig` as PDF **and** PNG at `dpi=200`, `bbox_inches="tight"`, then `plt.close(fig)`.
- If `mplhep` is missing: `hep-env add --pypi mplhep`. Never fall back to plain matplotlib defaults.

## 2. Every figure
- **Axes:** physics symbols in LaTeX with units, e.g. `$m(\psi(2S)\omega)$ [MeV]`, `Candidates / (10 MeV)`. Never a raw branch name (`log10(B_FDCHI2_OWNPV)` → `$\log_{10}\chi^2_{\mathrm{FD}}(B^0)$`). Write the bin width into the y label.
- **Data** are points with Poisson errors (`mplhep.histplot(..., histtype="errorbar")`, or `yerr=True`). MC and fits are lines or filled stacks with an uncertainty band where it matters. Normalisation (to data, to unit area) is stated in the legend or the y label.
- **Labels:** one experiment/dataset label per figure (`label(...)`); on blinded phases, add `Sideband only` or `Simulation`. No `plt.title`: titles go in the label or the caption in the phase markdown.
- **Legends** must not cover data: use `loc="best"`, a smaller `fontsize`, `ncol`, or place them outside. Check that nothing is clipped (error bars, the top bin, text).
- **Ranges:** show the whole analysis range from `METHODOLOGY_SPEC.md`; mark blinded windows as a shaded "blinded" band instead of an empty gap; use a log scale when the content spans more than two decades.

## 3. Fits and comparisons
- Every fit projection: data points, the total fit curve, its components (signal, combinatorial, partially reconstructed, peaking), and a `(Data − Fit)/σ` pull panel below with shared x and ±2 reference lines. Quote χ²/ndf or the p-value in the figure.
- Every data/MC or before/after comparison: an overlay with a `Data/MC` (or after/before) ratio panel.
- Toy studies: pull distribution with a fitted Gaussian (μ, σ printed). Scans (FoM, likelihood, CLs): curve with uncertainty band and the chosen point marked.

## 4. Multi-panel figures
Prefer one dense figure over many near-identical plots, but only for comparisons of the **same kind**.
- **Use a grid** for: data/MC of the top input features, one variable across samples or folds, variant comparisons (ROC, FoM, overtraining, sculpting) in shared axes.
- **Do not use a grid** for: fits (one fit projection + pull per figure, or one column per category with its own pulls), or unrelated diagnostics put side by side.
- **Layout:** at most 3×4 panels; `figsize` scaled to the grid (about 4×3.5 in per panel); `layout="constrained"`; `sharex`/`sharey` where the quantities match.
- **Every panel** keeps its own physics label with units, error bars and, for comparisons, its ratio. The experiment/dataset label and a single shared legend appear once per figure.
- Overlays of variants: at most about 6 curves per axes, with distinct colours **and** line styles, and the adopted variant highlighted.

## 5. Before finishing
- Open (Read) every figure you produced and fix overlaps, clipping, empty panels and missing labels before ending the turn.
- Cite each figure from `## Decisions` (or the relevant section) of the phase markdown, with a one-line caption saying what it shows.
