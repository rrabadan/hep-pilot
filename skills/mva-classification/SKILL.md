---
name: mva-classification
description: How to train, validate, and optimise a HEP MVA classifier (pre-MVA data/MC reweighting, sWeighted control-channel checks, out-of-fold evaluation, overtraining and mass-sculpting diagnostics, and sideband-extrapolated FoM background estimation).
---

# MVA Classification Skill

Use this skill when implementing or auditing a multivariate classifier node (`mva` / BDT / NN). Follow `METHODOLOGY_SPEC.md` for `[hard]` constraints (blinding boundaries, predefined comparison metric, inter-phase contract) and `skills/hep-plotting/SKILL.md` for all diagnostic plots.

## 1. Inputs, reweighting & proxies
- **Pre-MVA data/MC reweighting:** Train and evaluate on data/MC-reweighted signal MC using weights derived upstream on a control/normalisation channel before MVA training. Never train on uncorrected MC and defer reweighting to a post-MVA efficiency node.
- **Signal proxy check:** When a high-statistics control/normalisation channel is available in visible data, include a comparison against sWeighted control data (or reweighted vs. unweighted MC) among the **Alternatives Tested** variants to verify that training does not exploit MC-only mis-modelling.
- **Background proxy:** Take background from visible sidebands strictly outside any blinded window (`[hard]` boundaries); check sideband composition for peaking or partially reconstructed leakage.
- **Feature hygiene:** Exclude the fit/invariant-mass variable and strongly mass-correlated variables (or explicitly benchmark mass-decorrelation such as uBoost, adversarial/DisCo penalties, or feature pruning). Show multi-panel data/MC control-channel comparisons for all top input features before training.

## 2. Cross-validation, variants & diagnostics
- **Out-of-fold scoring:** Use `StratifiedKFold` (or equivalent $k$-fold CV) with a fixed seed so every event is scored strictly out-of-fold; never evaluate ROC, efficiencies, or FoM on training folds.
- **Required variants:** Benchmark the `[baseline]` classifier against **at least 1 concrete alternative** (e.g., model family/regularisation, feature set, reweighting/sWeight proxy, or mass-decorrelation) on identical folds, fixed seeds, and the spec's predefined metric with fold or bootstrap uncertainties. Log every variant tried in **Alternatives Tested**.
- **Overtraining & mass sculpting:** Verify train-vs-test score consistency (KS/AUC gap per fold) and check classifier efficiency vs. invariant mass in sidebands and signal MC across candidate working points (quantifying sculpting, e.g., correlation or JS divergence).

## 3. Working-point (FoM) optimisation
- Scan the spec's figure of merit (e.g., Punzi $S/(a/2 + \sqrt{B})$ or $S/\sqrt{S+B}$) vs. classifier threshold with uncertainties and mark the adopted working point.
- **Background $B(t)$ estimation:** Never estimate signal-region background $B(t)$ by multiplying an inclusive sideband count by a single flat global background efficiency $\varepsilon_b$, unless mass-independence of the classifier response is empirically proven across the full mass range. Instead, at each scan threshold $t$ (or across the scan grid), fit or extrapolate the visible sideband mass distribution into the signal window with its fit/statistical uncertainty and verify that sculpting does not distort the extrapolation.

## 4. Reviewer audit checklist
When auditing an MVA node, verify:
1. Data/MC reweighting was derived and applied upstream of MVA training (not deferred post-MVA).
2. An sWeight / reweighting proxy variant was evaluated where a control channel exists, and ≥1 concrete alternative was benchmarked on identical folds/seeds and the predefined metric.
3. Out-of-fold scoring, overtraining checks, and mass-sculpting checks were run and plotted.
4. Expected background $B(t)$ in the FoM scan used threshold-dependent sideband fits/extrapolation rather than an unverified flat $\varepsilon_b$.
