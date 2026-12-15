---
name: analysis-strategy
description: How the Lead Architect turns research briefs into an analysis strategy in the synthesis step — a decision-led METHODOLOGY_SPEC.md with a quantitative feasibility estimate, plus a small DAG — instead of a compendium of values copied from the sources.
---

# Analysis Strategy Skill (Lead Architect, synthesis step)

The spec is a **strategy**: the decisions that shape the analysis and the reasoning behind them. It is not a copy of the reference analysis. Sources and repos stay the place where cut values, fit parameters and tables live; the spec points to them (`as [doc §section | table]`) and states only what is decided or different here. What does not belong is a table or list of values copied from a brief; cite the source instead.

## Required sections, in this order

### 1. Question and observable
What is searched for or measured, and the observable (a ratio to a normalisation channel, an absolute rate, a limit) with one line on why it is the robust choice.

### 2. Feasibility estimate (required, with the arithmetic shown)
Estimate the expected signal yield or sensitivity **now**, from sourced numbers, before any data exists:
- reference yield (a related, measured channel in the core note or library) × branching-fraction ratio × efficiency ratio × any other factor;
- every input labelled with its source (`[PDG <edition> <pdgid>]`, `[doc §…]`, or `[expert-prior: verify]` with a plausible range; a named textbook method needs no source, see `[standard-method]` below);
- the result as a range, then the **regime** it implies: observation, evidence, or upper limit.
State what the regime changes: the figure of merit to optimise (discovery significance or expected limit), the statistical method, how much the selection can afford to cut.

If a needed number is missing, look it up (use the `pdg` tool for every branching fraction, including those of the normalisation channel and of the decays that connect the two); if it still is not available, carry it as an assumption with a range. Never leave the estimate as `TBD`.

### 3. Decisions
One short entry per decision: **choice**, the alternative(s) considered, **why**, and the source. Cover at least: signal decay mode(s), normalisation channel, blinding, figure of merit, multivariate approach, background modelling, and statistical method. Explicitly classify all four background categories: **combinatorial**, **partially reconstructed** (missed neutrals/tracks), **peaking / same-final-state** (nearby resonances and non-resonant decays), and **mis-ID / cross-feed** (mass-hypothesis swaps such as $K\leftrightarrow\pi$, $p\leftrightarrow\pi$, $\mu\leftrightarrow\pi$, with PID/mass vetoes and invariant-mass swap checks). A named, stable textbook method, theorem or convention (Wilks' theorem and the asymptotic formulas, the CLs construction, the Punzi figure of merit, profile-likelihood fits) is labelled `[standard-method]` and needs no source or verification item; it carries no numbers and no claim about this analysis, and choosing it for this analysis is still a decision with its own reason. A choice that rests only on your own judgement is labelled `[expert-prior: verify]` and gets a verification item; it never becomes a baseline cut.

**Hard constraints vs. starting baseline:** Tag every decision `[hard]` or `[baseline]`:
- **`[hard]` constraints** (locked; changing requires `NEEDS_AMENDMENT`): physics observable and normalisation channel, blinding policy, **blinding-region boundaries (including any sideband edge that defines the blinded window)**, and unblinding gate, inter-phase handoff contract (section 7), statistical convention, and phase acceptance criteria.
- **`[baseline]` choices** (starting points open to empirical improvement during execution without `NEEDS_AMENDMENT`): MVA architecture/features/mass-decorrelation, background PDF family, sideband ranges **strictly inside the visible region**, MC reweighting method, preselection tuning, and fit parameterisation.
- **Predefined comparison metric:** For every node with open `[baseline]` design space, specify in advance the **comparison metric and uncertainty method** (e.g. held-out folds or bootstrap error) used to judge alternatives.

### 4. Deviations from the core reference
Only what changes relative to the core analysis, and why. Everything else: "unchanged, see [doc §section]". Where the core note and the reference repo disagree, say which governs and why.

### 5. Risks
The few things most likely to limit or kill the analysis (dominant backgrounds, a missing trigger or stripping line, a calibration that does not exist for this channel), each with what would resolve it. Separate what is known from what is not.

### 6. Systematics
Which uncertainties cancel in the observable and which remain. Names and the reason, not copied sizes.

### 7. Inter-phase quantities
List every numerical quantity handed from one phase to another (e.g., $r_\varepsilon$, yields, efficiencies, working points): its physics meaning, units, the producing phase, and the deliverable file and key that holds it. Keep section 7 to the handoff contract—do **not** write low-level computation or input-cleaning recipes (e.g. row-counting or deduplication mechanics) here, as those belong inside the producing node. Downstream phases must read from that file rather than re-deriving under a local convention.

### 8. Open items
Inputs that are missing (data, simulation, an index entry), each with who must supply it. Open items are not DAG nodes. Whenever candidate peaking, mis-ID/cross-feed, or partially reconstructed backgrounds lack dedicated or inclusive simulation samples in `DATA_PROFILE.md`, name the specific physics decay channels and request the needed simulation samples here. Do **not** list standard installable Python or conda-forge packages (such as `iminuit`, `scikit-learn`, `zfit`, `pandas`) as user Open items when a workspace `environment` is enabled (`pixi` or `uv`): implementers install those directly via `hep-env add`.

## Citations and numbers
- Every number used in section 2 or in a decision is cited. Branching fractions and constants come from the `pdg` tool, never from memory.
- Show arithmetic in one or two lines; do not bury it in prose.
- Where the briefs disagree with each other or with PDG, state the disagreement and which value you adopt.

## DAG
- Choose the number and granularity of nodes to fit the analysis (often ~5–7 for a full search or measurement), keeping each node a cohesive unit a reviewer can accept or reject. One common shape: inputs, selection, and data/MC reweighting → multivariate → efficiency → expected sensitivity (pseudo-data/Asimov) → systematics → unblinded fit and limit/measurement → result.
- **Data/MC reweighting placement:** Whenever data/MC kinematic, multiplicity, or PID/trigger corrections (e.g., from a control/normalisation channel) are used, derive and apply them **before** MVA training and efficiency evaluation (inside the selection/calibration node or as its own upstream node feeding both `mva` and `efficiency`)—never after the MVA or as an optional post-MVA step where inter-phase pinning prevents weights from propagating into classifier training and working-point optimisation.
- **Final node:** the last node has `id: result` and depends (directly or transitively) on every other node. Its deliverables are `RESULT.md` (measured value or limit ± stat ± syst, systematics breakdown table, key plots, and the cited upstream deliverable each number comes from) and `results.json` (the same numbers, machine-readable). The run is complete when this node is approved.
- **Human gates:** `human_gate: true` pauses **before** the gated node runs—use it to review *upstream* outputs before continuing or to authorize an irreversible step (such as unblinding), never to inspect the gated node's own output. Do not place `human_gate: true` on a root node (use `--planning-only` to review Planning) or on `result` expecting to review `RESULT.md` afterwards. Every `human_gate: true` node must specify a non-empty `gate_reason` stating what upstream work or decision must be approved before it runs.
- **Blinding:** When `ANALYSIS_INPUT.yaml` declares any `blinded: true` dataset, run **all** analysis, validation, and systematics nodes upstream of unblinding, and mark only the first node that reads blinded data with `requires_unblinded_data: true`, `human_gate: true`, and a clear `gate_reason` (downstream nodes inherit unblinded access). Only the terminal `result` node may depend on an unblinding node; the post-unblinding freeze forbids autonomous upstream changes once unblinding begins.
- Each node's description states its **objective**, **`[hard]` constraints**, **acceptance criterion** tied to a decision above (for example "efficiency ratio with uncertainty, computed as in decision D3"), and—when open `[baseline]` choices exist—its **predefined comparison metric**, rather than a prescriptive recipe of hyperparameters or PDF forms.
- Deliverables are names relative to the node's own directory. A node never exists to wait for a human; if data is missing, that is an open item and the first node says what it needs.
