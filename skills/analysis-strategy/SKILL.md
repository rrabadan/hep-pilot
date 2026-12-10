---
name: analysis-strategy
description: How the Lead Architect turns research briefs into an analysis strategy in Pass 2 — a decision-led METHODOLOGY_SPEC.md with a quantitative feasibility estimate, plus a small DAG — instead of a compendium of values copied from the sources.
---

# Analysis Strategy Skill (Lead Architect, Pass 2)

The spec is a **strategy**: the decisions that shape the analysis and the reasoning behind them. It is not a copy of the reference analysis. Sources and repos stay the place where cut values, fit parameters and tables live; the spec points to them (`as [doc §section | table]`) and states only what is decided or different here. What does not belong is a table or list of values copied from a brief; cite the source instead.

## Required sections, in this order

### 1. Question and observable
What is searched for or measured, and the observable (a ratio to a normalisation channel, an absolute rate, a limit) with one line on why it is the robust choice.

### 2. Feasibility estimate (required, with the arithmetic shown)
Estimate the expected signal yield or sensitivity **now**, from sourced numbers, before any data exists:
- reference yield (a related, measured channel in the core note or library) × branching-fraction ratio × efficiency ratio × any other factor;
- every input labelled with its source (`[PDG <edition> <pdgid>]`, `[doc §…]`, or `[expert-prior: verify]` with a plausible range);
- the result as a range, then the **regime** it implies: observation, evidence, or upper limit.
State what the regime changes: the figure of merit to optimise (discovery significance or expected limit), the statistical method, how much the selection can afford to cut.

If a needed number is missing, look it up (use the `pdg` tool for every branching fraction, including those of the normalisation channel and of the decays that connect the two); if it still is not available, carry it as an assumption with a range. Never leave the estimate as `TBD`.

### 3. Decisions
One short entry per decision: **choice**, the alternative(s) considered, **why**, and the source. Cover at least: signal decay mode(s), normalisation channel, blinding, figure of merit, multivariate approach, how signal and backgrounds are modelled, statistical method. A choice that rests only on your own judgement is labelled `[expert-prior: verify]` and gets a verification item; it never becomes a baseline cut.

### 4. Deviations from the core reference
Only what changes relative to the core analysis, and why. Everything else: "unchanged, see [doc §section]". Where the core note and the reference repo disagree, say which governs and why.

### 5. Risks
The few things most likely to limit or kill the analysis (dominant backgrounds, a missing trigger or stripping line, a calibration that does not exist for this channel), each with what would resolve it. Separate what is known from what is not.

### 6. Systematics
Which uncertainties cancel in the observable and which remain. Names and the reason, not copied sizes.

### 7. Open items
Inputs that are missing (data, simulation, an index entry), each with who must supply it. Open items are not DAG nodes.

## Citations and numbers
- Every number used in section 2 or in a decision is cited. Branching fractions and constants come from the `pdg` tool, never from memory.
- Show arithmetic in one or two lines; do not bury it in prose.
- Where the briefs disagree with each other or with PDG, state the disagreement and which value you adopt.

## DAG
- 5–7 nodes, each a unit a reviewer can accept or reject. Typical shape: inputs and selection → efficiency → multivariate → fit and limit/measurement → systematics → result; put human gates at the first and last node only.
- Each node's description states its **acceptance criterion**, tied to a decision above (for example "efficiency ratio with uncertainty, computed as in decision D3").
- Deliverables are names relative to the node's own directory. A node never exists to wait for a human; if data is missing, that is an open item and the first node says what it needs.
