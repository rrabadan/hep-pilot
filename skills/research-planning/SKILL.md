---
name: research-planning
description: How the Lead Architect plans Pass 1 research requests — which queries are worth a sub-agent, keeping queries neutral, separating its own priors from what scouts are asked, and recognising when the analysis has no precedent.
---

# Research Planning Skill (Lead Architect, Pass 1)

Use this skill when writing `RESEARCH_REQUESTS.yaml`. Every query you write costs a sub-agent turn and its answer feeds the spec, so write fewer, sharper queries.

## 1. Check the catalogue before you query
Read `LIBRARY_CATALOG.md` first. For each topic you want answered:
- A catalogue document plausibly covers it → write a query for it.
- Nothing in the catalogue plausibly covers it (an external input such as PDG values, a channel nobody indexed) → **do not** spend a scout. Add a `missing_sources` entry instead.
- Unsure → one exploration query (empty `pinned_refs`) is fine; do not write several variants of it.

Scouts may follow citations in the library (`get_references`, `get_citations`), so one exploration query can reach related papers.

Pin a query to the core note when the answer is in it (selection, fit, systematics, backgrounds). Use empty `pinned_refs` only for questions the core note cannot answer.

## 2. Keep queries neutral
Scouts must report what the sources say, not confirm what you expect. A query states the **question and the quantities wanted**, never your expected answer.
- Bad: "Verify the ratio B(ψ(2S)X)/B(J/ψX) is about 0.5–0.6 and that ψ(2S)→J/ψππ is the dominant background."
- Good: "Report measured B(B→ψ(2S)X) and B(B→J/ψX) for the same X, with uncertainties and the source table."

Put your own expectations in `architect_priors` (a list of strings in `RESEARCH_REQUESTS.yaml`). Scouts are not given that field. You and Pass 2 read it back when weighing what the briefs found. Label each prior `[expert-prior: verify]`, and give a query or `missing_sources` entry that would verify it. A prior never becomes a baseline cut until a source confirms it.

## 3. Recognise a new topic
The analysis may have no precedent. Treat it as new when `novel_channel: true` is set in `ANALYSIS_INPUT.yaml`, or when the goal reads like "Search for…", "Observation of…" or "First measurement of…" of a channel the library does not cover.
- Do not list prior measurements or searches of the signal itself as missing: no precedent is the premise, not a gap.
- Plan a **surrogate expectation** instead (for example scaling a related, measured decay), labelled `[expert-prior: verify]`, with queries for the inputs the scaling needs.
- If the goal is ambiguous, state your assumption in `architect_priors` and carry on.

## 4. `missing_sources` rules
- If a `pdg` tool is available to you, look PDG constants and branching fractions up yourself (`find_particle` first, then `get_property` / `list_branching_fractions`) and cite `[PDG <edition> <pdgid>]`. They are never a missing source. `get_measurements` returns INSPIRE ids you can use to point a scout at the underlying papers. Report ambiguous entries (`ambiguous: true`) in full, never pick one silently.
- Only for sources that plausibly exist but are not in the library (normalization-channel and background-channel measurements; PDG values only when no `pdg` tool is available).
- `hint` is a title or identifier from memory: it is unverified, never present it as a citation.
- Do not list anything the core note already provides.

## 5. Data and repositories
- No datasets declared: leave `data_paths` empty and say so in `notes`. Do not ask the profiler to search the filesystem for data.
- Archaeology queries name the file or feature to read (`target_hints`) and the `focus` area; do not ask for the whole repository.

## 6. YAML
Always double-quote free-text values. Unquoted text containing `: ` (for example `[expert-prior: verify]`) makes the file invalid.
