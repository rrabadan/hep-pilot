---
name: research-planning
description: How the Lead Architect plans the research requests of the plan step — which queries are worth a sub-agent, keeping queries neutral, separating its own priors from what scouts are asked, and recognising when the analysis has no precedent.
---

# Research Planning Skill (Lead Architect, plan step)

Use this skill when writing `RESEARCH_REQUESTS.yaml`. Every query you write costs a sub-agent turn and its answer feeds the spec, so write fewer, sharper queries.

## 1. Check the catalogue before you query
Read `LIBRARY_CATALOG.md` first. For each topic you want answered:
- A catalogue document plausibly covers it → write a query for it.
- Nothing in the catalogue plausibly covers it (an external input such as PDG values, a channel nobody indexed) → **do not** spend a scout. Add a `missing_sources` entry instead.
- Unsure → one exploration query (empty `pinned_refs`) is fine; do not write several variants of it.

`pinned_refs` are a **starting point, not a boundary**. You choose them from titles, abstracts and the section outline of the core documents, without reading them. Scouts read the pins first, say per question whether the pins answered it, and widen the search on their own (library search, citations, up to three extra documents) when they did not. So:
- Pin a query to the core note when the outline shows a section for it (selection, fit, systematics, backgrounds); name that section in the query.
- For a question the core note covers only partly or not at all (statistical method, analogous channels, inputs for a surrogate expectation), still pin where you would look first, and write the query so it stands alone. Use empty `pinned_refs` only when you have no idea where it is.
- Do not pin a document just because the title matches a keyword; an unread guess steers the scout, so say in the query why you expect the answer there.

### Shape your queries: one for extraction, one per open question
- **Extraction query** (one per section of the core note): the whole section is read once and everything it states is reported. Pin it to that document and name the section. Keep these broad; splitting a section makes several scouts re-read the same pages.
- **Atomic query** (one per question you expect the core note to answer only partly or not at all): a single question with one or two `required_outputs`. Its main job is the library-wide search. Always include targeted background queries covering **peaking, hadron/muon mis-ID (cross-feed), and partially reconstructed** backgrounds (not only combinatorial) plus any dedicated simulation samples they require. Other examples that deserve one: a systematic the note does not quantify, the choice between asymptotic formulas and toys, a mass window or trigger line for a different charmonium state, an efficiency factor the note folds into another one.
- Do not bundle an open question into an extraction query. A scout that has a section to extract spends its effort there, and the open item gets one hurried search.
- Rule of thumb: an extraction query has four to ten required outputs, an atomic query one or two. If an atomic query needs "and" to state its question, split it.

## 2. Keep queries neutral
Scouts must report what the sources say, not confirm what you expect. A query states the **question and the quantities wanted**, never your expected answer.
- Bad: "Verify the ratio B(ψ(2S)X)/B(J/ψX) is about 0.5–0.6 and that ψ(2S)→J/ψππ is the dominant background."
- Good: "Report measured B(B→ψ(2S)X) and B(B→J/ψX) for the same X, with uncertainties and the source table."

Put your own expectations in `architect_priors` (a list of strings in `RESEARCH_REQUESTS.yaml`). Scouts are not given that field. You and the synthesis step read it back when weighing what the briefs found. Label each prior `[expert-prior: verify]`, and give a query or `missing_sources` entry that would verify it. A named textbook method or theorem (Wilks' theorem, the CLs construction) is `[standard-method]`: it needs no query and no `missing_sources` entry. The label never covers a number, a threshold or a claim about this analysis. A prior never becomes a baseline cut until a source confirms it.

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
- Always list explicit file paths or globs in `data_paths` matching the exact subset to profile (e.g. `<dir>/*magdown_2018*.root`), not bare parent directories with a year/polarity/sample filter left only in `notes`.
- Authoritative blinding rules declared in `ANALYSIS_INPUT.yaml` (`blinding_rules` / `blinded`) are injected directly into the profiler's assignment by the orchestrator; `data_profile_request.notes` may only tighten them, never loosen them.
- Archaeology queries name the file or feature to read (`target_hints`) and the `focus` area; do not ask for the whole repository.

## 6. YAML
Always double-quote free-text values. Unquoted text containing `: ` (for example `[expert-prior: verify]`) makes the file invalid. The orchestrator parses and schema-validates `RESEARCH_REQUESTS.yaml` immediately after the plan step, so do not run shell commands to check it.
