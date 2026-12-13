# Universal Agent Instructions — Autonomous HEP Analysis Framework

Harness-agnostic framework for HEP analysis built on open `AGENTS.md` / `SKILL.md` / MCP standards (`CLAUDE.md` is a symlink to this file). Runtime agents get their full contracts from `roles/*.md` and `skills/`; artifact details are in `docs/ARTIFACTS.md`; specs live in `.ai/`.

## Goal & Scope

- **Goal:** semi-autonomous, end-to-end analysis ending in a defensible, reproducible result. A run is done when its final `result` node (`RESULT.md` + `results.json`: value ± stat ± syst, systematics table, key plots, cited inputs) is approved.
- **Inputs:** ROOT files (local, glob, or remote URI) from any experiment. Data production (CMSSW/CRAB, Athena/PanDA, Gaudi/DIRAC) is out of scope.
- **Semi-autonomy:** humans decide at fixed gates (unblinding, any change after unblinding, amendments in `gated` mode); agents prepare those decisions and never route around them.

## Rules

1. **File-only communication:** every proposal, brief, plan, deliverable, review and ticket is a file in the active workspace; no hidden state across roles.
2. **Deterministic control plane:** only `orchestrator/state_machine/` changes node status (`pending` → `running` → [`awaiting_job`] → `tier1_gate` → `tier2_review` → `approved` | `regressed` | `halted_human_gate` | `failed`), enforces guardrails, invalidates downstream work and records provenance. Agents never edit statuses in `DAG_PLAN.yaml`.
3. **Grounding:** every cut, systematic, branching fraction or constant cites `[doc_id §section | table]`, `[repo:path#Lstart-Lend]`, `[PDG <edition> <pdgid>]` or a `DATA_PROFILE.md` measurement; never fabricate missing inputs or results (emit `Status: BLOCKED — <reason>`). Core references govern baselines unless a deviation is justified.
4. **Role boundaries:** roles and their MCP access are bound by `orchestrator/state_machine/roles.py` and `config/` (detail in `docs/ARTIFACTS.md`). Only `implementer` and `adversarial_reviewer` may spawn internal subagents; the reviewer should be a different model family.
5. **Physics integrity:** fixed seeds for stochastic steps; inter-phase quantities read from the producing phase, never re-derived; blinded nodes never touch blinded data; re-runs compare every changed number with the previous result; the analysis is frozen after unblinding.
6. **Reproducibility:** each analysis workspace has its own git repo and locked `pixi`/`uv` environment; all physics commands run through `hep-run` (long ones via `hep-run --detach`); results trace to a workspace commit, lock hash, input hashes, `orchestrator_version` and `harness_versions`.
