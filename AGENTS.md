# Universal Agent Instructions — Autonomous HEP Analysis Framework

This repository implements a harness-agnostic autonomous High Energy Physics (HEP) analysis framework governed by the open Agentic AI Foundation (`AGENTS.md` / `SKILL.md`) and Model Context Protocol (MCP) standards. (`CLAUDE.md` is a symlink to this file.)

## 1. Core Architectural Rules

1. **File-Only Inter-Agent Communication:** Agents never pass hidden conversational state across roles. Every proposal, brief, plan, deliverable, review, and regression ticket MUST be written to the versioned workspace files under `workspace/` (or the active `--workspace` directory).
2. **Deterministic Control Plane:** Only `orchestrator/state_machine/` transitions DAG node states (`pending` -> `running` -> `tier1_gate` -> `tier2_review` -> `approved` | `regressed`), enforces retry/cost guardrails, invalidates downstream artifacts, and records git provenance. Agents MUST NOT manually edit node statuses inside `DAG_PLAN.yaml` unless acting as the Lead Architect in the synthesis step of Planning.
3. **External Grounding & Exact Citations:**
   - Every cut threshold, systematic uncertainty model, branching ratio, or physics constant in `METHODOLOGY_SPEC.md` and phase deliverables MUST cite either a `knowledgebase` document (`[doc_id §section | table]`), a reverse-engineered reference implementation (`[repo:path#Lstart-Lend]`), a PDG value looked up through a `pdg` MCP server (`[PDG <edition> <pdgid>]`), or a verified `DATA_PROFILE.md` measurement.
   - Distinguish pinned **Core References** (`tier: core`) from **Broad Literature** (`tier: broad`). Core References govern baseline selections unless explicitly justified in `DECISION_LOG.jsonl`.
4. **Role & Tool Boundaries:**
   MCP servers are independent external projects registered in `config/mcp_servers.json` by `category` (`knowledgebase`, `code_archaeology`, `compute`, `custom`) and `access` (`read_only`, `read_write`), and bound dynamically to roles:
   - `lead_architect`: Synthesizes `RESEARCH_REQUESTS.yaml` (plan step), `METHODOLOGY_SPEC.md` + `DAG_PLAN.yaml` (synthesis step), and mid-run `## Amendment <N>` updates (amend step on `NEEDS_AMENDMENT`). Uses no knowledgebase/code/compute MCP servers directly and delegates exploration to ephemeral sub-agents; the only server it may be bound to is a read-only `pdg` constants server (explicit `mcp_servers: [pdg]` in `harnesses.yaml`).
   - `sub_literature_scout`: Uses `knowledgebase` MCP servers (read-only over an existing literature store — PageIndex, standard RAG, GraphRAG, etc.) + `literature-synthesis` skill; writes `research_briefs/lit_<id>.md`.
   - `sub_code_archaeologist`: Uses `code_archaeology` MCP servers (read-only, e.g., GitHub / GitLab MCP) + `repo-reverse-engineer` skill; writes `research_briefs/rea_<id>.md`.
   - `sub_data_profiler`: Uses `compute` MCP servers restricted to `read_only` access to inspect ntuples & compute environment; writes `DATA_PROFILE.md`.
   - `implementer`: Owns **both** coding (writing analysis code/configs under `workspace/phases/<node>/` and shared cross-phase helpers under `workspace/src/`) and execution (smoke tests and short/interactive physics runs run locally through `hep-run` inside the analysis environment at the workspace root (`pixi.toml`/`pyproject.toml` plus its lock), evolving packages via `hep-env`; long jobs for batch/grid systems such as HTCondor, Slurm, PanDA or CRAB go through `compute` MCP servers with `read_write` access, see the `JOB_HANDLE.yaml` TODO below) + `hep-stat-validation` skill; physics execution MUST NOT use ad-hoc shells outside `hep-run`. Outputs code, smoke-test logs, outputs, and plots into `workspace/phases/<node>/`.
   - `adversarial_reviewer`: Uses `knowledgebase` and `code_archaeology` MCP servers (read-only) + `plot-inspection` skill; writes `workspace/phases/<node>/REVIEW_<node>.md` and appends structured tickets to `workspace/REGRESSION_TICKETS.md` when upstream defects are detected. Prefer a different model family from `implementer`.
   - **Internal subagent policy:** `lead_architect` and all `sub_*` roles run with `allow_internal_subagents: false` (Planning gather step and multi-role orchestration stay strictly inside `orchestrator/state_machine/`). Only `implementer` and `adversarial_reviewer` default to `allow_internal_subagents: true` inside their single assigned DAG node, with rolled-up token/cost accounting via `output_format` (`json`/`jsonl`).

## 2. Workspace Artifact Contracts

- `ANALYSIS_INPUT.yaml`: Snapshot of the user-provided `--input` manifest (goal, `references.core`/`broad`, `reference_repos`, `datasets` with optional `blinded: true` / `blinded_view`, where blinded `path` values are redacted to `"<blinded>"` inside the workspace; use absolute paths for blinded datasets).
- `INDEXED_REFERENCES.yaml`: Planning Pre-Flight mapping from `ANALYSIS_INPUT.yaml` references to resolved `doc_id`s (via any configured `knowledgebase` `ingest_tool`).
- `RESEARCH_REQUESTS.yaml`: Structured queries from Lead Architect plan step for parallel sub-agents.
- `research_briefs/lit_<id>.md`, `research_briefs/rea_<id>.md`: Scoped markdown briefs with exact citations and formulas.
- `DATA_PROFILE.md`: Target dataset schema, branches, event counts, and available software stack (covers visible data and declared `blinded_view` paths only when blinding is active).
- `METHODOLOGY_SPEC.md`: Citation-backed physics analysis design (and append-only `## Amendment <N>` sections from validated mid-run amendments; frozen against autonomous upstream changes once unblinding starts).
- `DAG_PLAN.yaml`: Directed acyclic graph of analysis phases (`id`, `name`, `description`, `depends_on`, `deliverables`, `human_gate`, optional `requires_unblinded_data`, `status`). Any node with `requires_unblinded_data: true` must set `human_gate: true` and halts in every execution mode until approved.
- `REGRESSION_TICKETS.md`: Structured cross-phase defect tracker (`## Ticket <TICKET_ID>` blocks with `status: open|resolved`, `source_node`, `target_node`, `severity` (informational), `invalidates_outputs: true|false` (defaults to `true` when omitted, triggering full invalidation), `summary`, `evidence`, `requested_fix`).
- `DECISION_LOG.jsonl`: Append-only scientific decision & verification ledger.
- `provenance.jsonl`: Append-only artifact lineage (`timestamp`, `node_id`, `git_commit`, `data_hashes`, `artifact_hashes`, `command`, `status`).
- `phases/<node>/JOB_HANDLE.yaml` *(TODO — planned)*: Async batch/grid job handoff contract (`server`, `job_id`, `poll_tool`, `logs_tool`, `poll_args`) so `orchestrator/state_machine/` can transition to `awaiting_job` and poll Slurm/HTCondor/PanDA/CRAB jobs deterministically without keeping an LLM session open.
