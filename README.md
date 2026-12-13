# hep-pilot — Autonomous HEP Analysis Framework

A harness-agnostic, deterministic control-plane framework for executing end-to-end High Energy Physics (HEP) analyses. Instead of relying on rigid, pre-filled analysis templates, agents dynamically synthesize methodology from an external `knowledgebase` MCP service (PageIndex, standard RAG, GraphRAG, or any custom literature database, with optional Planning ingestion of references from `ANALYSIS_INPUT.yaml`) and legacy reference codebases (`code_archaeology` MCPs such as GitHub / GitLab MCP), while a deterministic Python state machine manages the analysis DAG, verification gates, regression routing, and git provenance.

## Core Principles

- **Harness-Agnostic by Default:** Agent instructions, roles, and skills follow open standards (`AGENTS.md`, `SKILL.md`, and MCP), with `CLAUDE.md` symlinked to `AGENTS.md`. Any role can be routed to a different CLI/model family (`ClaudeCodeAdapter`, `GenericCLIAdapter`, or `MockAdapter`) via `config/harnesses.yaml`.
- **Deterministic Control Plane:** `orchestrator/state_machine/` owns DAG execution, dependency resolution, retries, cost/regression guardrails, downstream invalidation, and per-phase git commits—never an LLM.
- **Stateless, Scoped Sub-Agents:** Planning gathers literature synthesis, repo reverse-engineering, and data profiling in parallel to ephemeral sub-agents that return concise markdown briefs in `workspace/research_briefs/` and `workspace/DATA_PROFILE.md`.
- **Independent External MCP Ecosystem:** MCP servers are independent external projects registered in `config/mcp_servers.json` by `category` (`knowledgebase`, `code_archaeology`, `compute`, `custom`) and `access` (`read_only`, `read_write`), with dynamic tool discovery (`list_tools`).
- **Two-Tier Verification & Observability:** Every phase passes through a deterministic Tier-1 pass/fail checklist (failing nodes retry in `autonomous` mode or halt in `gated` mode); passing nodes always escalate to an independent Tier-2 `adversarial_reviewer` that can emit cross-phase `REGRESSION_TICKETS.md`.

## Repository Layout

```text
hep-pilot/
├── AGENTS.md                         # Universal root instructions (CLAUDE.md -> AGENTS.md)
├── pyproject.toml                    # Package metadata (`hep-pilot` CLI entrypoint)
├── config/
│   ├── harnesses.yaml                # Role -> adapter/model/cost + optional MCP overrides
│   ├── mcp_servers.json              # External independent MCP servers (knowledgebase, github/gitlab, compute)
│   └── thresholds.yaml               # Retry, regression, amendment, cost, and command-timeout guardrails
├── docs/
│   └── knowledgebase_contract.md     # Formal plugin contract for knowledgebase MCP servers
├── orchestrator/
│   ├── cli.py                        # `hep-pilot` CLI (`run`, `status`, `validate`)
│   ├── state_machine/                # Planning gather/synthesize, DAG loop, regression routing, git provenance
│   ├── harness_adapter/              # Harness adapters (`claude_code`, `generic_cli`, `mock_benchmark`, parsers)
│   ├── mcp_client.py                 # Category/access resolver, stdio/HTTP/SSE client, tool discovery
│   ├── decision_gate.py              # Tier-1 deterministic pass/fail checklist (`evaluate_tier1`)
│   ├── telemetry.py                  # Append-only JSONL loggers (`DECISION_LOG`, `provenance`), transcripts & hashing
│   └── schemas/                      # Pydantic v2 models (`config`, `planning`, `dag`, `artifacts`)
├── roles/                            # Harness-neutral system prompts per role
│   ├── lead_architect.md
│   ├── sub_literature_scout.md
│   ├── sub_code_archaeologist.md
│   ├── sub_data_profiler.md
│   ├── implementer.md
│   └── adversarial_reviewer.md
├── skills/                           # Portable `SKILL.md` packages + scripts/references
│   ├── literature-synthesis/
│   ├── repo-reverse-engineer/
│   ├── hep-stat-validation/
│   └── plot-inspection/
├── examples/
│   ├── z_mumu_benchmark/             # Synthetic Z -> mu+ mu- literature, reference repo, data, & ref MCP config
│   └── reference_mcp_servers/        # Optional reference MCP templates (not installed as framework deps)
├── tests/                            # Unit, MCP, skill, and end-to-end regression routing tests
└── workspace/                        # Default per-analysis git-tracked workspace
```

## Quickstart

Requires Python 3.12 or 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies into .venv
uv sync --python 3.13

# 2. Validate configuration files and resolved role->MCP bindings
uv run hep-pilot validate --config-dir config

# 3. Run the full test suite
uv run pytest -v

# 4. Run an offline end-to-end smoke test using an input manifest (with intentional defect + regression recovery)
uv run hep-pilot run \
  --input examples/z_mumu_benchmark/analysis_input.yaml \
  --mode autonomous \
  --adapter mock \
  --benchmark-defect \
  --workspace /tmp/hep-smoke-run

# 5. Inspect workspace DAG status & regression tickets
uv run hep-pilot status --workspace /tmp/hep-smoke-run
```

### Gated Execution & Resuming

Use `--mode gated` to pause automatically at nodes marked `human_gate: true` in `DAG_PLAN.yaml`, then resume after approval:

```bash
uv run hep-pilot run --goal "..." --mode gated --workspace /tmp/hep-run
uv run hep-pilot run --goal "..." --mode gated --workspace /tmp/hep-run \
  --resume --approve-gate final_plots
```

## Configuration

### Per-Analysis Input Manifest (`ANALYSIS_INPUT.yaml`)

Keep infrastructure settings (`config/`) separate from per-analysis scientific inputs by passing a YAML manifest via `--input <path>` (`--goal` becomes optional, or overrides the manifest's `goal` if both are passed). See [`examples/z_mumu_benchmark/analysis_input.yaml`](examples/z_mumu_benchmark/analysis_input.yaml) for a working example:

```yaml
analysis_name: cms_z_mumu_run3
goal: "Measure inclusive Z -> mu+ mu- fiducial cross section at 13.6 TeV"

references:
  core:
    - source: "./papers/CMS-AN-2023-001.pdf"   # local/shared PDF, inspire:<id>, arxiv:<id>, https://..., or doc_id
      doc_id: "CMS-AN-2023-001.pdf"            # optional alias if pre-indexed
      kind: "internal_note"                    # optional metadata passed to ingest_tool
      tags: ["z_mumu", "baseline"]             # tier ("core" / "broad") is added automatically
      notes: "Baseline muon cuts, mass window, and systematic model"
  broad:
    - source: "inspire:2643451"
      tags: ["pdg"]
      notes: "PDG Z pole mass and width"

reference_repos:
  - url: "https://gitlab.cern.ch/cms-analysis/smp/z-mumu-run3"
    provider: gitlab                           # github | gitlab | local
    ref: "v2.1.0"                              # branch, tag, or commit SHA
    focus: ["selection/", "scale_factors/"]
    notes: "Reference muon ID/ISO scale factors and binning"

datasets:
  - path: "/eos/cms/.../DoubleMuon.root"
    tree: "Events"
    notes: "Target ntuple tree"
```

During Planning Pre-Flight (`state_machine/prepare.py`), the orchestrator:
1. Snapshots the manifest to `workspace/ANALYSIS_INPUT.yaml` for git provenance.
2. If an enabled `knowledgebase` MCP server defines `ingest_tool` (e.g., `ingest_documents`), invokes it once before the gather step, following the formal [`docs/knowledgebase_contract.md`](docs/knowledgebase_contract.md) wire contract—passing local paths directly over `stdio`, auto-encoding local PDFs as `filename` + `content_base64` over `streamable_http`/`sse`, and passing `inspire:`/`arxiv:`/`https://` IDs/URLs directly. If no `ingest_tool` is configured, all references are assumed to exist in the knowledgebase already.
3. Writes resolved `doc_id`s, statuses, and local SHA-256 hashes to `workspace/INDEXED_REFERENCES.yaml`, and passes both `ANALYSIS_INPUT.yaml` and `INDEXED_REFERENCES.yaml` to the Lead Architect's plan step so read-only sub-agents query only verified targets.

### Analysis Environment (workspace root, `hep-run`, `hep-env`)

Set `environment:` in `ANALYSIS_INPUT.yaml` to give the analysis its own reproducible runtime (default `manager: none`):

```yaml
environment:
  manager: pixi            # pixi | uv | none
  channels: [conda-forge]
  dependencies: ["python>=3.12,<3.14", "numpy"]
  pypi_dependencies: ["uproot>=5"]
```

When `datasets` are declared (for the data profiler) or otherwise when the DAG starts, the orchestrator creates the standard project files at the workspace root (`pixi.toml` + `pixi.lock` + `.pixi/`, or `pyproject.toml` + `uv.lock` + `.venv/`) and installs them, so `cd <workspace> && pixi shell` works by hand; an existing manifest is never overwritten, so `--resume` keeps packages agents added. The workspace is its own git repo: the manifest and lock are committed, the materialized `.pixi/` or `.venv/` is not, and each `provenance.jsonl` entry records `env_lock_hash`.

Agents use two wrappers (the orchestrator puts them on `PATH` and sets `HEP_WORKSPACE`, `HEP_NODE_ID`, `HEP_ROLE`, `HEP_MAX_COMMAND_SECONDS`):

- `hep-run [--timeout S] <cmd...>`: runs `<cmd>` in the locked environment inside `phases/<node>/`, kills it after the timeout (default `guardrails.max_local_command_seconds`), and appends an audit record to `phases/<node>/commands.jsonl`.
- `hep-env add [--pypi] <pkg...>`: adds packages and updates the lock.

The default `implementer` is restricted to `Bash(hep-run:*)` and `Bash(hep-env:*)` via `allowed_tools`. This is an audit layer, **not a sandbox**: commands run as your user.

### Harnesses (`config/harnesses.yaml`)

Maps each of the 6 roles (`lead_architect`, `sub_literature_scout`, `sub_code_archaeologist`, `sub_data_profiler`, `implementer`, `adversarial_reviewer`) to an adapter (`claude_code`, `generic_cli`, or `mock`), model, CLI arguments, timeout, and token pricing. Assign `implementer` and `adversarial_reviewer` to different model families to avoid correlated blind spots.

- **Internal subagent policy (`allow_internal_subagents`):** Defaults to `false` on `lead_architect` and all `sub_*` roles (keeping the Planning gather step strictly inside `hep-pilot`, enforced via `--disallowedTools Agent,Task` on Claude Code, `HEP_ALLOW_INTERNAL_SUBAGENTS=0`, and prompt constraints) and `true` on `implementer` and `adversarial_reviewer`.
- **Structured usage/cost parsing (`output_format`):** Set `output_format: text | json | jsonl` for `generic_cli` harnesses (e.g., `json` for `gemini -p ... --output-format json`) so rolled-up token and cost usage—including any internal subagent turns—is parsed into OTel metrics and `max_total_cost_usd` guardrails instead of relying on character-length estimates.
- **Per-role MCP overrides:** `mcp_categories`, `mcp_servers`, and `mcp_max_access` can also be set per role in `config/harnesses.yaml`.

### Independent External MCP Servers (`config/mcp_servers.json`)

Default configuration expects independent external servers:
- `knowledgebase` (`category: knowledgebase`, `access: read_write`, `stdio`): any external literature retrieval MCP service backed by an existing database (PageIndex, standard RAG, GraphRAG, etc.). Exposes `read_only_tools` to `sub_literature_scout` and `adversarial_reviewer`, and optionally exposes `ingest_tool` (orchestrator-only) conforming to [`docs/knowledgebase_contract.md`](docs/knowledgebase_contract.md) so Planning Pre-Flight can index additional references listed in `ANALYSIS_INPUT.yaml`.
- `github` / `gitlab` (`category: code_archaeology`, `access: read_only`, `enabled: false` by default): harnesses inherit your globally configured GitHub/GitLab MCPs; flip `"enabled": true` for isolated/CI runs.
- `experiment-compute` (`category: compute`, `access: read_write`, `stdio` via `compute-mcp`, with `read_only_tools` scoped for `sub_data_profiler`)

Supported transports are `stdio` (with optional `cwd`), `streamable_http`, and `sse`. When a role has `max_access: read_only` and a matched server is `read_write`, `resolve_role_mcp_servers()` automatically applies `read_only_args` or restricts `allowed_tools` to `read_only_tools`—or skips the server if neither is defined.

For offline demos without external installations, use `--mcp-config examples/z_mumu_benchmark/mcp_servers.reference.json`.

## Agent Roles & Skills

| Role | Bound MCP Category (Access) | Skill | Output Contract |
| --- | --- | --- | --- |
| `lead_architect` | None (delegates) | — | plan step: `RESEARCH_REQUESTS.yaml`; synthesis step: `METHODOLOGY_SPEC.md` + `DAG_PLAN.yaml` |
| `sub_literature_scout` | `knowledgebase` (`read_only`) | `literature-synthesis` | `research_briefs/lit_<id>.md` |
| `sub_code_archaeologist` | `code_archaeology` (`read_only`) | `repo-reverse-engineer` | `research_briefs/rea_<id>.md` |
| `sub_data_profiler` | `compute` (`read_only`) | — | `DATA_PROFILE.md` |
| `implementer` | `compute` (`read_write`) | `hep-stat-validation` | Codes under `phases/<node>/` and runs bounded smoke tests / short jobs via `compute` MCP |
| `adversarial_reviewer` | `knowledgebase` + `code_archaeology` (`read_only`) | `plot-inspection` | `phases/<node>/REVIEW_<node>.md` + optional `REGRESSION_TICKETS.md` |

## Verification, Observability & Provenance

- **Tier-1 Pass/Fail Checklist (`orchestrator/decision_gate.py`):** Deterministically checks implementer exit status, deliverable existence/non-emptiness/freshness, `BLOCKED` markers, current-attempt `hep-run` / `smoke_test.log` evidence, and blinding violations (`commands.jsonl`):
  - **Pass (`confidence=1.0`):** Always reviewed by Tier-2 `adversarial_reviewer` (with any advisory findings such as missing citations or `closure_pull >= 2.0` attached).
  - **Fail (`confidence=0.0`):** Automatic retry (`autonomous`) or halt at human gate (`gated`).
  - **Blinding violation:** Immediate halt at human gate regardless of mode.
- **Regression Invalidation:** When `adversarial_reviewer` opens a ticket targeting an upstream node, `orchestrator/state_machine/` moves the target node and all transitive downstream `phases/<node>` directories into `.invalidated/<timestamp>_<ticket_id>/`, resets them to `pending`, and passes the open ticket to the target node's next `WorkspaceContext`.
- **Observability:** Writes append-only `DECISION_LOG.jsonl` and `provenance.jsonl` ledgers, per-turn transcripts under `logs/` with token counts and per-turn USD cost, and per-phase git commits inside the workspace.

## Planned TODOs

- **Async Batch / Grid Job Handoff (`JOB_HANDLE.yaml` / `awaiting_job`):** Add deterministic polling of long-running Slurm/HTCondor/PanDA/CRAB jobs in `orchestrator/state_machine/` via `McpToolClient` so `implementer` can hand off production jobs without keeping an LLM session open.
- **Shared Runtime Image (CVMFS / grid):** Let the workspace `pixi.lock` drive an image built by user CI and published to `unpacked.cern.ch`, with image tag derived from the lock hash. Add an `environment.image` / `environment.publish` manifest block, pluggable `bwrap`/`apptainer` sandbox backends for `hep-run`, and a pre-submit check that the image for the current lock exists on CVMFS before grid/Condor jobs are submitted.
