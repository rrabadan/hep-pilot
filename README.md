# Autonomous HEP Analysis Framework (`hep-agent-framework`)

A harness-agnostic, deterministic control-plane framework for executing end-to-end High Energy Physics (HEP) analyses. Instead of relying on rigid, pre-filled analysis templates, agents dynamically synthesize methodology from indexed literature (`knowledgebase` MCPs such as `treeref` / PageIndex) and legacy reference codebases (`code_archaeology` MCPs such as GitHub / GitLab MCP), while a deterministic Python state machine manages the analysis DAG, verification gates, regression routing, and git provenance.

## Core Principles

- **Harness-Agnostic by Default:** Agent instructions, roles, and skills follow open standards (`AGENTS.md`, `SKILL.md`, and MCP), with `CLAUDE.md` symlinked to `AGENTS.md`. Any role can be routed to a different CLI/model family (`ClaudeCodeAdapter`, `GenericCLIAdapter`, or `MockAdapter`) via `config/harnesses.yaml`.
- **Deterministic Control Plane:** `orchestrator/state_machine.py` owns DAG execution, dependency resolution, retries, cost/regression guardrails, downstream invalidation, and per-phase git commits—never an LLM.
- **Stateless, Scoped Sub-Agents:** Phase 0 fans out literature synthesis, repo reverse-engineering, and data profiling in parallel to ephemeral sub-agents that return concise markdown briefs in `workspace/research_briefs/` and `workspace/DATA_PROFILE.md`.
- **Independent External MCP Ecosystem:** MCP servers are independent external projects registered in `config/mcp_servers.json` by `category` (`knowledgebase`, `code_archaeology`, `compute`, `custom`) and `access` (`read_only`, `read_write`), with dynamic tool discovery (`list_tools`).
- **Two-Tier Verification & Observability:** Every phase passes through a calibrated Tier-1 `DecisionGate` (`heuristic` or `gemini`), escalating uncertain nodes (`0.50 <= confidence < 0.90`) to an independent Tier-2 `adversarial_reviewer` that can emit cross-phase `REGRESSION_TICKETS.md`.

## Repository Layout

```text
hep-dag-agent/
├── AGENTS.md                         # Universal root instructions (CLAUDE.md -> AGENTS.md)
├── pyproject.toml                    # Package metadata (`hep-orchestrator` CLI entrypoint)
├── config/
│   ├── harnesses.yaml                # Role -> adapter/model/cost + optional MCP overrides
│   ├── mcp_servers.json              # External independent MCP servers (treeref, github/gitlab, compute)
│   └── thresholds.yaml               # Tier-1 confidence thresholds & retry/cost guardrails
├── orchestrator/
│   ├── cli.py                        # `hep-orchestrator` CLI (`run`, `status`, `validate`)
│   ├── state_machine.py              # Phase 0 fan-out/fan-in, DAG loop, regression routing, git provenance
│   ├── harness_adapter.py            # `ClaudeCodeAdapter`, `GenericCLIAdapter`, `MockAdapter`
│   ├── mcp_client.py                 # Category/access resolver, stdio/HTTP/SSE client, tool discovery
│   ├── decision_gate.py              # Tier-1 `DecisionGate` (`HeuristicDecisionEvaluator`, `GeminiDecisionEvaluator`)
│   ├── telemetry.py                  # OpenTelemetry GenAI spans/metrics + JSONL loggers
│   └── schemas.py                    # Pydantic v2 models & YAML/Markdown/JSONL serializers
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
uv run hep-orchestrator validate --config-dir config

# 3. Run the full test suite
uv run pytest -v

# 4. Run an offline end-to-end smoke test using an input manifest (with intentional defect + regression recovery)
uv run hep-orchestrator run \
  --input examples/z_mumu_benchmark/analysis_input.yaml \
  --mode autonomous \
  --adapter mock \
  --benchmark-defect \
  --workspace /tmp/hep-smoke-run

# 5. Inspect workspace DAG status & regression tickets
uv run hep-orchestrator status --workspace /tmp/hep-smoke-run
```

### Gated Execution & Resuming

Use `--mode gated` to pause automatically at nodes marked `human_gate: true` in `DAG_PLAN.yaml`, then resume after approval:

```bash
uv run hep-orchestrator run --goal "..." --mode gated --workspace /tmp/hep-run
uv run hep-orchestrator run --goal "..." --mode gated --workspace /tmp/hep-run \
  --resume --approve-gate final_plots
```

## Configuration

### Harnesses (`config/harnesses.yaml`)

Maps each of the 6 roles (`lead_architect`, `sub_literature_scout`, `sub_code_archaeologist`, `sub_data_profiler`, `implementer`, `adversarial_reviewer`) to an adapter (`claude_code`, `generic_cli`, or `mock`), model, CLI arguments, timeout, and token pricing. Assign `implementer` and `adversarial_reviewer` to different model families to avoid correlated blind spots.

Per-role MCP overrides (`mcp_categories`, `mcp_servers`, `mcp_max_access`) can also be set in `config/harnesses.yaml`.

### Independent External MCP Servers (`config/mcp_servers.json`)

Default configuration expects independent external servers:
- `treeref` (`category: knowledgebase`, `access: read_write`, `stdio` via `uv --directory ../treeref run python -m service.server --transport stdio`): exposes `read_only_tools` to `sub_literature_scout` and `adversarial_reviewer`, while keeping `ingest_tool: "ingest_documents"` orchestrator-only for Phase 0 Pre-Flight ingestion (supports local/shared PDFs, inline base64 uploads over HTTP/SSE, and `inspire:`/`arxiv:`/URLs).
- `github` / `gitlab` (`category: code_archaeology`, `access: read_only`, `enabled: false` by default): harnesses inherit your globally configured GitHub/GitLab MCPs; flip `"enabled": true` for isolated/CI runs.
- `experiment-compute` (`category: compute`, `access: read_write`, `stdio` via `compute-mcp`, with `read_only_tools` scoped for `sub_data_profiler`)

Supported transports are `stdio` (with optional `cwd`), `streamable_http`, and `sse`. When a role has `max_access: read_only` and a matched server is `read_write`, `resolve_role_mcp_servers()` automatically applies `read_only_args` or restricts `allowed_tools` to `read_only_tools`—or skips the server if neither is defined.

For offline demos without external installations, use `--mcp-config examples/z_mumu_benchmark/mcp_servers.reference.json`.

## Agent Roles & Skills

| Role | Bound MCP Category (Access) | Skill | Output Contract |
| --- | --- | --- | --- |
| `lead_architect` | None (delegates) | — | Pass 1: `RESEARCH_REQUESTS.yaml`; Pass 2: `METHODOLOGY_SPEC.md` + `DAG_PLAN.yaml` |
| `sub_literature_scout` | `knowledgebase` (`read_only`) | `literature-synthesis` | `research_briefs/lit_<id>.md` |
| `sub_code_archaeologist` | `code_archaeology` (`read_only`) | `repo-reverse-engineer` | `research_briefs/rea_<id>.md` |
| `sub_data_profiler` | `compute` (`read_only`) | — | `DATA_PROFILE.md` |
| `implementer` | `compute` (`read_write`) | `hep-stat-validation` | Codes under `phases/<node>/` and runs bounded smoke tests / short jobs via `compute` MCP |
| `adversarial_reviewer` | `knowledgebase` + `code_archaeology` (`read_only`) | `plot-inspection` | `phases/<node>/REVIEW_<node>.md` + optional `REGRESSION_TICKETS.md` |

## Verification, Observability & Provenance

- **Tier-1 Confidence Gate (`orchestrator/decision_gate.py`):** Evaluates node deliverables via `heuristic` (default) or `gemini` (`GEMINI_API_KEY` + `evaluator: gemini` in `config/thresholds.yaml`):
  - `>= 0.90`: Auto-approve and advance DAG.
  - `0.50 .. 0.90`: Escalate to Tier-2 `adversarial_reviewer`.
  - `< 0.50`: Automatic retry (`autonomous`) or halt at human gate (`gated`).
- **Regression Invalidation:** When `adversarial_reviewer` opens a ticket targeting an upstream node, `orchestrator/state_machine.py` moves the target node and all transitive downstream `phases/<node>` directories into `.invalidated/<timestamp>_<ticket_id>/`, resets them to `pending`, and passes the open ticket to the target node's next `WorkspaceContext`.
- **Observability:** Emits OpenTelemetry GenAI spans (`invoke_agent`, `chat`, `execute_tool`) and metrics (`gen_ai.client.operation.duration`, `gen_ai.client.token.usage`) to `workspace/telemetry_spans.jsonl` (and OTLP HTTP when `OTEL_EXPORTER_OTLP_ENDPOINT` is set), alongside append-only `DECISION_LOG.jsonl`, `provenance.jsonl`, and per-phase git commits inside the workspace.

## Planned TODOs

- **Async Batch / Grid Job Handoff (`JOB_HANDLE.yaml` / `awaiting_job`):** Add deterministic polling of long-running Slurm/HTCondor/PanDA/CRAB jobs in `orchestrator/state_machine.py` via `McpToolClient` so `implementer` can hand off production jobs without keeping an LLM session open.
