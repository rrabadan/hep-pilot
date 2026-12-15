# hep-pilot — Autonomous HEP Analysis Framework

A harness-agnostic, deterministic control-plane framework for executing end-to-end High Energy Physics (HEP) analyses from ROOT files (data production via CMSSW/CRAB, Athena/PanDA, or Gaudi/DIRAC is out of scope). Agents synthesize methodology from external literature (`knowledgebase` MCP) and legacy codebases (`code_archaeology` MCP) using open `AGENTS.md` / `SKILL.md` / MCP standards, while a deterministic Python state machine (`orchestrator/state_machine/`) manages Planning, the execution DAG, two-tier verification, regression routing, blinding guards, and git provenance.

## How It Works

1. **Pre-Flight & Workspace Init:** Checks environment tooling (`pixi`/`uv`) before any LLM call, initializes a self-contained git repository in `workspace/<analysis_name>/`, commits the redacted `ANALYSIS_INPUT.yaml` (`init`), and optionally ingests manifest references into a `knowledgebase` MCP server ([`docs/knowledgebase_contract.md`](docs/knowledgebase_contract.md)).
2. **Planning (`plan` → parallel `gather` → `synthesize`):** `lead_architect` scopes queries (`RESEARCH_REQUESTS.yaml`), stateless read-only sub-agents gather literature briefs (`research_briefs/lit_<id>.md`), code-archaeology briefs (`research_briefs/rea_<id>.md`), and dataset metadata (`DATA_PROFILE.md`), and `lead_architect` synthesizes `METHODOLOGY_SPEC.md` and `DAG_PLAN.yaml` (ending in `id: result` with `RESULT.md` and `results.json`). `RESEARCH_REQUESTS.yaml` is validated and committed right after `plan`; pass `--stop-after plan|gather` or `--planning-only` to review/edit artifacts before `--resume`, or `--restart-planning` to archive existing Planning outputs and start Planning over.
3. **DAG Execution & Verification:** Ready nodes run through `implementer` (code in `phases/<node>/` and shared `src/`, executed via `hep-run` or `hep-run --detach`). Every attempt runs a deterministic Tier-1 checklist (`orchestrator/decision_gate.py`: deliverables, freshness, `BLOCKED` markers, `hep-run`/`smoke_test.log` status, blinding checks); failures retry (`autonomous`) or halt (`gated`), while passes always escalate to Tier-2 `adversarial_reviewer` (ideally a different model family).
4. **Feedback Loops, Blinding & Provenance:**
   - **Regressions:** `REGRESSION_TICKETS.md` supports full upstream invalidation (archiving affected `phases/<node>/` dirs to `.invalidated/`), non-invalidating in-place fixes (`invalidates_outputs: false` + `Downstream impact:`), and append-only mid-run spec amendments (`NEEDS_AMENDMENT`).
   - **Blinding:** Blinded local paths and remote URI prefixes/aliases are redacted in `ANALYSIS_INPUT.yaml`, hidden from blinded nodes, and checked via SHA-256 digests in `hep-run`. Nodes marked `requires_unblinded_data: true` require `human_gate: true` and halt for approval in all modes; post-unblinding upstream changes/amendments freeze until explicitly approved.
   - **Observability & Provenance:** Writes append-only `DECISION_LOG.jsonl`, `provenance.jsonl` (recording `orchestrator_version`, `harness_versions`, `env_lock_hash`, `data_hashes`, and `artifact_hashes`), per-turn transcripts with `harness_version`/tokens/cost in `logs/`, and per-phase git commits inside the workspace.

## Quickstart

Requires Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/) (plus `pixi` or `uv` for analysis workspaces unless `environment.manager: none` or `--adapter mock`).

```bash
# 1. Install dependencies into .venv
uv sync

# 2. Validate configuration files and resolved role -> MCP bindings
uv run hep-pilot validate --config-dir config

# 3. Run the test suite
uv run pytest -v

# 4. Run an offline Z -> mu+ mu- mock smoke test (with intentional defect + regression recovery)
uv run hep-pilot run \
  --input examples/z_mumu_benchmark/analysis_input.yaml \
  --mode autonomous \
  --adapter mock \
  --benchmark-defect \
  --workspace /tmp/hep-smoke-run

# 5. Inspect workspace DAG status & regression tickets
uv run hep-pilot status --workspace /tmp/hep-smoke-run
```

### Iterative & Gated Runs

```bash
# Inspect/edit RESEARCH_REQUESTS.yaml after the plan step, then continue:
uv run hep-pilot run --input analysis_input.yaml --stop-after plan
uv run hep-pilot run --input analysis_input.yaml --workspace workspace/<analysis_name> --resume

# Pause at every human_gate node (unblinding gates always pause regardless of --mode):
uv run hep-pilot run --input analysis_input.yaml --mode gated
uv run hep-pilot run --input analysis_input.yaml --workspace workspace/<analysis_name> \
  --resume --approve-gate <node_id>
```

When `--input` is given without `--workspace`, the workspace defaults to `workspace/<analysis_name>/` (otherwise `workspace/`).

## Analysis Input (`ANALYSIS_INPUT.yaml`)

Keep scientific inputs separate from framework infrastructure (`config/`) via `--input <path>`. See [`examples/z_mumu_benchmark/analysis_input.yaml`](examples/z_mumu_benchmark/analysis_input.yaml):

```yaml
analysis_name: cms_z_mumu_run3
goal: "Measure inclusive Z -> mu+ mu- fiducial cross section at 13.6 TeV"

references:
  core:
    - source: "./papers/CMS-AN-2023-001.pdf"   # local PDF, inspire:<id>, arxiv:<id>, https://..., or doc_id
      doc_id: "CMS-AN-2023-001.pdf"
      tags: ["z_mumu", "baseline"]
      notes: "Baseline muon cuts, mass window, and systematic model"
  broad:
    - source: "inspire:2643451"
      tags: ["pdg"]

reference_repos:
  - url: "https://gitlab.cern.ch/cms-analysis/smp/z-mumu-run3"
    provider: gitlab                           # github | gitlab | local
    ref: "v2.1.0"
    focus: ["selection/", "scale_factors/"]

datasets:
  - path: "/eos/cms/.../MC_DY.root"
    tree: "Events"
  - path: "root://cms-xrd-global.cern.ch//store/data/Run2024C/Muon0"
    aliases: ["root://eoscms.cern.ch//eos/cms/store/data/Run2024C/Muon0"]
    blinded: true                              # redacted in workspace; guarded until unblinding gate
    blinded_view: "/data/sideband/Muon0_sb.root"

environment:
  manager: auto                                # auto (pixi -> uv; none in mock) | pixi | uv | none
  channels: [conda-forge]
  dependencies: ["python>=3.11", "numpy"]
  pypi_dependencies: ["uproot>=5"]
```

## Runtime Environment & Detached Jobs (`hep-run`, `hep-env`)

- **Default `auto` environment:** For non-mock runs without `environment.manager: none`, the orchestrator checks for `pixi` (else `uv`) **before Planning starts** so a missing tool fails before any LLM cost. It writes `pixi.toml`/`pixi.lock` or `pyproject.toml`/`uv.lock` at the workspace root, never overwrites existing manifests on `--resume`, commits manifest+lock, and excludes `.pixi/` and `.venv/`.
- **Command & blinding wrappers** (injected into agent `PATH` with `HEP_WORKSPACE`, `HEP_NODE_ID`, `HEP_ROLE`, `HEP_BLINDED_DIGESTS`):
  - `hep-run [--timeout S] <cmd...>`: runs `<cmd>` inside `phases/<node>/` via the locked workspace environment, checks arguments against blinded SHA-256 digests, and logs to `phases/<node>/commands.jsonl`.
  - `hep-run --detach [--poll-interval S] [--max-wait-hours H] [--collect "..."] <cmd...>`: spawns a background wrapper process group and marks the node `awaiting_job`; the orchestrator polls completion deterministically while other ready DAG nodes proceed, then launches a collect turn (write large external skim/histogram metadata to `phases/<node>/outputs.json`).
  - `hep-env add [--pypi] <pkg...>`: adds packages and updates the workspace lock.
  - Note: `hep-run` is an audit and blinded-path guard layer, **not an OS sandbox**; commands run as your user.

## Configuration & Roles

| Role | MCP Category (Access) | Skills (`+ final-report`) | Outputs |
| --- | --- | --- | --- |
| `lead_architect` | None (delegates) | `research-planning`, `analysis-strategy` | `RESEARCH_REQUESTS.yaml`, `METHODOLOGY_SPEC.md`, `DAG_PLAN.yaml` (plus `amend`) |
| `sub_literature_scout` | `knowledgebase` (`read_only`) | `literature-synthesis` | `research_briefs/lit_<id>.md` |
| `sub_code_archaeologist` | `code_archaeology` (`read_only`) | `repo-reverse-engineer` | `research_briefs/rea_<id>.md` |
| `sub_data_profiler` | `compute` (`read_only`) | `data-profiling` | `DATA_PROFILE.md` |
| `implementer` | `compute` (`read_write`) | `hep-stat-validation`, `hep-plotting` | Analysis scripts/outputs in `phases/<node>/` and `src/` via `hep-run` |
| `adversarial_reviewer` | `knowledgebase` + `code_archaeology` (`read_only`) | `plot-inspection`, `hep-plotting` | `phases/<node>/REVIEW_<node>.md` + `REGRESSION_TICKETS.md` |

- `config/harnesses.yaml`: maps each role to `claude_code`, `generic_cli`, or `mock`, pricing, `output_format` (`text | json | jsonl` for rolled-up token/cost accounting), `allow_internal_subagents` (`false` on orchestrator/sub-agents, `true` on `implementer`/`adversarial_reviewer`), and optional MCP overrides.
- `config/thresholds.yaml`: configures guardrails (`max_retries_per_node`, `max_regressions_per_node`, `max_spec_amendments`, `max_total_cost_usd`, `max_parallel_subagents`, `max_local_command_seconds`, `max_jobs_per_node`).
- `config/mcp_servers.json`: registers independent external `stdio`, `streamable_http`, or `sse` MCP servers with automatic `read_only` scoping. For offline demos without external servers, pass `--mcp-config examples/z_mumu_benchmark/mcp_servers.reference.json`.

## Project Layout

```text
hep-pilot/
├── AGENTS.md        # Universal root instructions (CLAUDE.md -> AGENTS.md)
├── config/          # harnesses.yaml, mcp_servers.json, thresholds.yaml
├── docs/            # knowledgebase_contract.md, ARTIFACTS.md (workspace file contracts)
├── orchestrator/    # CLI, state machine, schemas, adapters, MCP client, decision gate, hep-run
├── roles/           # System prompts for the 6 roles
├── skills/          # Portable SKILL.md modules + helper scripts
├── examples/        # z_mumu_benchmark, first_real_check, reference MCP servers
├── tests/           # Unit, schema, routing, async job, and e2e tests
└── workspace/       # Default root for per-analysis git-tracked workspaces
```

## Roadmap

- **Batch Job Backends (`HTCondor`, `Slurm`):** Add `HTCondorJobBackend` (via mandatory `hep-run --backend htcondor`), X509/WLCG credential lifetime pre-checks, and `SlurmJobBackend` on top of the typed `JobBackend` contract.
- **Shared Runtime Images & OS Sandboxing:** Drive CVMFS/container images from `pixi.lock` hashes and add pluggable `bwrap`/`apptainer` sandboxing around `hep-run` and blinded turns.
