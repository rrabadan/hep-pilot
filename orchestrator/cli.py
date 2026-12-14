"""CLI entrypoint for `hep-pilot`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import click

from orchestrator.environment import WorkspaceEnvironmentError
from orchestrator.harness_adapter import RateLimitedError
from orchestrator.schemas import (
    NodeStatus,
    ResearchRequestsError,
    load_analysis_input,
    load_dag_plan,
    load_harnesses_config,
    load_mcp_servers_config,
    load_research_requests,
    load_thresholds_config,
    parse_regression_tickets,
)
from orchestrator.state_machine import (
    OrchestratorEngine,
    PlanningBlockedError,
    resolve_mcps_for_role,
)

# Old names of the --stop-after values, still accepted.
_STOP_ALIASES = {"pass1": "plan", "fanout": "gather"}


def _resolve_repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "config" / "harnesses.yaml").exists():
        return cwd
    return Path(__file__).resolve().parent.parent


@click.group()
def main() -> None:
    """Harness-Agnostic Autonomous HEP Analysis Orchestrator."""


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _default_workspace_for(analysis_name: str) -> Path:
    """Derive `workspace/<slug>` from `analysis_name`, rejecting unsafe/empty names."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", analysis_name.strip()).strip("._")
    if not slug or slug in (".", ".."):
        raise click.UsageError(
            f"Cannot derive workspace directory from analysis_name {analysis_name!r}; "
            "pass --workspace explicitly."
        )
    return Path("workspace") / slug


def _check_agent_access(
    harnesses_cfg: object,
    analysis_input: object,
    repo_root: Path,
    adapter_override: str | None,
) -> None:
    """Fail fast if `claude_code` agents could not read the configured local reference repos."""

    def uses_claude(role_cfg: object) -> bool:
        return (adapter_override or role_cfg.adapter) == "claude_code"  # type: ignore[attr-defined]

    roles = harnesses_cfg.roles  # type: ignore[attr-defined]
    for name, role_cfg in roles.items():
        if not uses_claude(role_cfg):
            continue
        for raw in role_cfg.add_dirs:
            if not Path(raw).expanduser().is_dir():
                raise click.UsageError(f"harnesses.yaml: {name}.add_dirs path not found: {raw}")

    archaeologist = roles.get("sub_code_archaeologist")
    if analysis_input is None or archaeologist is None or not uses_claude(archaeologist):
        return
    readable = [repo_root.resolve()] + [
        Path(d).expanduser().resolve() for d in archaeologist.add_dirs
    ]
    for repo in analysis_input.reference_repos:  # type: ignore[attr-defined]
        if repo.provider != "local":
            continue
        p = Path(repo.url).expanduser()
        p = (p if p.is_absolute() else repo_root / p).resolve()
        if not p.is_dir():
            raise click.UsageError(f"reference_repos: local repo not found: {repo.url}")
        if not any(_inside(p, r) for r in readable):
            raise click.UsageError(
                f"reference repo {p} is not readable by sub_code_archaeologist: add it to "
                "`add_dirs` for that role in harnesses.yaml."
            )


@main.command("run")
@click.option("--goal", default=None, help="Scientific analysis goal description.")
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to per-analysis ANALYSIS_INPUT.yaml manifest (refs, GitHub/GitLab repos, datasets).",
)
@click.option(
    "--mode",
    type=click.Choice(["autonomous", "gated"], case_sensitive=False),
    default="autonomous",
    show_default=True,
    help="Execution mode: unattended autonomous or pause at human_gate nodes.",
)
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help=(
        "Per-analysis git-tracked workspace directory "
        "(default: workspace/<analysis_name> with --input, else workspace)."
    ),
)
@click.option(
    "--harnesses",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to harnesses.yaml (default: config/harnesses.yaml).",
)
@click.option(
    "--thresholds",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to thresholds.yaml (default: config/thresholds.yaml).",
)
@click.option(
    "--mcp-config",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to mcp_servers.json (default: config/mcp_servers.json).",
)
@click.option(
    "--adapter",
    type=click.Choice(["claude_code", "generic_cli", "mock"], case_sensitive=False),
    default=None,
    help="Override adapter for all roles (e.g., mock for offline smoke tests).",
)
@click.option("--resume", is_flag=True, help="Resume an existing DAG_PLAN.yaml in workspace.")
@click.option(
    "--restart-planning",
    is_flag=True,
    help="Archive existing Planning outputs and restart Planning from scratch.",
)
@click.option(
    "--approve-gate",
    "approve_gates",
    multiple=True,
    help="Node ID(s) whose human_gate is approved when resuming.",
)
@click.option(
    "--planning-only",
    "--phase0-only",
    "planning_only",
    is_flag=True,
    help="Stop after Planning (research, spec, DAG plan); continue later with --resume.",
)
@click.option(
    "--stop-after",
    type=click.Choice(["plan", "gather", "pass1", "fanout"], case_sensitive=False),
    metavar="[plan|gather]",
    default=None,
    help=(
        "Stop Planning early to review it: 'plan' after the architect's research requests, "
        "'gather' after the sub-agent briefs. Edit the files, then continue with --resume. "
        "(pass1 and fanout are the old names for plan and gather.)"
    ),
)
@click.option(
    "--allow-blocked",
    is_flag=True,
    help="Continue to synthesis even if inputs are missing or sub-agent outputs are BLOCKED.",
)
@click.option(
    "--benchmark-defect",
    is_flag=True,
    help="In mock mode, inject an upstream mass-window defect to test regression routing.",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress live progress logging on stderr.",
)
def run_cmd(
    goal: str | None,
    input_path: Path | None,
    mode: str,
    workspace: Path | None,
    harnesses: Path | None,
    thresholds: Path | None,
    mcp_config: Path | None,
    adapter: str | None,
    resume: bool,
    restart_planning: bool,
    approve_gates: tuple[str, ...],
    planning_only: bool,
    stop_after: str | None,
    allow_blocked: bool,
    benchmark_defect: bool,
    quiet: bool,
) -> None:
    """Run Planning research and the deterministic DAG execution loop."""
    analysis_input = load_analysis_input(input_path) if input_path is not None else None
    if workspace is None:
        workspace = (
            _default_workspace_for(analysis_input.analysis_name)
            if analysis_input is not None
            else Path("workspace")
        )
    snapshot = workspace / "ANALYSIS_INPUT.yaml"
    if analysis_input is None and resume and snapshot.is_file():
        analysis_input = load_analysis_input(snapshot)  # resume without --input: reuse the snapshot
    effective_goal = goal or (analysis_input.goal if analysis_input is not None else None)
    if not effective_goal:
        raise click.UsageError("Provide --goal and/or --input <ANALYSIS_INPUT.yaml>.")
    if analysis_input is not None and goal:
        analysis_input.goal = goal

    repo_root = _resolve_repo_root()
    harnesses_path = harnesses or (repo_root / "config" / "harnesses.yaml")
    thresholds_path = thresholds or (repo_root / "config" / "thresholds.yaml")
    mcp_path = mcp_config or (repo_root / "config" / "mcp_servers.json")

    harnesses_cfg = load_harnesses_config(harnesses_path)
    thresholds_cfg = load_thresholds_config(thresholds_path)
    mcp_cfg = load_mcp_servers_config(mcp_path)
    _check_agent_access(
        harnesses_cfg, analysis_input, repo_root, adapter.lower() if adapter else None
    )

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=workspace.resolve(),
        harnesses_config=harnesses_cfg,
        thresholds_config=thresholds_cfg,
        mcp_config=mcp_cfg,
        mode=mode.lower(),
        override_adapter=adapter.lower() if adapter else None,
        benchmark_defect=benchmark_defect,
        command_str=f"hep-pilot run --mode {mode.lower()} --workspace {workspace}",
        progress_callback=(None if quiet else lambda line: click.echo(line, err=True)),
    )
    try:
        plan = engine.run(
            goal=effective_goal,
            analysis_input=analysis_input,
            resume=resume,
            restart_planning=restart_planning,
            approved_gates=set(approve_gates),
            planning_only=planning_only,
            allow_blocked=allow_blocked,
            stop_after=_STOP_ALIASES.get(stop_after.lower(), stop_after.lower())
            if stop_after
            else None,
        )
    except PlanningBlockedError as exc:
        click.echo("Planning blocked: fix the following, then re-run.", err=True)
        for blocker in exc.blockers:
            click.echo(f"  - {blocker}", err=True)
        click.echo("Use --allow-blocked to continue anyway.", err=True)
        raise SystemExit(2) from exc
    except ResearchRequestsError as exc:  # RESEARCH_REQUESTS.yaml invalid (plan step or edits)
        raise click.ClickException(f"Invalid Planning input: {exc}") from exc
    except RateLimitedError as exc:
        ws_hint = f" --workspace {workspace}" if workspace != Path("workspace") else ""
        click.echo(
            f"Run paused on LLM usage/rate limit: {exc}\n"
            f"Resume after quota resets with: hep-pilot run --resume{ws_hint}",
            err=True,
        )
        raise SystemExit(75) from exc
    except WorkspaceEnvironmentError as exc:
        raise click.ClickException(f"Analysis environment: {exc}") from exc
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    if plan is None:  # stopped early via --stop-after
        click.echo(
            json.dumps(
                {
                    "stopped_after": _STOP_ALIASES.get(stop_after.lower(), stop_after.lower())
                    if stop_after
                    else None,
                    "total_cost_usd": round(engine.total_cost_usd, 6),
                },
                indent=2,
            )
        )
        return

    halted_nodes = [n for n in plan.nodes if n.status == NodeStatus.HALTED_HUMAN_GATE]
    inflight_nodes = [
        n
        for n in plan.nodes
        if n.status in (NodeStatus.RUNNING, NodeStatus.TIER1_GATE, NodeStatus.TIER2_REVIEW)
    ]
    if (halted_nodes or inflight_nodes) and not quiet:
        needs_input = any(
            ds.blinded for ds in (analysis_input.datasets if analysis_input else [])
        )
        input_hint = " --input <ANALYSIS_INPUT.yaml>" if needs_input else ""
        ws_hint = f" --workspace {workspace}" if workspace != Path("workspace") else ""
        if inflight_nodes:
            ids = ", ".join(n.id for n in inflight_nodes)
            click.echo(
                f"Run paused mid-node ({ids}). "
                f"Resume after quota resets with: hep-pilot run --resume{ws_hint}{input_hint}",
                err=True,
            )
        elif halted_nodes:
            ids = ", ".join(
                f"{n.id} ({n.gate_reason.strip()})"
                if n.gate_reason and n.gate_reason.strip()
                else n.id
                for n in halted_nodes
            )
            click.echo(
                f"Run paused intentionally at human/unblinding gate ({ids}). "
                f"Resume with: hep-pilot run --resume --approve-gate {halted_nodes[0].id}"
                f"{ws_hint}{input_hint}",
                err=True,
            )

    summary = {
        "analysis_name": plan.analysis_name,
        "complete": plan.is_complete(),
        "total_cost_usd": round(engine.total_cost_usd, 6),
        "nodes": [
            {
                "id": n.id,
                "status": n.status.value,
                "retries": n.retries,
                "regression_count": n.regression_count,
                "confidence": n.last_confidence,
            }
            for n in plan.nodes
        ],
    }
    click.echo(json.dumps(summary, indent=2))


@main.command("status")
@click.option(
    "--workspace",
    type=click.Path(exists=True, path_type=Path),
    default=Path("workspace"),
    show_default=True,
    help="Workspace directory to inspect.",
)
def status_cmd(workspace: Path) -> None:
    """Display DAG node statuses and open regression tickets."""
    ws = workspace.resolve()
    dag_path = ws / "DAG_PLAN.yaml"
    if not dag_path.exists():
        raise click.ClickException(f"No DAG_PLAN.yaml found in {ws}")
    plan = load_dag_plan(dag_path)
    tickets = parse_regression_tickets(ws / "REGRESSION_TICKETS.md")

    payload = {
        "analysis_name": plan.analysis_name,
        "complete": plan.is_complete(),
        "nodes": [
            {
                "id": n.id,
                "status": n.status.value,
                "retries": n.retries,
                "regression_count": n.regression_count,
                "last_confidence": n.last_confidence,
            }
            for n in plan.nodes
        ],
        "regression_tickets": [
            {
                "ticket_id": t.ticket_id,
                "status": t.status,
                "source_node": t.source_node,
                "target_node": t.target_node,
                "severity": t.severity,
            }
            for t in tickets
        ],
    }
    click.echo(json.dumps(payload, indent=2))


@main.command("validate")
@click.option(
    "--config-dir",
    type=click.Path(exists=True, path_type=Path),
    default=Path("config"),
    show_default=True,
    help="Directory containing harnesses.yaml, thresholds.yaml, and mcp_servers.json.",
)
@click.option(
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional workspace directory whose DAG_PLAN.yaml / RESEARCH_REQUESTS.yaml to validate.",
)
def validate_cmd(config_dir: Path, workspace: Path | None) -> None:
    """Validate framework configuration files and optional workspace artifacts."""
    cfg_dir = config_dir.resolve()
    harnesses_cfg = load_harnesses_config(cfg_dir / "harnesses.yaml")
    thresholds_cfg = load_thresholds_config(cfg_dir / "thresholds.yaml")
    mcp_cfg = load_mcp_servers_config(cfg_dir / "mcp_servers.json")

    role_mcp_bindings = {
        role_name: sorted(resolve_mcps_for_role(role_name, mcp_cfg, role_cfg).keys())
        for role_name, role_cfg in sorted(harnesses_cfg.roles.items())
    }
    role_internal_subagents = {
        role_name: role_cfg.allow_internal_subagents
        for role_name, role_cfg in sorted(harnesses_cfg.roles.items())
    }
    result: dict[str, object] = {
        "configs_valid": True,
        "roles": sorted(harnesses_cfg.roles.keys()),
        "mcp_servers": {
            name: {
                "category": srv.category,
                "access": srv.access,
                "transport": srv.transport,
                "enabled": srv.enabled,
                **({"ingest_tool": srv.ingest_tool} if srv.ingest_tool else {}),
            }
            for name, srv in sorted(mcp_cfg.mcpServers.items())
        },
        "role_mcp_bindings": role_mcp_bindings,
        "role_internal_subagents": role_internal_subagents,
        "guardrails": thresholds_cfg.guardrails.model_dump(),
    }
    if workspace is not None and (workspace / "RESEARCH_REQUESTS.yaml").exists():
        try:
            requests = load_research_requests(workspace / "RESEARCH_REQUESTS.yaml")
        except ResearchRequestsError as exc:
            raise click.ClickException(f"Invalid RESEARCH_REQUESTS.yaml: {exc}") from exc
        result["research_requests"] = {
            "literature_queries": len(requests.literature_queries),
            "code_archaeology_queries": len(requests.code_archaeology_queries),
            "data_paths": len(requests.data_profile_request.data_paths),
        }
    if workspace is not None and (workspace / "DAG_PLAN.yaml").exists():
        plan = load_dag_plan(workspace / "DAG_PLAN.yaml")
        result["dag_nodes"] = [n.id for n in plan.nodes]
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
