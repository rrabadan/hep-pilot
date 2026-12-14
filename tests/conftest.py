"""Shared fixtures and builders for the orchestrator test suite."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import AgentResult, MockHandler
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    HarnessesConfig,
    McpServersConfig,
    RegressionTicket,
    RoleHarnessConfig,
    ThresholdsConfig,
    append_regression_ticket,
    save_dag_plan,
)
from orchestrator.state_machine import OrchestratorEngine

REPO_ROOT = Path(__file__).resolve().parent.parent


def mock_harnesses() -> HarnessesConfig:
    roles = {
        r: RoleHarnessConfig(
            adapter="mock",
            model=f"mock-{r}",
            input_cost_per_1m=1.0,
            output_cost_per_1m=2.0,
        )
        for r in (
            "lead_architect",
            "sub_literature_scout",
            "sub_code_archaeologist",
            "sub_data_profiler",
            "implementer",
            "adversarial_reviewer",
        )
    }
    return HarnessesConfig(roles=roles)


def make_plan(
    ws: Path,
    nodes: list[DagNode],
    *,
    analysis_name: str = "test_analysis",
    goal: str = "g",
    spec_text: str = "# Spec\nInitial.\n",
) -> DagPlan:
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "METHODOLOGY_SPEC.md").write_text(spec_text, encoding="utf-8")
    plan = DagPlan(analysis_name=analysis_name, goal=goal, nodes=nodes)
    save_dag_plan(plan, ws / "DAG_PLAN.yaml")
    return plan


def write_review(
    ws: Path,
    node_id: str,
    verdict: str = "APPROVED",
    *,
    blinding_check: str | None = None,
    downstream_impact: str | None = None,
    extra: str = "",
) -> Path:
    pdir = ws / "phases" / node_id
    pdir.mkdir(parents=True, exist_ok=True)
    lines = ["# Review"]
    if blinding_check is not None:
        lines.append(f"- **Blinding check**: {blinding_check}")
    lines.append(f"- **Verdict**: {verdict}")
    if downstream_impact is not None:
        lines.append(f"Downstream impact: {downstream_impact}")
    if extra:
        lines.append(extra)
    path = pdir / f"REVIEW_{node_id}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_ticket(
    ws: Path,
    *,
    ticket_id: str,
    source_node: str,
    target_node: str,
    invalidates_outputs: bool | None = True,
    severity: str = "high",
    summary: str = "fix",
    requested_fix: str = "fix",
    evidence: str = "",
    status: str = "open",
) -> RegressionTicket:
    ticket = RegressionTicket(
        ticket_id=ticket_id,
        status=status,
        source_node=source_node,
        target_node=target_node,
        severity=severity,
        invalidates_outputs=invalidates_outputs,
        summary=summary,
        evidence=evidence,
        requested_fix=requested_fix,
    )
    append_regression_ticket(ticket, ws / "REGRESSION_TICKETS.md")
    return ticket


def log_passing_run(phase_dir: Path) -> None:
    """Append a passing `hep-run` record to `phase_dir/commands.jsonl`."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    rec = {"timestamp": now, "kind": "run", "exit_code": 0}
    with (phase_dir / "commands.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def make_impl(ws: Path, deliverables: dict[str, str] | None = None, *, smoke: bool = True):
    def _impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        rel = (deliverables or {}).get(ctx.node_id, f"{ctx.node_id}.json")
        (pdir / rel).write_text("{}", encoding="utf-8")
        if smoke:
            log_passing_run(pdir)
        return AgentResult(success=True, summary="ok", citations=["core §1"])

    return _impl


def make_engine(
    ws: Path,
    *,
    mode: str = "autonomous",
    thresholds: ThresholdsConfig | None = None,
    mcp_config: McpServersConfig | None = None,
    handlers: dict[str, MockHandler] | None = None,
    mcp_client: object = None,
    progress: Callable[[str], None] | None = None,
    override_adapter: str | None = "mock",
) -> OrchestratorEngine:
    return OrchestratorEngine(
        repo_root=REPO_ROOT,
        workspace_dir=ws,
        harnesses_config=mock_harnesses(),
        thresholds_config=thresholds or ThresholdsConfig(),
        mcp_config=mcp_config or McpServersConfig(),
        mode=mode,
        override_adapter=override_adapter,
        mock_handlers=handlers,
        mcp_client=mcp_client,  # type: ignore[arg-type]
        progress_callback=progress,
    )
