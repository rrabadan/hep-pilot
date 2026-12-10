"""Phase 0 synthesis: Lead Architect Pass 2 and the provenance commit."""

from __future__ import annotations

from pathlib import Path

from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.schemas import (
    DecisionLogEntry,
)
from orchestrator.state_machine.context import RunContext, dedupe_existing_paths
from orchestrator.state_machine.research import list_briefs
from orchestrator.state_machine.roles import RoleRunner


def synthesize(ctx: RunContext, roles: RoleRunner, goal: str, prepare_files: list[Path]) -> None:
    """Pass 2: Lead Architect -> METHODOLOGY_SPEC.md + DAG_PLAN.yaml, then provenance commit."""
    req_path = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
    discovered_briefs = list_briefs(ctx)
    relevant = dedupe_existing_paths(
        [
            ctx.workspace_dir / "ANALYSIS_INPUT.yaml",
            ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
            req_path,
            ctx.workspace_dir / "DATA_PROFILE.md",
            *discovered_briefs,
        ]
    )

    pass2_ctx = WorkspaceContext(
        goal=goal,
        workspace_dir=ctx.workspace_dir,
        repo_root=ctx.repo_root,
        role_name="lead_architect",
        node_id="phase0_pass2",
        pass_name="pass2",
        task_prompt=("Synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml from all collected briefs."),
        relevant_files=relevant,
    )
    p2_res = roles.invoke("lead_architect", pass2_ctx)
    if not p2_res.success:
        raise RuntimeError(f"Lead Architect Pass 2 failed: {p2_res.error or p2_res.summary}")
    ctx.check_budget()

    ctx.decision_logger.log(
        DecisionLogEntry(
            node_id="phase0_pass2",
            agent_role="lead_architect",
            proposal=p2_res.summary,
            alternatives_rejected=p2_res.alternatives_rejected,
            citations=p2_res.citations,
        )
    )
    ctx.provenance.commit_phase(
        node_id="phase0",
        message="phase0: synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml",
        artifact_paths=[
            *prepare_files,
            req_path,
            ctx.workspace_dir / "DATA_PROFILE.md",
            ctx.workspace_dir / "METHODOLOGY_SPEC.md",
            ctx.workspace_dir / "DAG_PLAN.yaml",
            *discovered_briefs,
        ],
        data_paths=ctx.data_paths,
        command=ctx.command_str,
        status="approved",
    )
    ctx.emit_progress("Phase 0 complete: committed METHODOLOGY_SPEC.md and DAG_PLAN.yaml")
