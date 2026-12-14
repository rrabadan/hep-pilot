"""Planning synthesis: Lead Architect synthesis step and the provenance commit."""

from __future__ import annotations

from pathlib import Path

from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.schemas import (
    DecisionLogEntry,
    load_dag_plan,
)
from orchestrator.state_machine.context import RunContext, dedupe_existing_paths
from orchestrator.state_machine.research import list_briefs
from orchestrator.state_machine.roles import RoleRunner


def synthesize(ctx: RunContext, roles: RoleRunner, goal: str, prepare_files: list[Path]) -> None:
    """Synthesis: Lead Architect -> METHODOLOGY_SPEC.md + DAG_PLAN.yaml, then provenance commit."""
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

    synth_ctx = WorkspaceContext(
        goal=goal,
        workspace_dir=ctx.workspace_dir,
        repo_root=ctx.repo_root,
        role_name="lead_architect",
        node_id="planning_synthesize",
        pass_name="synthesize",
        task_prompt=("Synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml from all collected briefs."),
        relevant_files=relevant,
    )
    synth_res = roles.invoke("lead_architect", synth_ctx)
    if not synth_res.success:
        raise RuntimeError(
            f"Lead Architect synthesis step failed: {synth_res.error or synth_res.summary}"
        )
    ctx.check_budget()
    load_dag_plan(ctx.workspace_dir / "DAG_PLAN.yaml")

    ctx.decision_logger.log(
        DecisionLogEntry(
            node_id="planning_synthesize",
            agent_role="lead_architect",
            proposal=synth_res.summary,
            alternatives_rejected=synth_res.alternatives_rejected,
            citations=synth_res.citations,
        )
    )
    ctx.provenance.commit_phase(
        node_id="planning",
        message="planning: synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml",
        artifact_paths=[
            *prepare_files,
            req_path,
            ctx.workspace_dir / "DATA_PROFILE.md",
            ctx.workspace_dir / "METHODOLOGY_SPEC.md",
            ctx.workspace_dir / "DAG_PLAN.yaml",
            *discovered_briefs,
        ],
        data_paths=ctx.provenance_data_paths(include_blinded=False),
        command=ctx.command_str,
        status="approved",
    )
    ctx.emit_progress("Planning complete: committed METHODOLOGY_SPEC.md and DAG_PLAN.yaml")
