"""In-flight methodology amendment handling and fail-closed validation."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import AgentResult, WorkspaceContext
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    NodeStatus,
    load_dag_plan,
    save_dag_plan,
)
from orchestrator.state_machine.context import RunContext, dedupe_existing_paths
from orchestrator.state_machine.roles import RoleRunner


def count_spec_amendments(spec_path: Path) -> int:
    """Count `## Amendment ...` sections present in `METHODOLOGY_SPEC.md`."""
    if not spec_path.is_file():
        return 0
    return sum(
        1
        for ln in spec_path.read_text(encoding="utf-8").splitlines()
        if ln.startswith("## Amendment ")
    )


def validate_spec_amendment(
    *,
    old_spec: str,
    spec_path: Path,
    dag_path: Path,
    old_nodes_by_id: dict[str, DagNode],
    amend_res: AgentResult,
    old_profile: str | None = None,
    profile_path: Path | None = None,
) -> tuple[DagPlan | None, str | None]:
    """Fail-closed validation of METHODOLOGY_SPEC.md and DAG_PLAN.yaml after an amend pass."""
    if not amend_res.success:
        return None, f"lead_architect amend pass failed: {amend_res.error or amend_res.summary}"
    if not spec_path.is_file():
        return None, "METHODOLOGY_SPEC.md missing after amendment"
    new_trimmed = spec_path.read_text(encoding="utf-8").rstrip()
    old_trimmed = old_spec.rstrip()
    if not new_trimmed.startswith(old_trimmed) or len(new_trimmed) <= len(old_trimmed):
        return None, "METHODOLOGY_SPEC.md was not strictly appended to"
    if old_profile is not None and profile_path is not None:
        if not profile_path.is_file():
            return None, "DATA_PROFILE.md missing after amendment"
        new_prof = profile_path.read_text(encoding="utf-8").rstrip()
        if not new_prof.startswith(old_profile.rstrip()):
            return None, "DATA_PROFILE.md was not strictly appended to"
    try:
        updated_plan = load_dag_plan(dag_path)
    except Exception as exc:
        return None, f"DAG_PLAN.yaml invalid after amendment: {exc}"

    new_ids = {n.id for n in updated_plan.nodes}
    for old_id, old_n in old_nodes_by_id.items():
        if old_id not in new_ids:
            return None, f"Existing node '{old_id}' was removed from DAG_PLAN.yaml"
        new_n = updated_plan.get_node(old_id)
        if old_n.status == NodeStatus.APPROVED and (
            new_n.depends_on != old_n.depends_on or new_n.deliverables != old_n.deliverables
        ):
            return None, f"Approved node '{old_id}' dependencies or deliverables were changed"
        if (
            new_n.human_gate != old_n.human_gate
            or new_n.requires_unblinded_data != old_n.requires_unblinded_data
        ):
            return (
                None,
                f"Existing node '{old_id}' altered human_gate or requires_unblinded_data",
            )
    return updated_plan, None


@dataclass(frozen=True)
class AmendmentResult:
    """Outcome of a Lead Architect methodology amendment pass."""

    applied: bool
    title: str = ""
    next_n: int = 0
    reason: str = ""


class AmendmentHandler:
    """Snapshots spec/DAG, invokes `lead_architect` amend pass, validates, and merges."""

    def __init__(self, ctx: RunContext, roles: RoleRunner) -> None:
        self.ctx = ctx
        self.roles = roles

    def apply(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        review_path: Path,
        deliverable_paths: list[Path],
        rev_res: AgentResult,
        confidence: float,
    ) -> AmendmentResult:
        """Snapshot, run lead_architect amend pass, validate/rollback, and merge DAG."""
        old_spec = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
        profile_path = self.ctx.workspace_dir / "DATA_PROFILE.md"
        old_profile = profile_path.read_text(encoding="utf-8") if profile_path.is_file() else None
        next_n = count_spec_amendments(spec_path) + 1
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        snap_dir = self.ctx.workspace_dir / ".invalidated" / f"{stamp}_amendment_{node.id}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        for p in (spec_path, dag_path, profile_path):
            if p.exists():
                shutil.copy2(p, snap_dir / p.name)

        old_nodes_by_id = {n.id: n.model_copy(deep=True) for n in plan.nodes}
        amend_relevant = dedupe_existing_paths([
            spec_path, dag_path, profile_path, review_path, *deliverable_paths,
        ])
        amend_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.ctx.workspace_dir,
            repo_root=self.ctx.repo_root,
            role_name="lead_architect",
            node_id=f"amend_{node.id}",
            pass_name="amend",
            task_prompt=(
                f"Amend METHODOLOGY_SPEC.md per {review_path.name}: append "
                f"`## Amendment {next_n} ({node.id}) — <title>` with empirical evidence and "
                "citations (justifying any deviation from a core reference). When the finding "
                "concerns the input data (e.g., missing MC counters, unexpected schema/branches, "
                "or data anomalies), also append a short "
                f"`## Data Note — Amendment {next_n} ({node.id})` section to DATA_PROFILE.md "
                "(append-only; never alter prior sections). You may edit or add non-approved "
                "nodes in DAG_PLAN.yaml, but never modify approved nodes' ids, depends_on, or "
                "deliverables, and never flip human_gate or requires_unblinded_data on any "
                "existing node."
            ),
            relevant_files=amend_relevant,
        )
        amend_res = self.roles.invoke("lead_architect", amend_ctx)
        self.ctx.check_budget()

        updated_plan, validation_err = validate_spec_amendment(
            old_spec=old_spec,
            spec_path=spec_path,
            dag_path=dag_path,
            old_nodes_by_id=old_nodes_by_id,
            amend_res=amend_res,
            old_profile=old_profile,
            profile_path=profile_path,
        )
        if validation_err is not None or updated_plan is None:
            for p in (spec_path, dag_path, profile_path):
                if (snap_dir / p.name).is_file():
                    shutil.copy2(snap_dir / p.name, p)
            return AmendmentResult(
                applied=False,
                next_n=next_n,
                reason=f"Spec amendment rolled back: {validation_err}",
            )

        for new_n in updated_plan.nodes:
            old_n = old_nodes_by_id.get(new_n.id)
            if old_n is not None:
                new_n.status, new_n.retries = old_n.status, old_n.retries
                new_n.regression_count = old_n.regression_count
                new_n.last_confidence, new_n.last_error = old_n.last_confidence, old_n.last_error
            else:
                new_n.status, new_n.retries, new_n.regression_count, new_n.last_confidence = (
                    NodeStatus.PENDING, 0, 0, None
                )
        plan.nodes = updated_plan.nodes
        save_dag_plan(plan, dag_path)

        appended = spec_path.read_text(encoding="utf-8")[len(old_spec.rstrip()) :]
        amendment_title = next(
            (
                ln.lstrip("# ").strip()
                for ln in appended.splitlines()
                if ln.startswith("## Amendment ")
            ),
            f"Amendment {next_n} ({node.id})",
        )
        awaiting_ids = [n.id for n in plan.nodes if n.status == NodeStatus.AWAITING_JOB]
        committed_artifacts = [spec_path, dag_path, review_path]
        if (
            old_profile is not None
            and profile_path.is_file()
            and profile_path.read_text(encoding="utf-8") != old_profile
        ):
            committed_artifacts.append(profile_path)
        self.ctx.provenance.commit_phase(
            node_id=f"amend_{node.id}",
            message=f"amend({node.id}): {amendment_title}",
            artifact_paths=committed_artifacts,
            data_paths=self.ctx.provenance_data_paths(include_blinded=False),
            command=self.ctx.command_str,
            status="amended",
            exclude_phase_ids=awaiting_ids,
        )
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=f"amend_{node.id}",
                agent_role="lead_architect",
                proposal=f"{amendment_title} (phases/{node.id}/{review_path.name})",
                citations=list(rev_res.citations or amend_res.citations),
                tier1_confidence=confidence,
                tier2_verdict="amended",
            )
        )
        self.ctx.emit_progress(f"[{node.id}] applied spec {amendment_title}")
        return AmendmentResult(applied=True, title=amendment_title, next_n=next_n)
