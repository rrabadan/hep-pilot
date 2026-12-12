"""Single-node execution: implementer, Tier-1 gate, Tier-2 review, retry, approval."""

from __future__ import annotations

import time
from pathlib import Path

from orchestrator.decision_gate import GateDecision
from orchestrator.harness_adapter import (
    AgentResult,
    WorkspaceContext,
)
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    NodeStatus,
    mark_tickets_resolved,
    parse_regression_tickets,
    parse_review_verdict,
    save_dag_plan,
)
from orchestrator.state_machine.context import dedupe_existing_paths, truncate_inline
from orchestrator.state_machine.regression import latest_phase_snapshot, snapshot_text_files


def _now_fs_clock() -> float:
    """Timestamp matching Linux filesystem mtime granularity (`CLOCK_REALTIME_COARSE`)."""
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_REALTIME_COARSE"):
        return time.clock_gettime(time.CLOCK_REALTIME_COARSE)
    return time.time()


class NodeRunnerMixin:
    """Single-node execution: implementer, Tier-1 gate, Tier-2 review, retry, approval."""

    def _collect_upstream_deliverables(self, plan: DagPlan, node: DagNode) -> list[Path]:
        collected: list[Path] = []
        for dep_id in node.depends_on:
            dep_dir = self.ctx.workspace_dir / "phases" / dep_id
            if not dep_dir.exists():
                continue
            dep_node = plan.get_node(dep_id)
            if dep_node.deliverables:
                for rel in dep_node.deliverables:
                    candidate = dep_dir / rel
                    if candidate.exists():
                        collected.append(candidate)
            else:
                collected.extend(
                    sorted(
                        p for p in dep_dir.iterdir() if p.is_file() and not p.name.startswith(".")
                    )
                )
            review_file = dep_dir / f"REVIEW_{dep_id}.md"
            if review_file.is_file():
                collected.append(review_file)
        return collected

    def _execute_single_node(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        methodology_text: str,
        tickets_path: Path,
    ) -> None:
        phase_dir = self.ctx.workspace_dir / "phases" / node.id
        phase_dir.mkdir(parents=True, exist_ok=True)

        node.status = NodeStatus.RUNNING
        save_dag_plan(plan, dag_path)
        attempt = f" (attempt {node.retries + 1})" if node.retries > 0 else ""
        self.ctx.emit_progress(f"[{node.id}] starting node '{node.name}'{attempt}")

        open_tickets = [
            t
            for t in parse_regression_tickets(tickets_path)
            if t.status == "open" and t.target_node == node.id
        ]
        prev_snapshot = latest_phase_snapshot(self.ctx.workspace_dir, node.id)
        prev_snapshot_files = snapshot_text_files(prev_snapshot) if prev_snapshot else []
        has_approved_descendants = any(
            plan.get_node(nid).status == NodeStatus.APPROVED
            for nid in plan.downstream_nodes(node.id)
        )
        is_inplace = has_approved_descendants or any(
            not t.effective_invalidates_outputs() for t in open_tickets
        )

        briefs_dir = self.ctx.workspace_dir / "research_briefs"
        relevant = dedupe_existing_paths(
            [
                spec_path,
                self.ctx.workspace_dir / "DATA_PROFILE.md",
                self.ctx.workspace_dir / "ANALYSIS_INPUT.yaml",
                self.ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
                *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
                *self._collect_upstream_deliverables(plan, node),
                *prev_snapshot_files,
            ]
        )
        review_path = phase_dir / f"REVIEW_{node.id}.md"
        retry_feedback: str | None = None
        if node.retries > 0 or node.last_error:
            fb_lines = [f"Attempt {node.retries + 1}: previous attempt did not pass verification."]
            if node.last_error:
                fb_lines.append(f"Failure reason: {node.last_error}")
            if review_path.exists():
                relevant = dedupe_existing_paths([*relevant, review_path])
                fb_lines.append(
                    f"Inspect the prior Tier-2 audit at {review_path} and address all findings."
                )
            retry_feedback = "\n".join(fb_lines)

        impl_task_prompt = f"{node.name}: {node.description}\nDeliverables: {node.deliverables}"
        if prev_snapshot is not None:
            impl_task_prompt += (
                f"\nRe-run context: previous snapshot is at {prev_snapshot} (text files in "
                "relevant_files). Reuse working code/data, edit incrementally, keep fixed seeds."
            )
        impl_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.ctx.workspace_dir,
            repo_root=self.ctx.repo_root,
            role_name="implementer",
            node_id=node.id,
            task_prompt=impl_task_prompt,
            relevant_files=relevant,
            open_tickets=open_tickets,
            retry_feedback=retry_feedback,
        )
        attempt_started_at = _now_fs_clock()
        impl_res = self.roles.invoke("implementer", impl_ctx)
        self.ctx.check_budget()

        # TODO(async-compute): Support `JOB_HANDLE.yaml` handoff here—transition node to
        # `awaiting_job` and poll Slurm/HTCondor/PanDA/CRAB jobs via `McpToolClient`
        # before entering the Tier-1 gate, re-invoking `implementer` with logs on failure.

        # Tier-1 Gate
        node.status = NodeStatus.TIER1_GATE
        save_dag_plan(plan, dag_path)
        t1_eval = self.ctx.decision_gate.evaluate(
            node=node,
            agent_result=impl_res,
            phase_dir=phase_dir,
            methodology_excerpt=methodology_text,
            mode=self.ctx.mode,
            attempt_started_at=attempt_started_at,
            enforce_deliverable_freshness=not is_inplace,
            force_tier2_review=is_inplace,
        )
        node.last_confidence = t1_eval.confidence
        self.ctx.emit_progress(
            f"[{node.id}] Tier-1 gate: confidence={t1_eval.confidence:.2f} -> "
            f"{t1_eval.decision.value} ({truncate_inline(t1_eval.rationale, 120)})"
        )

        if t1_eval.decision == GateDecision.AUTO_APPROVE:
            self._approve_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                phase_dir=phase_dir,
                tickets_path=tickets_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                tier2_verdict="auto_approved_tier1",
            )
            return

        if t1_eval.decision in (GateDecision.RETRY, GateDecision.HALT_HUMAN_GATE):
            if t1_eval.decision == GateDecision.HALT_HUMAN_GATE:
                node.status = NodeStatus.HALTED_HUMAN_GATE
                node.last_error = t1_eval.rationale
                save_dag_plan(plan, dag_path)
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="implementer",
                        proposal=impl_res.summary,
                        citations=impl_res.citations,
                        tier1_confidence=t1_eval.confidence,
                        tier2_verdict="halted_human_gate",
                    )
                )
                self.ctx.emit_progress(
                    f"[{node.id}] halted at human_gate after Tier-1 gate "
                    f"(confidence={t1_eval.confidence:.2f})"
                )
                return

            self._handle_retry(
                plan=plan,
                node=node,
                dag_path=dag_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                reason=t1_eval.rationale,
            )
            return

        # Escalate to Tier-2 Adversarial Reviewer
        node.status = NodeStatus.TIER2_REVIEW
        save_dag_plan(plan, dag_path)

        pre_open_ids = {
            t.ticket_id for t in parse_regression_tickets(tickets_path) if t.status == "open"
        }
        deliverable_paths = [
            phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
        ]
        reviewer_relevant = dedupe_existing_paths(
            [
                spec_path,
                self.ctx.workspace_dir / "DATA_PROFILE.md",
                self.ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
                *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
                *deliverable_paths,
                phase_dir / "smoke_test.log",
                *self._collect_upstream_deliverables(plan, node),
                *prev_snapshot_files,
            ]
        )
        t1_lines = [
            f"Tier-1 confidence: {t1_eval.confidence:.2f}",
            f"Tier-1 rationale: {t1_eval.rationale}",
        ]
        if t1_eval.findings:
            t1_lines.append(f"Tier-1 findings: {'; '.join(t1_eval.findings)}")
        rev_task_prompt = (
            f"Audit node '{node.id}' deliverables against METHODOLOGY_SPEC.md, "
            "citations, and plots. Emit REVIEW_<node>.md and append any upstream "
            "defects to REGRESSION_TICKETS.md.\n" + "\n".join(t1_lines)
        )
        if prev_snapshot is not None:
            rev_task_prompt += (
                f"\nRe-run comparison required: compare against previous snapshot at "
                f"{prev_snapshot} (in relevant_files) and include a "
                "`## Comparison with previous result` section in REVIEW_<node>.md."
            )
            if has_approved_descendants:
                rev_task_prompt += (
                    "\nThis is an in-place fix with approved descendants: include a line "
                    "`Downstream impact: NONE` or `Downstream impact: CHANGED`."
                )
        rev_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.ctx.workspace_dir,
            repo_root=self.ctx.repo_root,
            role_name="adversarial_reviewer",
            node_id=node.id,
            task_prompt=rev_task_prompt,
            relevant_files=reviewer_relevant,
            metadata={
                "tier1_confidence": t1_eval.confidence,
                "tier1_rationale": t1_eval.rationale,
                "tier1_findings": list(t1_eval.findings),
            },
        )
        # Remove any stale review so a prior attempt's verdict can never be read as fresh.
        review_path.unlink(missing_ok=True)
        rev_res = self.roles.invoke("adversarial_reviewer", rev_ctx)
        self.ctx.check_budget()

        post_tickets = parse_regression_tickets(tickets_path)
        new_tickets = [
            t for t in post_tickets if t.status == "open" and t.ticket_id not in pre_open_ids
        ]
        file_verdict = parse_review_verdict(review_path)
        meta_verdict = str(rev_res.metadata.get("verdict", "")).strip().lower() or None
        # Fail closed: if either source is non-approved, that wins (file preferred).
        found = [v for v in (file_verdict, meta_verdict) if v]
        non_approved = [v for v in found if v != "approved"]
        verdict = non_approved[0] if non_approved else ("approved" if found else None)

        if new_tickets:
            full_invalidation = self._apply_ticket_routing(
                plan=plan,
                source_node=node,
                tickets=new_tickets,
                verdict=verdict,
                rev_success=rev_res.success,
                dag_path=dag_path,
                confidence=t1_eval.confidence,
                rev_res=rev_res,
            )
            if full_invalidation:
                return

        if rev_res.success and verdict == "approved":
            self._approve_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                phase_dir=phase_dir,
                tickets_path=tickets_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                tier2_verdict="approved",
                exclude_ticket_ids={t.ticket_id for t in new_tickets},
                review_path=review_path,
                prev_snapshot=prev_snapshot,
            )
            return

        if rev_res.success and verdict == "regressed" and new_tickets:
            review_path.unlink(missing_ok=True)
            self.ctx.approved_gates.discard(node.id)
            node.status = NodeStatus.PENDING
            node.last_error = (
                f"Re-queued after upstream in-place ticket(s): "
                f"{', '.join(t.ticket_id for t in new_tickets)}."
            )
            save_dag_plan(plan, dag_path)
            self.ctx.emit_progress(
                f"[{node.id}] re-queued PENDING after in-place regression (no retry counted)"
            )
            return

        if not rev_res.success:
            reason = f"Tier-2 reviewer failed: {rev_res.error or rev_res.summary}"
        elif verdict is None:
            reason = (
                f"Tier-2 reviewer did not emit a valid Verdict in {review_path.name} "
                f"(summary: {rev_res.summary})"
            )
        elif verdict == "regressed":
            reason = (
                f"Tier-2 reviewer returned REGRESSED in {review_path.name} without appending "
                f"a new open ticket to REGRESSION_TICKETS.md (summary: {rev_res.summary})"
            )
        else:
            reason = f"Tier-2 reviewer verdict '{verdict.upper()}': {rev_res.summary}"
        self._handle_retry(
            plan=plan,
            node=node,
            dag_path=dag_path,
            impl_res=impl_res,
            confidence=t1_eval.confidence,
            reason=reason,
        )

    def _approve_node(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        phase_dir: Path,
        tickets_path: Path,
        impl_res: AgentResult,
        confidence: float,
        tier2_verdict: str,
        exclude_ticket_ids: set[str] | None = None,
        review_path: Path | None = None,
        prev_snapshot: Path | None = None,
    ) -> None:
        node.status = NodeStatus.APPROVED
        node.last_error = None
        save_dag_plan(plan, dag_path)
        mark_tickets_resolved(node.id, tickets_path, exclude_ids=exclude_ticket_ids)

        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role="implementer",
                proposal=impl_res.summary,
                alternatives_rejected=impl_res.alternatives_rejected,
                citations=impl_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=tier2_verdict,
            )
        )
        artifact_paths = sorted(p for p in phase_dir.rglob("*") if p.is_file())
        self.ctx.provenance.commit_phase(
            node_id=node.id,
            message=f"phase({node.id}): approved ({tier2_verdict})",
            artifact_paths=artifact_paths,
            data_paths=self.ctx.data_paths,
            command=self.ctx.command_str,
            status="approved",
        )
        self.ctx.emit_progress(
            f"[{node.id}] APPROVED ({tier2_verdict}, confidence={confidence:.2f}, "
            f"total=${self.ctx.total_cost:.4f})"
        )
        self._handle_inplace_approval_impact(
            plan=plan,
            node=node,
            review_path=review_path or (phase_dir / f"REVIEW_{node.id}.md"),
            dag_path=dag_path,
            prev_snapshot=prev_snapshot,
        )

    def _handle_retry(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        impl_res: AgentResult,
        confidence: float,
        reason: str,
    ) -> None:
        node.retries += 1
        node.last_error = reason
        max_retries = self.ctx.thresholds_config.guardrails.max_retries_per_node
        if node.retries > max_retries:
            node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            self.ctx.decision_logger.log(
                DecisionLogEntry(
                    node_id=node.id,
                    agent_role="implementer",
                    proposal=impl_res.summary,
                    citations=impl_res.citations,
                    tier1_confidence=confidence,
                    tier2_verdict="failed_max_retries",
                )
            )
            self.ctx.emit_progress(
                f"[{node.id}] FAILED (exceeded max_retries_per_node={max_retries}): "
                f"{truncate_inline(reason)}"
            )
            raise RuntimeError(
                f"Guardrail exceeded: node '{node.id}' exceeded "
                f"max_retries_per_node ({max_retries}). Last error: {reason}"
            )

        node.status = NodeStatus.PENDING
        save_dag_plan(plan, dag_path)
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role="implementer",
                proposal=impl_res.summary,
                citations=impl_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=f"retry_{node.retries}",
            )
        )
        self.ctx.emit_progress(
            f"[{node.id}] retry {node.retries}/{max_retries} scheduled: {truncate_inline(reason)}"
        )
