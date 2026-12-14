"""Executor: sole owner of routed-node status transitions, logging, provenance, and halts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    NodeStatus,
    mark_tickets_resolved,
    save_dag_plan,
)
from orchestrator.state_machine.amendment import AmendmentHandler
from orchestrator.state_machine.context import RunContext, truncate_inline
from orchestrator.state_machine.regression import RegressionHandler
from orchestrator.state_machine.routing import (
    Action,
    Amend,
    Approve,
    AwaitingJob,
    Fail,
    FixInPlace,
    Halt,
    Invalidate,
    Outcome,
    Requeue,
    Retry,
)

POST_REVIEW_HALT_VERDICTS = frozenset({"post_unblinding_change_requested", "amendment_requested"})


def archive_review(review_path: Path) -> Path | None:
    """Archive an existing REVIEW_<node>.md to `.attempt<N>.md` instead of deleting it."""
    if not review_path.is_file():
        return None
    n = 1
    while True:
        dest = review_path.with_name(f"{review_path.stem}.attempt{n}{review_path.suffix}")
        if not dest.exists():
            review_path.rename(dest)
            return dest
        n += 1


class Executor:
    """Applies routing `Action`s, calls composed handlers, and owns the routed node's status."""

    def __init__(
        self,
        ctx: RunContext,
        regression: RegressionHandler,
        amendment: AmendmentHandler,
    ) -> None:
        self.ctx = ctx
        self.regression = regression
        self.amendment = amendment

    def set_status(
        self,
        plan: DagPlan,
        node: DagNode,
        status: NodeStatus,
        dag_path: Path,
    ) -> None:
        """Transition `node` to `status` and persist `DAG_PLAN.yaml`."""
        node.status = status
        save_dag_plan(plan, dag_path)

    def halt(
        self,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        *,
        tag: str,
        reason: str | None,
        agent_role: str,
        proposal: str,
        citations: Sequence[str] = (),
        ticket_ids: Sequence[str] = (),
        confidence: float | None = None,
        progress: str | None = None,
    ) -> None:
        """Set HALTED_HUMAN_GATE, save the DAG, log DECISION_LOG.jsonl, and emit progress."""
        node.status = NodeStatus.HALTED_HUMAN_GATE
        if reason is not None:
            node.last_error = reason
        save_dag_plan(plan, dag_path)
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role=agent_role,
                proposal=proposal,
                citations=list(ticket_ids or citations),
                tier1_confidence=confidence,
                tier2_verdict=tag,
            )
        )
        self.ctx.emit_progress(progress or proposal)

    def apply(
        self,
        action: Action,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        tickets_path: Path,
        phase_dir: Path,
        review_path: Path,
        prev_snapshot: Path | None,
        outcome: Outcome,
        rev_res: AgentResult,
        impl_res: AgentResult,
        confidence: float,
        deliverable_paths: list[Path],
    ) -> None:
        """Apply the `Action` returned by `decide()` for `node`."""
        match action:
            case Halt(tag=tag, reason=reason, ticket_ids=ticket_ids, source=source):
                if source == "implementer":
                    archive_review(review_path)
                    src_res: AgentResult | None = impl_res
                    cites: Sequence[str] = impl_res.citations
                    lbl = "blinding violation" if tag == "blinding_violation" else "Tier-1 gate"
                    prog = (
                        f"[{node.id}] halted at human_gate after {lbl} "
                        f"(confidence={confidence:.2f})"
                    )
                elif source == "adversarial_reviewer":
                    src_res, cites = rev_res, rev_res.citations
                    prog = (
                        f"[{node.id}] HALTED (blinding violation in {review_path.name}); "
                        "no provenance committed."
                    )
                else:
                    src_res, cites = None, ()
                    in_flag = " --input <ANALYSIS_INPUT.yaml>" if self.ctx.blinding_active else ""
                    kind = (
                        "by post-unblinding freeze"
                        if tag == "post_unblinding_change_requested"
                        else "for spec amendment approval"
                    )
                    prog = (
                        f"[{node.id}] halted {kind}; review phases/{node.id}/{review_path.name}, "
                        f"approve with: hep-pilot run --resume --approve-gate {node.id}{in_flag}"
                    )
                self.halt(
                    plan,
                    node,
                    dag_path,
                    tag=tag,
                    reason=reason,
                    agent_role=source,
                    proposal=src_res.summary if src_res else reason,
                    citations=cites,
                    ticket_ids=ticket_ids,
                    confidence=confidence,
                    progress=prog,
                )
            case Fail(reason=reason, tag=tag):
                node.status = NodeStatus.FAILED
                node.last_error = reason
                save_dag_plan(plan, dag_path)
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=reason,
                        tier1_confidence=confidence,
                        tier2_verdict=tag,
                    )
                )
                self.ctx.emit_progress(f"[{node.id}] FAILED ({reason})")
                raise RuntimeError(reason)
            case AwaitingJob():
                node.status = NodeStatus.AWAITING_JOB
                node.last_error = None
                save_dag_plan(plan, dag_path)
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="implementer",
                        proposal=impl_res.summary,
                        citations=impl_res.citations,
                        tier2_verdict="awaiting_job",
                    )
                )
                self.ctx.emit_progress(
                    f"[{node.id}] job submitted -> AWAITING_JOB (total=${self.ctx.total_cost:.4f})"
                )
            case Amend():
                self._apply_amendment(
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    spec_path=spec_path,
                    review_path=review_path,
                    deliverable_paths=deliverable_paths,
                    outcome=outcome,
                    rev_res=rev_res,
                    impl_res=impl_res,
                    confidence=confidence,
                )
            case Invalidate(tickets=tickets):
                routing = self.regression.route_tickets(
                    plan=plan,
                    source_node=node,
                    tickets=list(tickets),
                    verdict=outcome.verdict,
                    rev_success=outcome.review_ok,
                    dag_path=dag_path,
                    confidence=confidence,
                    rev_res=rev_res,
                )
                if routing == "unknown_target":
                    self._retry(
                        plan=plan,
                        node=node,
                        dag_path=dag_path,
                        impl_res=rev_res,
                        confidence=confidence,
                        reason=(
                            "Regression ticket targeted unknown node(s): "
                            f"{[t.target_node for t in tickets]}"
                        ),
                    )
            case FixInPlace(tickets=tickets, source_action=source_action):
                self.regression.route_tickets(
                    plan=plan,
                    source_node=node,
                    tickets=list(tickets),
                    verdict=outcome.verdict,
                    rev_success=outcome.review_ok,
                    dag_path=dag_path,
                    confidence=confidence,
                    rev_res=rev_res,
                )
                self.apply(
                    source_action,
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    spec_path=spec_path,
                    tickets_path=tickets_path,
                    phase_dir=phase_dir,
                    review_path=review_path,
                    prev_snapshot=prev_snapshot,
                    outcome=outcome,
                    rev_res=rev_res,
                    impl_res=impl_res,
                    confidence=confidence,
                    deliverable_paths=deliverable_paths,
                )
            case Approve(exclude_ids=exclude_ids):
                self._approve(
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    phase_dir=phase_dir,
                    tickets_path=tickets_path,
                    impl_res=impl_res,
                    confidence=confidence,
                    tier2_verdict="approved",
                    exclude_ticket_ids=set(exclude_ids) or None,
                    review_path=review_path,
                    prev_snapshot=prev_snapshot,
                )
            case Requeue():
                archive_review(review_path)
                self.ctx.approved_gates.discard(node.id)
                node.status = NodeStatus.PENDING
                node.last_error = (
                    "Re-queued after upstream in-place ticket(s): "
                    f"{', '.join(t.ticket_id for t in outcome.new_tickets)}."
                )
                save_dag_plan(plan, dag_path)
                self.ctx.emit_progress(
                    f"[{node.id}] re-queued PENDING after in-place regression (no retry counted)"
                )
            case Retry(reason=reason):
                self._retry(
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    impl_res=impl_res,
                    confidence=confidence,
                    reason=reason,
                )

    def _apply_amendment(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        review_path: Path,
        deliverable_paths: list[Path],
        outcome: Outcome,
        rev_res: AgentResult,
        impl_res: AgentResult,
        confidence: float,
    ) -> None:
        res = self.amendment.apply(
            plan=plan,
            node=node,
            dag_path=dag_path,
            spec_path=spec_path,
            review_path=review_path,
            deliverable_paths=deliverable_paths,
            rev_res=rev_res,
            confidence=confidence,
        )
        node = plan.get_node(node.id)

        if outcome.new_tickets:
            routing = self.regression.route_tickets(
                plan=plan,
                source_node=node,
                tickets=list(outcome.new_tickets),
                verdict="needs_amendment",
                rev_success=outcome.review_ok,
                dag_path=dag_path,
                confidence=confidence,
                rev_res=rev_res,
            )
            if routing == "full_invalidation":
                return
            if routing == "unknown_target":
                self._retry(
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    impl_res=rev_res,
                    confidence=confidence,
                    reason=(
                        "Regression ticket targeted unknown node(s): "
                        f"{[t.target_node for t in outcome.new_tickets]}"
                    ),
                )
                return

        if not res.applied:
            self._retry(
                plan=plan,
                node=node,
                dag_path=dag_path,
                impl_res=impl_res,
                confidence=confidence,
                reason=res.reason,
            )
            return

        archive_review(review_path)
        node.status = NodeStatus.PENDING
        node.last_error = (
            f"Spec amended (Amendment {res.next_n}) per {review_path.name}; "
            "re-run against the updated METHODOLOGY_SPEC.md."
        )
        save_dag_plan(plan, dag_path)
        self.ctx.emit_progress(
            f"[{node.id}] re-queued PENDING after {res.title} (no retry counted)"
        )

    def _approve(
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
        artifact_paths = sorted(
            p
            for p in phase_dir.rglob("*")
            if p.is_file()
            and not (p.name.startswith("job_") and p.name.endswith((".log", ".exit.tmp")))
        )
        awaiting_ids = [n.id for n in plan.nodes if n.status == NodeStatus.AWAITING_JOB]
        self.ctx.provenance.commit_phase(
            node_id=node.id,
            message=f"phase({node.id}): approved ({tier2_verdict})",
            artifact_paths=artifact_paths,
            data_paths=self.ctx.provenance_data_paths(include_blinded=plan.is_unblinded_node(node.id)),
            command=self.ctx.command_str,
            status="approved",
            exclude_phase_ids=awaiting_ids,
        )
        self.ctx.emit_progress(
            f"[{node.id}] APPROVED ({tier2_verdict}, confidence={confidence:.2f}, "
            f"total=${self.ctx.total_cost:.4f})"
        )
        self.regression.handle_inplace_approval_impact(
            plan=plan,
            node=node,
            review_path=review_path or (phase_dir / f"REVIEW_{node.id}.md"),
            dag_path=dag_path,
            prev_snapshot=prev_snapshot,
        )

    def _retry(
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
        self.append_attempt_reset(node.id)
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

    def append_attempt_reset(self, node_id: str) -> None:
        log_path = self.ctx.workspace_dir / "phases" / node_id / "commands.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": "attempt_reset",
            "node_id": node_id,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
