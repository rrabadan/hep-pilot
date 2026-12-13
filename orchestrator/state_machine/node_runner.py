"""Single-node execution: implementer, Tier-1 gate, Tier-2 review, retry, approval."""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import AgentResult, WorkspaceContext
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    GateDecision,
    NodeStatus,
    RegressionTicket,
    load_dag_plan,
    mark_tickets_resolved,
    parse_blinding_check,
    parse_regression_tickets,
    parse_review_verdict,
    save_dag_plan,
)
from orchestrator.state_machine.context import RunContext, dedupe_existing_paths, truncate_inline
from orchestrator.state_machine.regression import latest_phase_snapshot, snapshot_text_files
from orchestrator.state_machine.routing import (
    Action,
    Amend,
    Approve,
    Fail,
    FixInPlace,
    Halt,
    Invalidate,
    NodeFacts,
    Outcome,
    Requeue,
    Retry,
    decide,
)

_POST_REVIEW_HALT_VERDICTS = frozenset({"post_unblinding_change_requested", "amendment_requested"})


def _now_fs_clock() -> float:
    """Timestamp matching Linux filesystem mtime granularity (`CLOCK_REALTIME_COARSE`)."""
    if sys.platform == "linux" and hasattr(time, "clock_gettime"):
        try:
            return time.clock_gettime(getattr(time, "CLOCK_REALTIME_COARSE", 5))
        except OSError:
            pass
    return time.time()


def _halt(
    ctx: RunContext, plan: DagPlan, node: DagNode, dag_path: Path, *,
    tag: str, reason: str | None, agent_role: str, proposal: str,
    citations: Sequence[str] = (), ticket_ids: Sequence[str] = (),
    confidence: float | None = None, progress: str | None = None,
) -> None:
    """Set HALTED_HUMAN_GATE, save the DAG, log DECISION_LOG.jsonl, and emit progress."""
    node.status = NodeStatus.HALTED_HUMAN_GATE
    if reason is not None:
        node.last_error = reason
    save_dag_plan(plan, dag_path)
    ctx.decision_logger.log(
        DecisionLogEntry(
            node_id=node.id, agent_role=agent_role, proposal=proposal,
            citations=list(ticket_ids or citations),
            tier1_confidence=confidence, tier2_verdict=tag,
        )
    )
    ctx.emit_progress(progress or proposal)


def _count_spec_amendments(spec_path: Path) -> int:
    if not spec_path.is_file():
        return 0
    return sum(
        1
        for ln in spec_path.read_text(encoding="utf-8").splitlines()
        if ln.startswith("## Amendment ")
    )


def _build_node_facts(
    ctx: RunContext, plan: DagPlan, node: DagNode, spec_path: Path,
    *, is_inplace: bool, human_approved: bool = False,
) -> NodeFacts:
    topo = tuple(plan.topological_order())
    return NodeFacts(
        node_id=node.id, is_inplace=is_inplace,
        is_unblinded_node=plan.is_unblinded_node(node.id),
        run_unblinded=ctx.is_unblinded(plan), blinding_active=ctx.blinding_active,
        gated=ctx.mode == "gated", human_approved=human_approved,
        amendments_used=_count_spec_amendments(spec_path),
        max_amendments=ctx.thresholds_config.guardrails.max_spec_amendments,
        topo=topo, unblinded_targets=frozenset(nid for nid in topo if plan.is_unblinded_node(nid)),
    )


class NodeRunnerMixin:
    """Single-node execution: implementer, Tier-1 gate, Tier-2 review, retry, approval."""

    def _last_decision_entry(self, node_id: str) -> dict[str, object] | None:
        """Return the last DECISION_LOG.jsonl entry for `node_id`, or None."""
        log_path = self.ctx.workspace_dir / "DECISION_LOG.jsonl"
        if not log_path.is_file():
            return None
        last: dict[str, object] | None = None
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("node_id") == node_id:
                last = rec
        return last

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
                        p for p in dep_dir.iterdir()
                        if p.is_file() and not p.name.startswith(".")
                    )
                )
            review_file = dep_dir / f"REVIEW_{dep_id}.md"
            if review_file.is_file():
                collected.append(review_file)
        return collected

    def _execute_single_node(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path,
        spec_path: Path, methodology_text: str, tickets_path: Path,
    ) -> None:
        phase_dir = self.ctx.workspace_dir / "phases" / node.id
        phase_dir.mkdir(parents=True, exist_ok=True)
        node.status = NodeStatus.RUNNING
        save_dag_plan(plan, dag_path)
        attempt = f" (attempt {node.retries + 1})" if node.retries > 0 else ""
        self.ctx.emit_progress(f"[{node.id}] starting node '{node.name}'{attempt}")

        open_tickets = [
            t for t in parse_regression_tickets(tickets_path)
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
        relevant = dedupe_existing_paths([
            spec_path,
            self.ctx.workspace_dir / "DATA_PROFILE.md",
            self.ctx.workspace_dir / "ANALYSIS_INPUT.yaml",
            self.ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
            *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
            *self._collect_upstream_deliverables(plan, node),
            *prev_snapshot_files,
        ])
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

        node_unblinded = plan.is_unblinded_node(node.id)
        impl_task_prompt = f"{node.name}: {node.description}\nDeliverables: {node.deliverables}"
        if prev_snapshot is not None:
            impl_task_prompt += (
                f"\nRe-run context: previous snapshot is at {prev_snapshot} (text files in "
                "relevant_files). Reuse working code/data, edit incrementally, keep fixed seeds."
            )
        if node_unblinded and self.ctx.blinded_data_paths:
            blinded_list = ", ".join(str(p) for p in self.ctx.blinded_data_paths)
            impl_task_prompt += (
                f"\nUnblinded node: real blinded dataset paths: {blinded_list}. "
                "(DATA_PROFILE.md covers visible data only; start by checking "
                "blinded schema and event counts.)"
            )
        impl_ctx = WorkspaceContext(
            goal=plan.goal, workspace_dir=self.ctx.workspace_dir, repo_root=self.ctx.repo_root,
            role_name="implementer", node_id=node.id, task_prompt=impl_task_prompt,
            relevant_files=relevant, open_tickets=open_tickets,
            retry_feedback=retry_feedback, metadata={"unblinded": True} if node_unblinded else {},
        )
        attempt_started_at = _now_fs_clock()
        impl_res = self.roles.invoke("implementer", impl_ctx)
        self.ctx.check_budget()

        # TODO(async-compute): Support `JOB_HANDLE.yaml` -> `awaiting_job` before Tier-1 gate.
        node.status = NodeStatus.TIER1_GATE
        save_dag_plan(plan, dag_path)
        t1_eval = self.ctx.decision_gate.evaluate(
            node=node, agent_result=impl_res, phase_dir=phase_dir,
            methodology_excerpt=methodology_text, mode=self.ctx.mode,
            attempt_started_at=attempt_started_at, enforce_deliverable_freshness=not is_inplace,
            force_tier2_review=is_inplace or (self.ctx.blinding_active and not node_unblinded),
            is_unblinded=node_unblinded,
        )
        node.last_confidence = t1_eval.confidence
        self.ctx.emit_progress(
            f"[{node.id}] Tier-1 gate: confidence={t1_eval.confidence:.2f} -> "
            f"{t1_eval.decision.value} ({truncate_inline(t1_eval.rationale, 120)})"
        )

        if t1_eval.decision == GateDecision.AUTO_APPROVE:
            self._approve_node(
                plan=plan, node=node, dag_path=dag_path, phase_dir=phase_dir,
                tickets_path=tickets_path, impl_res=impl_res, confidence=t1_eval.confidence,
                tier2_verdict="auto_approved",
            )
            return

        if t1_eval.decision in (GateDecision.RETRY, GateDecision.HALT_HUMAN_GATE):
            t1_outcome = Outcome(
                tier1=t1_eval.decision, tier1_findings=tuple(t1_eval.findings),
                tier1_rationale=t1_eval.rationale,
            )
            t1_facts = _build_node_facts(self.ctx, plan, node, spec_path, is_inplace=is_inplace)
            self._route_post_review(
                plan=plan, node=node, dag_path=dag_path, spec_path=spec_path,
                tickets_path=tickets_path, phase_dir=phase_dir, review_path=review_path,
                prev_snapshot=prev_snapshot, outcome=t1_outcome,
                action=decide(t1_outcome, t1_facts), rev_res=impl_res, impl_res=impl_res,
                confidence=t1_eval.confidence, deliverable_paths=[],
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
        reviewer_relevant = dedupe_existing_paths([
            spec_path, self.ctx.workspace_dir / "DATA_PROFILE.md",
            self.ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
            *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
            *deliverable_paths, phase_dir / "smoke_test.log",
            *self._collect_upstream_deliverables(plan, node), *prev_snapshot_files,
        ])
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
                f"{prev_snapshot} (in relevant_files) and include a `## Comparison with "
                "previous result` section in REVIEW_<node>.md."
            )
            if has_approved_descendants:
                rev_task_prompt += (
                    "\nThis is an in-place fix with approved descendants: include a line "
                    "`Downstream impact: NONE` or `Downstream impact: CHANGED`."
                )
        if self.ctx.blinding_active and not node_unblinded:
            rev_task_prompt += (
                "\nBlinding check required: emit a line `Blinding check: PASS` or "
                "`Blinding check: VIOLATION` in REVIEW_<node>.md."
            )
        rev_meta: dict[str, object] = {
            "tier1_confidence": t1_eval.confidence, "tier1_rationale": t1_eval.rationale,
            "tier1_findings": list(t1_eval.findings),
            **({"unblinded": True} if node_unblinded else {}),
        }
        rev_ctx = WorkspaceContext(
            goal=plan.goal, workspace_dir=self.ctx.workspace_dir, repo_root=self.ctx.repo_root,
            role_name="adversarial_reviewer", node_id=node.id, task_prompt=rev_task_prompt,
            relevant_files=reviewer_relevant, metadata=rev_meta,
        )
        review_path.unlink(missing_ok=True)
        rev_res = self.roles.invoke("adversarial_reviewer", rev_ctx)
        self.ctx.check_budget()

        post_tickets = parse_regression_tickets(tickets_path)
        new_tickets = [
            t for t in post_tickets if t.status == "open" and t.ticket_id not in pre_open_ids
        ]
        file_verdict = parse_review_verdict(review_path)
        meta_verdict = str(rev_res.metadata.get("verdict", "")).strip().lower() or None
        found = [v for v in (file_verdict, meta_verdict) if v]
        non_approved = [v for v in found if v != "approved"]
        verdict = non_approved[0] if non_approved else ("approved" if found else None)
        blinding_check = (
            parse_blinding_check(review_path)
            if (self.ctx.blinding_active and not node_unblinded) else None
        )
        outcome = Outcome(
            tier1=t1_eval.decision, tier1_findings=tuple(t1_eval.findings),
            review_ok=rev_res.success, verdict=verdict, blinding_check=blinding_check,
            new_tickets=tuple(new_tickets), tier1_rationale=t1_eval.rationale,
            review_summary=rev_res.summary, review_error=rev_res.error,
        )
        facts = _build_node_facts(self.ctx, plan, node, spec_path, is_inplace=is_inplace)
        self._route_post_review(
            plan=plan, node=node, dag_path=dag_path, spec_path=spec_path,
            tickets_path=tickets_path, phase_dir=phase_dir, review_path=review_path,
            prev_snapshot=prev_snapshot, outcome=outcome, action=decide(outcome, facts),
            rev_res=rev_res, impl_res=impl_res, confidence=t1_eval.confidence,
            deliverable_paths=deliverable_paths,
        )

    def _route_post_review(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path, spec_path: Path,
        tickets_path: Path, phase_dir: Path, review_path: Path, prev_snapshot: Path | None,
        outcome: Outcome, action: Action, rev_res: AgentResult, impl_res: AgentResult,
        confidence: float, deliverable_paths: list[Path],
    ) -> None:
        match action:
            case Halt(tag=tag, reason=reason, ticket_ids=ticket_ids, source=source):
                if source == "implementer":
                    review_path.unlink(missing_ok=True)
                    src_res, cites = impl_res, impl_res.citations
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
                _halt(
                    self.ctx, plan, node, dag_path, tag=tag, reason=reason, agent_role=source,
                    proposal=src_res.summary if src_res else reason, citations=cites,
                    ticket_ids=ticket_ids, confidence=confidence, progress=prog,
                )
            case Fail(reason=reason):
                node.status = NodeStatus.FAILED
                node.last_error = reason
                save_dag_plan(plan, dag_path)
                self.ctx.decision_logger.log(DecisionLogEntry(
                    node_id=node.id, agent_role="orchestrator", proposal=reason,
                    tier1_confidence=confidence, tier2_verdict="failed_max_spec_amendments",
                ))
                self.ctx.emit_progress(f"[{node.id}] FAILED ({reason})")
                raise RuntimeError(reason)
            case Amend():
                self._handle_spec_amendment(
                    plan=plan, node=node, dag_path=dag_path, spec_path=spec_path,
                    phase_dir=phase_dir, review_path=review_path,
                    deliverable_paths=deliverable_paths, new_tickets=list(outcome.new_tickets),
                    rev_res=rev_res, impl_res=impl_res, confidence=confidence,
                )
            case Invalidate(tickets=tickets):
                self._apply_ticket_routing(
                    plan=plan, source_node=node, tickets=list(tickets), verdict=outcome.verdict,
                    rev_success=outcome.review_ok, dag_path=dag_path,
                    confidence=confidence, rev_res=rev_res,
                )
            case FixInPlace(tickets=tickets, source_action=source_action):
                self._apply_ticket_routing(
                    plan=plan, source_node=node, tickets=list(tickets), verdict=outcome.verdict,
                    rev_success=outcome.review_ok, dag_path=dag_path,
                    confidence=confidence, rev_res=rev_res,
                )
                self._route_post_review(
                    plan=plan, node=node, dag_path=dag_path, spec_path=spec_path,
                    tickets_path=tickets_path, phase_dir=phase_dir, review_path=review_path,
                    prev_snapshot=prev_snapshot, outcome=outcome, action=source_action,
                    rev_res=rev_res, impl_res=impl_res, confidence=confidence,
                    deliverable_paths=deliverable_paths,
                )
            case Approve(exclude_ids=exclude_ids):
                self._approve_node(
                    plan=plan, node=node, dag_path=dag_path, phase_dir=phase_dir,
                    tickets_path=tickets_path, impl_res=impl_res, confidence=confidence,
                    tier2_verdict="approved", exclude_ticket_ids=set(exclude_ids) or None,
                    review_path=review_path, prev_snapshot=prev_snapshot,
                )
            case Requeue():
                review_path.unlink(missing_ok=True)
                self.ctx.approved_gates.discard(node.id)
                node.status = NodeStatus.PENDING
                node.last_error = (
                    f"Re-queued after upstream in-place ticket(s): "
                    f"{', '.join(t.ticket_id for t in outcome.new_tickets)}."
                )
                save_dag_plan(plan, dag_path)
                self.ctx.emit_progress(
                    f"[{node.id}] re-queued PENDING after in-place regression (no retry counted)"
                )
            case Retry(reason=reason):
                self._handle_retry(
                    plan=plan, node=node, dag_path=dag_path, impl_res=impl_res,
                    confidence=confidence, reason=reason,
                )

    def _resume_post_review_approval(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path, spec_path: Path,
        tickets_path: Path, ticket_ids: list[str] | None = None,
    ) -> None:
        """Apply post-review routing (and/or spec amendment) after human gate approval."""
        phase_dir = self.ctx.workspace_dir / "phases" / node.id
        review_path = phase_dir / f"REVIEW_{node.id}.md"
        verdict = parse_review_verdict(review_path)
        node_unblinded = plan.is_unblinded_node(node.id)
        blinding_check = (
            parse_blinding_check(review_path)
            if (self.ctx.blinding_active and not node_unblinded) else None
        )
        if ticket_ids is None:
            raw_citations = (self._last_decision_entry(node.id) or {}).get("citations")
            ticket_ids = (
                [str(c) for c in raw_citations if c] if isinstance(raw_citations, list) else []
            )
        allowed_ids = set(ticket_ids)
        open_tickets = [
            t for t in parse_regression_tickets(tickets_path)
            if t.status == "open" and t.ticket_id in allowed_ids
        ]
        verdict_tag = (
            "post_unblinding_change_approved"
            if self.ctx.is_unblinded(plan)
            else "amendment_approved"
        )
        self.ctx.decision_logger.log(DecisionLogEntry(
            node_id=node.id, agent_role="orchestrator",
            proposal=f"Human approved post-review routing for '{node.id}' (verdict={verdict})",
            citations=[t.ticket_id for t in open_tickets],
            tier1_confidence=node.last_confidence, tier2_verdict=verdict_tag,
        ))
        self.ctx.emit_progress(f"[{node.id}] human approved post-review routing ({verdict_tag})")
        deliverable_paths = [
            phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
        ]
        summary_res = AgentResult(success=True, summary=f"Human approved ({verdict_tag})")
        outcome = Outcome(
            tier1=GateDecision.ESCALATE_TIER2, review_ok=True, verdict=verdict,
            blinding_check=blinding_check, new_tickets=tuple(open_tickets),
            review_summary=summary_res.summary,
        )
        facts = _build_node_facts(
            self.ctx, plan, node, spec_path,
            is_inplace=any(
                plan.get_node(nid).status == NodeStatus.APPROVED
                for nid in plan.downstream_nodes(node.id)
            ),
            human_approved=True,
        )
        self._route_post_review(
            plan=plan, node=node, dag_path=dag_path, spec_path=spec_path,
            tickets_path=tickets_path, phase_dir=phase_dir, review_path=review_path,
            prev_snapshot=latest_phase_snapshot(self.ctx.workspace_dir, node.id),
            outcome=outcome, action=decide(outcome, facts), rev_res=summary_res,
            impl_res=summary_res,
            confidence=node.last_confidence if node.last_confidence is not None else 0.9,
            deliverable_paths=deliverable_paths,
        )

    def _validate_spec_amendment(
        self, *, old_spec: str, spec_path: Path, dag_path: Path,
        old_nodes_by_id: dict[str, DagNode], amend_res: AgentResult,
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

    def _handle_spec_amendment(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path, spec_path: Path,
        phase_dir: Path, review_path: Path, deliverable_paths: list[Path],
        new_tickets: list[RegressionTicket], rev_res: AgentResult,
        impl_res: AgentResult, confidence: float,
    ) -> None:
        """Snapshot, run lead_architect amend pass, validate/rollback, merge DAG, and route."""
        old_spec = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
        next_n = _count_spec_amendments(spec_path) + 1
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        snap_dir = self.ctx.workspace_dir / ".invalidated" / f"{stamp}_amendment_{node.id}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        for p in (spec_path, dag_path):
            if p.exists():
                shutil.copy2(p, snap_dir / p.name)

        old_nodes_by_id = {n.id: n.model_copy(deep=True) for n in plan.nodes}
        amend_relevant = dedupe_existing_paths([
            spec_path, dag_path, self.ctx.workspace_dir / "DATA_PROFILE.md",
            review_path, *deliverable_paths,
        ])
        amend_ctx = WorkspaceContext(
            goal=plan.goal, workspace_dir=self.ctx.workspace_dir, repo_root=self.ctx.repo_root,
            role_name="lead_architect", node_id=f"amend_{node.id}", pass_name="amend",
            task_prompt=(
                f"Amend METHODOLOGY_SPEC.md per {review_path.name}: append "
                f"`## Amendment {next_n} ({node.id}) — <title>` with empirical evidence and "
                "citations (justifying any deviation from a core reference). You may edit or add "
                "non-approved nodes in DAG_PLAN.yaml, but never modify approved nodes' ids, "
                "depends_on, or deliverables, and never flip human_gate or "
                "requires_unblinded_data on any existing node."
            ),
            relevant_files=amend_relevant,
        )
        amend_res = self.roles.invoke("lead_architect", amend_ctx)
        self.ctx.check_budget()

        updated_plan, validation_err = self._validate_spec_amendment(
            old_spec=old_spec, spec_path=spec_path, dag_path=dag_path,
            old_nodes_by_id=old_nodes_by_id, amend_res=amend_res,
        )
        if validation_err is not None or updated_plan is None:
            for p in (spec_path, dag_path):
                if (snap_dir / p.name).is_file():
                    shutil.copy2(snap_dir / p.name, p)
            if new_tickets and self._apply_ticket_routing(
                plan=plan, source_node=node, tickets=new_tickets, verdict="needs_amendment",
                rev_success=rev_res.success, dag_path=dag_path, confidence=confidence,
                rev_res=rev_res,
            ):
                return
            self._handle_retry(
                plan=plan, node=node, dag_path=dag_path, impl_res=impl_res,
                confidence=confidence, reason=f"Spec amendment rolled back: {validation_err}",
            )
            return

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
        node = plan.get_node(node.id)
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
        self.ctx.provenance.commit_phase(
            node_id=f"amend_{node.id}", message=f"amend({node.id}): {amendment_title}",
            artifact_paths=[spec_path, dag_path, review_path],
            data_paths=self.ctx.provenance_data_paths(include_blinded=False),
            command=self.ctx.command_str, status="amended",
        )
        self.ctx.decision_logger.log(DecisionLogEntry(
            node_id=f"amend_{node.id}", agent_role="lead_architect",
            proposal=f"{amendment_title} (phases/{node.id}/{review_path.name})",
            citations=list(rev_res.citations or amend_res.citations),
            tier1_confidence=confidence, tier2_verdict="amended",
        ))
        self.ctx.emit_progress(f"[{node.id}] applied spec {amendment_title}")

        if new_tickets and self._apply_ticket_routing(
            plan=plan, source_node=node, tickets=new_tickets, verdict="needs_amendment",
            rev_success=rev_res.success, dag_path=dag_path, confidence=confidence, rev_res=rev_res,
        ):
            return

        review_path.unlink(missing_ok=True)
        node.status = NodeStatus.PENDING
        node.last_error = (
            f"Spec amended (Amendment {next_n}) per {review_path.name}; "
            "re-run against the updated METHODOLOGY_SPEC.md."
        )
        save_dag_plan(plan, dag_path)
        self.ctx.emit_progress(
            f"[{node.id}] re-queued PENDING after {amendment_title} (no retry counted)"
        )

    def _approve_node(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path, phase_dir: Path,
        tickets_path: Path, impl_res: AgentResult, confidence: float, tier2_verdict: str,
        exclude_ticket_ids: set[str] | None = None, review_path: Path | None = None,
        prev_snapshot: Path | None = None,
    ) -> None:
        node.status = NodeStatus.APPROVED
        node.last_error = None
        save_dag_plan(plan, dag_path)
        mark_tickets_resolved(node.id, tickets_path, exclude_ids=exclude_ticket_ids)
        self.ctx.decision_logger.log(DecisionLogEntry(
            node_id=node.id, agent_role="implementer", proposal=impl_res.summary,
            alternatives_rejected=impl_res.alternatives_rejected, citations=impl_res.citations,
            tier1_confidence=confidence, tier2_verdict=tier2_verdict,
        ))
        artifact_paths = sorted(p for p in phase_dir.rglob("*") if p.is_file())
        self.ctx.provenance.commit_phase(
            node_id=node.id, message=f"phase({node.id}): approved ({tier2_verdict})",
            artifact_paths=artifact_paths,
            data_paths=self.ctx.provenance_data_paths(include_blinded=plan.is_unblinded_node(node.id)),
            command=self.ctx.command_str, status="approved",
        )
        self.ctx.emit_progress(
            f"[{node.id}] APPROVED ({tier2_verdict}, confidence={confidence:.2f}, "
            f"total=${self.ctx.total_cost:.4f})"
        )
        self._handle_inplace_approval_impact(
            plan=plan, node=node, review_path=review_path or (phase_dir / f"REVIEW_{node.id}.md"),
            dag_path=dag_path, prev_snapshot=prev_snapshot,
        )

    def _handle_retry(
        self, *, plan: DagPlan, node: DagNode, dag_path: Path,
        impl_res: AgentResult, confidence: float, reason: str,
    ) -> None:
        node.retries += 1
        node.last_error = reason
        max_retries = self.ctx.thresholds_config.guardrails.max_retries_per_node
        if node.retries > max_retries:
            node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            self.ctx.decision_logger.log(DecisionLogEntry(
                node_id=node.id, agent_role="implementer", proposal=impl_res.summary,
                citations=impl_res.citations, tier1_confidence=confidence,
                tier2_verdict="failed_max_retries",
            ))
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
        self.ctx.decision_logger.log(DecisionLogEntry(
            node_id=node.id, agent_role="implementer", proposal=impl_res.summary,
            citations=impl_res.citations, tier1_confidence=confidence,
            tier2_verdict=f"retry_{node.retries}",
        ))
        self.ctx.emit_progress(
            f"[{node.id}] retry {node.retries}/{max_retries} scheduled: {truncate_inline(reason)}"
        )
