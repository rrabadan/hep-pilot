"""Single-node execution: implementer, Tier-1 gate, Tier-2 review, and action dispatch."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from orchestrator.decision_gate import Tier1Evaluation, _parse_iso_epoch, evaluate_tier1
from orchestrator.harness_adapter import AgentResult, WorkspaceContext
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    GateDecision,
    JobHandle,
    NodeStatus,
    parse_blinding_check,
    parse_regression_tickets,
    parse_review_verdict,
)
from orchestrator.state_machine.amendment import count_spec_amendments
from orchestrator.state_machine.context import RunContext, dedupe_existing_paths, truncate_inline
from orchestrator.state_machine.executor import Executor, archive_review
from orchestrator.state_machine.jobs import JobHandler
from orchestrator.state_machine.regression import latest_phase_snapshot, snapshot_text_files
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.state_machine.routing import Fail, NodeFacts, Outcome, decide


def _now_fs_clock() -> float:
    """Timestamp matching Linux filesystem mtime granularity (`CLOCK_REALTIME_COARSE`)."""
    if sys.platform == "linux" and hasattr(time, "clock_gettime"):
        try:
            return time.clock_gettime(getattr(time, "CLOCK_REALTIME_COARSE", 5))
        except OSError:
            pass
    return time.time()


def _has_nonempty_deliverables(phase_dir: Path, deliverables: list[str]) -> bool:
    for rel in deliverables:
        target = phase_dir / rel
        if not target.exists():
            return False
        if target.is_file() and target.stat().st_size == 0:
            return False
        if target.is_dir() and not any(target.iterdir()):
            return False
    return True


def _build_node_facts(
    ctx: RunContext,
    plan: DagPlan,
    node: DagNode,
    spec_path: Path,
    *,
    is_inplace: bool,
    human_approved: bool = False,
    jobs_used: int = 0,
) -> NodeFacts:
    topo = tuple(plan.topological_order())
    return NodeFacts(
        node_id=node.id,
        is_inplace=is_inplace,
        is_unblinded_node=plan.is_unblinded_node(node.id),
        run_unblinded=ctx.is_unblinded(plan),
        blinding_active=ctx.blinding_active,
        gated=ctx.mode == "gated",
        human_approved=human_approved,
        amendments_used=count_spec_amendments(spec_path),
        max_amendments=ctx.thresholds_config.guardrails.max_spec_amendments,
        topo=topo,
        unblinded_targets=frozenset(nid for nid in topo if plan.is_unblinded_node(nid)),
        jobs_used=jobs_used,
        max_jobs=ctx.thresholds_config.guardrails.max_jobs_per_node,
    )


class NodeRunner:
    """Runs implementer, Tier-1 gate, and Tier-2 reviewer, then delegates routing to Executor."""

    def __init__(
        self,
        ctx: RunContext,
        roles: RoleRunner,
        executor: Executor,
        jobs: JobHandler,
    ) -> None:
        self.ctx = ctx
        self.roles = roles
        self.executor = executor
        self.jobs = jobs
        self._attempt_starts: dict[str, float] = {}
        self._resume_review_only: set[str] = set()

    def mark_resume_review_only(self, node_id: str) -> None:
        """Skip implementer+Tier-1 on next run when resuming an interrupted Tier-2 review."""
        self._resume_review_only.add(node_id)

    def _log_stage(
        self, node_id: str, tag: str, proposal: str, *, confidence: float | None = None
    ) -> None:
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=node_id,
                agent_role="orchestrator",
                proposal=proposal,
                tier1_confidence=confidence,
                tier2_verdict=tag,
            )
        )

    def last_decision_entry(self, node_id: str) -> dict[str, object] | None:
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

    def run_node(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        tickets_path: Path,
        collect_handle: JobHandle | None = None,
    ) -> None:
        """Execute implementer, Tier-1 gate, and Tier-2 reviewer, then apply `decide()`."""
        phase_dir = self.ctx.workspace_dir / "phases" / node.id
        phase_dir.mkdir(parents=True, exist_ok=True)
        self.executor.set_status(plan, node, NodeStatus.RUNNING, dag_path)
        if collect_handle is not None:
            start_msg = f"Collecting finished job {collect_handle.job_id}"
            self.ctx.emit_progress(f"[{node.id}] collecting finished job {collect_handle.job_id}")
        else:
            attempt = f" (attempt {node.retries + 1})" if node.retries > 0 else ""
            start_msg = f"Starting node '{node.name}'{attempt}"
            self.ctx.emit_progress(f"[{node.id}] starting node '{node.name}'{attempt}")
        self._log_stage(node.id, "node_started", start_msg)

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
        if collect_handle is not None:
            relevant = dedupe_existing_paths([*relevant, phase_dir / "JOB_HANDLE.yaml"])
            log_tail = self.jobs.fetch_logs(node.id, collect_handle)
            collect_note = (
                f"\nCollect instruction: {collect_handle.collect}"
                if collect_handle.collect
                else ""
            )
            impl_task_prompt += (
                f"\nCollect turn for completed async job {collect_handle.job_id} "
                f"(backend={collect_handle.backend}):{collect_note}\n"
                "Verify outputs against METHODOLOGY_SPEC.md and finalize phase deliverables.\n"
                f"Job log tail:\n{log_tail}"
            )
            attempt_started_at = self._recover_attempt_start(node.id, collect_handle, phase_dir)
        else:
            attempt_started_at = _now_fs_clock()

        skip_impl = (node.id in self._resume_review_only) and _has_nonempty_deliverables(
            phase_dir, node.deliverables
        )
        self._resume_review_only.discard(node.id)
        apply_base = {
            "plan": plan, "node": node, "dag_path": dag_path, "spec_path": spec_path,
            "tickets_path": tickets_path, "phase_dir": phase_dir, "review_path": review_path,
            "prev_snapshot": prev_snapshot,
        }
        if skip_impl:
            impl_res = AgentResult(success=True, summary="Resuming Tier-2 review.")
            t1_eval = Tier1Evaluation(
                confidence=1.0,
                decision=GateDecision.ESCALATE_TIER2,
                rationale="Resuming interrupted Tier-2 review.",
            )
            deliverable_paths = [
                phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
            ]
            self.ctx.emit_progress(
                f"[{node.id}] deliverables intact; resuming directly at Tier-2 review"
            )
        else:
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
                metadata={"unblinded": True} if node_unblinded else {},
            )
            impl_res = self.roles.invoke("implementer", impl_ctx)
            self.ctx.check_budget()

            pending = self.jobs.find_pending_handle(
                node.id, attempt_started_at=attempt_started_at
            )
            if pending is not None:
                job_outcome = Outcome(job_submitted=True)
                job_facts = _build_node_facts(
                    self.ctx, plan, node, spec_path, is_inplace=is_inplace,
                    jobs_used=self.jobs.jobs_used(node.id),
                )
                job_action = decide(job_outcome, job_facts)
                if isinstance(job_action, Fail):
                    self.jobs.cancel_node(node.id)
                else:
                    self._attempt_starts[node.id] = attempt_started_at
                self.executor.apply(
                    job_action, outcome=job_outcome, rev_res=impl_res, impl_res=impl_res,
                    confidence=0.0, deliverable_paths=[], **apply_base,  # type: ignore[arg-type]
                )
                return

            self.executor.set_status(plan, node, NodeStatus.TIER1_GATE, dag_path)
            t1_eval = evaluate_tier1(
                node=node, agent_result=impl_res, phase_dir=phase_dir, mode=self.ctx.mode,
                attempt_started_at=attempt_started_at,
                enforce_deliverable_freshness=not is_inplace,
                allow_partial_freshness=(prev_snapshot is None or node.retries > 0),
                is_unblinded=node_unblinded,
            )
            node.last_confidence = t1_eval.confidence
            self._log_stage(
                node.id,
                f"tier1_{t1_eval.decision.value}",
                t1_eval.rationale,
                confidence=t1_eval.confidence,
            )
            self.ctx.emit_progress(
                f"[{node.id}] Tier-1 gate: confidence={t1_eval.confidence:.2f} -> "
                f"{t1_eval.decision.value} ({truncate_inline(t1_eval.rationale, 120)})"
            )

            if t1_eval.decision in (GateDecision.RETRY, GateDecision.HALT_HUMAN_GATE):
                t1_outcome = Outcome(
                    tier1=t1_eval.decision, tier1_findings=tuple(t1_eval.findings),
                    tier1_rationale=t1_eval.rationale,
                )
                t1_facts = _build_node_facts(
                    self.ctx, plan, node, spec_path, is_inplace=is_inplace
                )
                self.executor.apply(
                    decide(t1_outcome, t1_facts), outcome=t1_outcome, rev_res=impl_res,
                    impl_res=impl_res, confidence=t1_eval.confidence,
                    deliverable_paths=[], **apply_base,  # type: ignore[arg-type]
                )
                return
            deliverable_paths = [
                phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
            ]

        # Escalate to Tier-2 Adversarial Reviewer
        self.executor.set_status(plan, node, NodeStatus.TIER2_REVIEW, dag_path)
        self._log_stage(
            node.id,
            "tier2_started",
            f"Starting Tier-2 review for '{node.id}'",
            confidence=t1_eval.confidence,
        )
        pre_open_ids = {
            t.ticket_id for t in parse_regression_tickets(tickets_path) if t.status == "open"
        }
        reviewer_relevant = dedupe_existing_paths([
            spec_path,
            self.ctx.workspace_dir / "DATA_PROFILE.md",
            self.ctx.workspace_dir / "INDEXED_REFERENCES.yaml",
            *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
            *deliverable_paths,
            phase_dir / "smoke_test.log",
            *self._collect_upstream_deliverables(plan, node),
            *prev_snapshot_files,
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
            "tier1_confidence": t1_eval.confidence,
            "tier1_rationale": t1_eval.rationale,
            "tier1_findings": list(t1_eval.findings),
            **({"unblinded": True} if node_unblinded else {}),
        }
        rev_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.ctx.workspace_dir,
            repo_root=self.ctx.repo_root,
            role_name="adversarial_reviewer",
            node_id=node.id,
            task_prompt=rev_task_prompt,
            relevant_files=reviewer_relevant,
            metadata=rev_meta,
        )
        archive_review(review_path)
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
            if (self.ctx.blinding_active and not node_unblinded)
            else None
        )
        outcome = Outcome(
            tier1=t1_eval.decision,
            tier1_findings=tuple(t1_eval.findings),
            review_ok=rev_res.success,
            verdict=verdict,
            blinding_check=blinding_check,
            new_tickets=tuple(new_tickets),
            tier1_rationale=t1_eval.rationale,
            review_summary=rev_res.summary,
            review_error=rev_res.error,
        )
        facts = _build_node_facts(self.ctx, plan, node, spec_path, is_inplace=is_inplace)
        self.executor.apply(
            decide(outcome, facts), outcome=outcome, rev_res=rev_res, impl_res=impl_res,
            confidence=t1_eval.confidence, deliverable_paths=deliverable_paths, **apply_base,  # type: ignore[arg-type]
        )

    def _recover_attempt_start(
        self, node_id: str, handle: JobHandle, phase_dir: Path
    ) -> float:
        saved = self._attempt_starts.pop(node_id, None)
        if saved is not None:
            return saved
        submitted = _parse_iso_epoch(handle.submitted_at)
        handle_path = phase_dir / "JOB_HANDLE.yaml"
        mtime = handle_path.stat().st_mtime if handle_path.is_file() else time.time()
        base = submitted if submitted is not None else mtime
        return min(base - 1.0, mtime)

    def resume_post_review_approval(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        tickets_path: Path,
        ticket_ids: list[str] | None = None,
    ) -> None:
        """Apply post-review routing (and/or spec amendment) after human gate approval."""
        phase_dir = self.ctx.workspace_dir / "phases" / node.id
        review_path = phase_dir / f"REVIEW_{node.id}.md"
        verdict = parse_review_verdict(review_path)
        node_unblinded = plan.is_unblinded_node(node.id)
        blinding_check = (
            parse_blinding_check(review_path)
            if (self.ctx.blinding_active and not node_unblinded)
            else None
        )
        if ticket_ids is None:
            raw_citations = (self.last_decision_entry(node.id) or {}).get("citations")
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
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role="orchestrator",
                proposal=f"Human approved post-review routing for '{node.id}' (verdict={verdict})",
                citations=[t.ticket_id for t in open_tickets],
                tier1_confidence=node.last_confidence,
                tier2_verdict=verdict_tag,
            )
        )
        self.ctx.emit_progress(f"[{node.id}] human approved post-review routing ({verdict_tag})")
        deliverable_paths = [
            phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
        ]
        summary_res = AgentResult(success=True, summary=f"Human approved ({verdict_tag})")
        outcome = Outcome(
            tier1=GateDecision.ESCALATE_TIER2,
            review_ok=True,
            verdict=verdict,
            blinding_check=blinding_check,
            new_tickets=tuple(open_tickets),
            review_summary=summary_res.summary,
        )
        facts = _build_node_facts(
            self.ctx,
            plan,
            node,
            spec_path,
            is_inplace=any(
                plan.get_node(nid).status == NodeStatus.APPROVED
                for nid in plan.downstream_nodes(node.id)
            ),
            human_approved=True,
        )
        self.executor.apply(
            decide(outcome, facts),
            plan=plan,
            node=node,
            dag_path=dag_path,
            spec_path=spec_path,
            tickets_path=tickets_path,
            phase_dir=phase_dir,
            review_path=review_path,
            prev_snapshot=latest_phase_snapshot(self.ctx.workspace_dir, node.id),
            outcome=outcome,
            rev_res=summary_res,
            impl_res=summary_res,
            confidence=node.last_confidence if node.last_confidence is not None else 0.9,
            deliverable_paths=deliverable_paths,
        )
