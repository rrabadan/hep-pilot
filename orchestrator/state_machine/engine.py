"""OrchestratorEngine: deterministic DAG control plane."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from orchestrator.environment import EnvironmentManager
from orchestrator.harness_adapter import (
    AgentResult,
    MockHandler,
    RateLimitedError,
    is_rate_limit_text,
)
from orchestrator.mcp_client import McpToolClient
from orchestrator.schemas import (
    BLINDED_PATH_PLACEHOLDER,
    AnalysisInput,
    DagNode,
    DagPlan,
    DecisionLogEntry,
    EnvironmentSpec,
    GateDecision,
    HarnessesConfig,
    McpServersConfig,
    NodeStatus,
    ResearchRequestsError,
    ThresholdsConfig,
    load_analysis_input,
    load_dag_plan,
    load_research_requests,
    parse_regression_tickets,
    save_dag_plan,
)
from orchestrator.state_machine.amendment import AmendmentHandler
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.executor import POST_REVIEW_HALT_VERDICTS, Executor
from orchestrator.state_machine.jobs import JobHandler
from orchestrator.state_machine.node_runner import NodeRunner
from orchestrator.state_machine.planning import PlanningRunner
from orchestrator.state_machine.regression import RegressionHandler
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.state_machine.routing import Outcome, Retry
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
)


class OrchestratorEngine:
    """Deterministic control-plane state machine for HEP autonomous analyses."""

    def __init__(
        self,
        *,
        repo_root: Path,
        workspace_dir: Path,
        harnesses_config: HarnessesConfig,
        thresholds_config: ThresholdsConfig,
        mcp_config: McpServersConfig,
        mode: str = "autonomous",
        override_adapter: str | None = None,
        mock_handlers: dict[str, MockHandler] | None = None,
        mcp_client: McpToolClient | None = None,
        benchmark_defect: bool = False,
        command_str: str = "hep-pilot run",
        progress_callback: Callable[[str], None] | None = None,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
        poll_sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.ctx = RunContext(
            repo_root=repo_root,
            workspace_dir=workspace_dir,
            harnesses_config=harnesses_config,
            thresholds_config=thresholds_config,
            mcp_config=mcp_config,
            mode=mode,
            override_adapter=override_adapter,
            mock_handlers=mock_handlers,
            mcp_client=mcp_client,
            benchmark_defect=benchmark_defect,
            command_str=command_str,
            progress_callback=progress_callback,
            max_full_hash_bytes=max_full_hash_bytes,
        )
        self._poll_sleep_fn = poll_sleep_fn
        self.roles = RoleRunner(self.ctx)
        self.planning = PlanningRunner(self.ctx, self.roles)
        self.jobs = JobHandler(self.ctx)
        self.regression = RegressionHandler(self.ctx, cancel_job=self.jobs.cancel_node)
        self.amendment = AmendmentHandler(self.ctx, self.roles)
        self.executor = Executor(self.ctx, self.regression, self.amendment)
        self.node_runner = NodeRunner(self.ctx, self.roles, self.executor, self.jobs)

    @property
    def total_cost_usd(self) -> float:
        """Total agent spend so far (used by the CLI summary)."""
        return self.ctx.total_cost

    def run(
        self,
        *,
        goal: str,
        analysis_input: AnalysisInput | None = None,
        resume: bool = False,
        restart_planning: bool = False,
        approved_gates: set[str] | None = None,
        planning_only: bool = False,
        allow_blocked: bool = False,
        stop_after: str | None = None,
    ) -> DagPlan | None:
        """Execute Planning (unless resuming an existing DAG) and the deterministic DAG loop.

        With `planning_only`, stop once Planning has produced the plan; a later `--resume`
        run executes the DAG nodes. With `stop_after` ("plan" or "gather"), stop earlier
        and return None; `--resume` continues from there.
        """
        approved_gate_set = set(approved_gates or ())
        self.ctx.approved_gates = approved_gate_set
        dag_path = self.ctx.workspace_dir / "DAG_PLAN.yaml"
        spec_path = self.ctx.workspace_dir / "METHODOLOGY_SPEC.md"
        self.planning.guard_can_start(
            reuse_research=resume, restart_planning=restart_planning
        )

        if analysis_input is None and resume:
            snapshot = self.ctx.workspace_dir / "ANALYSIS_INPUT.yaml"
            if snapshot.is_file():
                analysis_input = load_analysis_input(snapshot)
        if analysis_input is not None and any(
            ds.path.strip() == BLINDED_PATH_PLACEHOLDER
            or any(a.strip() == BLINDED_PATH_PLACEHOLDER for a in ds.aliases)
            for ds in analysis_input.datasets
        ):
            raise ValueError(
                "Workspace ANALYSIS_INPUT.yaml has redacted blinded dataset path(s); "
                "pass --input <ANALYSIS_INPUT.yaml> with --resume."
            )

        # The data profiler reads the datasets through `hep-run`, so with visible datasets the
        # environment is needed during Planning already.
        has_datasets = bool(
            analysis_input
            and any((not ds.blinded) or ds.blinded_view for ds in analysis_input.datasets)
        )
        bootstrapped = False
        # Verify pixi/uv before Planning starts so a missing manager fails with 0 LLM spend.
        self._check_environment_tool(analysis_input)
        self.ctx.provenance.ensure_repo()
        if not (resume and dag_path.exists() and spec_path.exists()):
            self.ctx.emit_progress(
                f"Planning: starting (mode={self.ctx.mode}, workspace={self.ctx.workspace_dir})"
            )
            if has_datasets:
                self._bootstrap_environment(analysis_input)
                bootstrapped = True
            finished = self.planning.run(
                goal,
                analysis_input=analysis_input,
                allow_blocked=allow_blocked,
                reuse_research=resume,
                restart_planning=restart_planning,
                stop_after=stop_after,
            )
            if not finished:
                return None
            plan = load_dag_plan(dag_path)
        else:
            if stop_after:  # Planning is skipped, so there is nothing to stop after
                self.ctx.emit_progress(
                    f"Planning is already complete (DAG_PLAN.yaml exists); stopping before "
                    f"DAG execution because --stop-after {stop_after} was given."
                )
                return None
            plan = load_dag_plan(dag_path)
            self._register_data_targets(analysis_input)
            approved_count = sum(1 for n in plan.nodes if n.status == NodeStatus.APPROVED)
            self.ctx.emit_progress(
                f"Resuming DAG '{plan.analysis_name}' "
                f"({approved_count}/{len(plan.nodes)} nodes approved)"
            )

        if planning_only:
            self.ctx.emit_progress(
                f"Planning complete ({len(plan.nodes)} nodes planned); stopping before DAG "
                f"execution. Review the workspace, then re-run with --resume."
            )
            return plan

        if not bootstrapped:
            self._bootstrap_environment(analysis_input)

        if resume:
            inflight_changed = False
            for node in plan.nodes:
                if node.status in (
                    NodeStatus.RUNNING,
                    NodeStatus.TIER1_GATE,
                    NodeStatus.TIER2_REVIEW,
                ):
                    prev = node.status.value
                    if node.status == NodeStatus.TIER2_REVIEW:
                        self.node_runner.mark_resume_review_only(node.id)
                    else:
                        self.executor.append_attempt_reset(node.id)
                    node.status = NodeStatus.PENDING
                    self.ctx.approved_gates.add(node.id)
                    inflight_changed = True
                    self.ctx.emit_progress(f"[{node.id}] resuming interrupted node (was {prev})")
            if inflight_changed:
                save_dag_plan(plan, dag_path)

        if resume and self.ctx.approved_gates:
            tickets_path = self.ctx.workspace_dir / "REGRESSION_TICKETS.md"
            for node in list(plan.nodes):
                if (
                    node.id in self.ctx.approved_gates
                    and node.status == NodeStatus.HALTED_HUMAN_GATE
                ):
                    last_entry = self.node_runner.last_decision_entry(node.id)
                    last_verdict = last_entry.get("tier2_verdict") if last_entry else None
                    if last_verdict in POST_REVIEW_HALT_VERDICTS:
                        raw_citations = last_entry.get("citations") if last_entry else None
                        ticket_ids = (
                            [str(c) for c in raw_citations if c]
                            if isinstance(raw_citations, list)
                            else []
                        )
                        self.node_runner.resume_post_review_approval(
                            plan=plan,
                            node=node,
                            dag_path=dag_path,
                            spec_path=spec_path,
                            tickets_path=tickets_path,
                            ticket_ids=ticket_ids,
                        )
                    else:
                        last_agent = last_entry.get("agent_role") if last_entry else None
                        if last_agent in ("implementer", "adversarial_reviewer"):
                            node.retries = 0
                            if is_rate_limit_text(node.last_error):
                                node.last_error = None
                        self.executor.append_attempt_reset(node.id)
                        node.status = NodeStatus.PENDING
                        save_dag_plan(plan, dag_path)

        try:
            final_plan = self._run_dag_loop(plan, dag_path)
        except RateLimitedError as exc:
            self.ctx.emit_progress(
                f"Run paused on LLM usage/rate limit (not counted as a failure): {exc}. "
                "Resume after quota resets with --resume."
            )
            return plan
        self.ctx.emit_progress(
            f"Run finished: complete={final_plan.is_complete()}, "
            f"total_cost=${self.ctx.total_cost:.4f}"
        )
        return final_plan

    def _is_mock_run(self) -> bool:
        return self.ctx.override_adapter == "mock" or (
            self.ctx.override_adapter is None
            and bool(self.ctx.harnesses_config.roles)
            and all(r.adapter == "mock" for r in self.ctx.harnesses_config.roles.values())
        )

    def _env_manager(self, analysis_input: AnalysisInput | None) -> EnvironmentManager:
        spec = analysis_input.environment if analysis_input is not None else EnvironmentSpec()
        return EnvironmentManager(self.ctx.workspace_dir, spec, is_mock=self._is_mock_run())

    def _check_environment_tool(self, analysis_input: AnalysisInput | None) -> None:
        """Fail early before Planning if the resolved environment manager is unavailable."""
        env_mgr = self._env_manager(analysis_input)
        if env_mgr.enabled:
            env_mgr.check_tool()

    def _register_data_targets(self, analysis_input: AnalysisInput | None) -> None:
        """Record the datasets for provenance when Planning is skipped (a resumed run)."""
        if analysis_input is not None:
            for ds in analysis_input.datasets:
                self.ctx.register_data_target(ds.path, blinded=ds.blinded)
                if ds.blinded:
                    for alias in ds.aliases:
                        self.ctx.register_data_target(alias, blinded=True)
                if ds.blinded_view:
                    self.ctx.register_data_target(
                        ds.blinded_view, blinded=False, blinded_view=True
                    )
        req_path = self.ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        if req_path.exists():
            try:
                for p in load_research_requests(req_path).data_profile_request.data_paths:
                    if not self.ctx.is_blinded_path(p):
                        self.ctx.register_data_target(p)
            except ResearchRequestsError as exc:
                self.ctx.emit_progress(
                    f"Data paths from RESEARCH_REQUESTS.yaml not recorded: {exc}"
                )

    def _bootstrap_environment(self, analysis_input: AnalysisInput | None) -> None:
        """Create/refresh the analysis environment (idempotent).

        Implementers need it, through `hep-run`; so does the data profiler when datasets
        are declared.
        """
        env_mgr = self._env_manager(analysis_input)
        if env_mgr.enabled:
            self.ctx.emit_progress(
                f"Bootstrapping {env_mgr.resolved_manager} environment "
                f"in {self.ctx.workspace_dir}..."
            )
            env_mgr.bootstrap()

    def _build_gate_halt_summary(
        self, plan: DagPlan, node: DagNode, tickets_path: Path
    ) -> str:
        """Summarize ancestors, reviews, open tickets, sensitivity outputs, and resume cmd."""
        kind = "unblinding human_gate" if node.requires_unblinded_data else "human_gate"
        ancestors = plan.ancestors(node.id)
        anc_entries: list[str] = []
        sens_deliverables: list[str] = []
        sens_keywords = ("sensitiv", "pseudo", "asimov", "expected")
        for aid in ancestors:
            a_node = plan.get_node(aid)
            rev_path = self.ctx.workspace_dir / "phases" / aid / f"REVIEW_{aid}.md"
            rev_label = f"phases/{aid}/REVIEW_{aid}.md" if rev_path.is_file() else "no review"
            anc_entries.append(f"{aid} [{a_node.status.value}, {rev_label}]")
            node_matches = any(k in aid.lower() or k in a_node.name.lower() for k in sens_keywords)
            for rel in a_node.deliverables:
                deliv = self.ctx.workspace_dir / "phases" / aid / rel
                if deliv.exists() and (
                    node_matches or any(k in rel.lower() for k in sens_keywords)
                ):
                    sens_deliverables.append(f"phases/{aid}/{rel}")

        open_tickets = [
            f"{t.ticket_id} ({t.source_node}->{t.target_node}: {t.summary})"
            for t in parse_regression_tickets(tickets_path)
            if t.status == "open"
        ]
        input_flag = " --input <ANALYSIS_INPUT.yaml>" if self.ctx.blinding_active else ""
        approve_cmd = f"hep-pilot run --resume --approve-gate {node.id}{input_flag}"
        sens_str = ", ".join(sens_deliverables) if sens_deliverables else "none"
        reason_part = (
            f" | reason: {node.gate_reason.strip()}"
            if node.gate_reason and node.gate_reason.strip()
            else ""
        )
        return (
            f"[{node.id}] halted at {kind}{reason_part} | "
            f"ancestors: {', '.join(anc_entries) if anc_entries else 'none'} | "
            f"open_tickets: {', '.join(open_tickets) if open_tickets else 'none'} | "
            f"expected_sensitivity: {sens_str} | "
            f"approve with: {approve_cmd}"
        )

    def _poll_awaiting_nodes(
        self,
        plan: DagPlan,
        dag_path: Path,
        spec_path: Path,
        tickets_path: Path,
    ) -> tuple[bool, int]:
        """Poll all `AWAITING_JOB` nodes once. Returns `(handled_transition, min_poll_seconds)`."""
        min_poll = 120
        has_running = False
        for node in [n for n in plan.nodes if n.status == NodeStatus.AWAITING_JOB]:
            handle, res, timed_out = self.jobs.poll_node(node.id)
            if res.state == "running":
                has_running = True
                if handle is not None:
                    min_poll = min(min_poll, handle.poll_interval_seconds)
                continue

            if res.state == "succeeded" and handle is not None:
                self.jobs.record_completion(
                    node.id, handle, exit_code=res.exit_code, timed_out=False
                )
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=res.summary,
                        citations=[handle.job_id],
                        tier2_verdict="job_succeeded",
                    )
                )
                self.ctx.emit_progress(
                    f"[{node.id}] job {handle.job_id} finished (exit_code=0); "
                    "starting collect turn"
                )
                self.node_runner.run_node(
                    plan=plan,
                    node=node,
                    dag_path=dag_path,
                    spec_path=spec_path,
                    tickets_path=tickets_path,
                    collect_handle=handle,
                )
                return True, min_poll

            verdict = "job_timed_out" if timed_out else "job_failed"
            reason = res.summary
            if handle is not None:
                self.jobs.record_completion(
                    node.id, handle, exit_code=res.exit_code, timed_out=timed_out
                )
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=res.summary,
                        citations=[handle.job_id],
                        tier2_verdict=verdict,
                    )
                )
                log_tail = self.jobs.fetch_logs(node.id, handle)
                reason = f"{res.summary}\n--- job log tail ---\n{log_tail}"

            phase_dir = self.ctx.workspace_dir / "phases" / node.id
            fail_res = AgentResult(success=False, summary=res.summary, error=reason)
            self.executor.apply(
                Retry(reason=reason),
                plan=plan,
                node=node,
                dag_path=dag_path,
                spec_path=spec_path,
                tickets_path=tickets_path,
                phase_dir=phase_dir,
                review_path=phase_dir / f"REVIEW_{node.id}.md",
                prev_snapshot=None,
                outcome=Outcome(tier1=GateDecision.RETRY, tier1_rationale=reason),
                rev_res=fail_res,
                impl_res=fail_res,
                confidence=0.0,
                deliverable_paths=[],
            )
            return True, min_poll
        return False, (min_poll if has_running else 120)

    def _run_dag_loop(
        self,
        plan: DagPlan,
        dag_path: Path,
    ) -> DagPlan:
        spec_path = self.ctx.workspace_dir / "METHODOLOGY_SPEC.md"
        tickets_path = self.ctx.workspace_dir / "REGRESSION_TICKETS.md"

        while not plan.is_complete():
            self.ctx.check_budget()
            handled, min_poll = self._poll_awaiting_nodes(plan, dag_path, spec_path, tickets_path)
            if handled:
                continue

            ready = plan.ready_nodes()
            if not ready:
                halted = [n.id for n in plan.nodes if n.status == NodeStatus.HALTED_HUMAN_GATE]
                if halted:
                    return plan
                awaiting = [n.id for n in plan.nodes if n.status == NodeStatus.AWAITING_JOB]
                if awaiting:
                    self._poll_sleep_fn(min_poll)
                    continue
                failed = [n.id for n in plan.nodes if n.status == NodeStatus.FAILED]
                raise RuntimeError(
                    f"DAG stalled with no ready nodes. Failed={failed}, Halted={halted}"
                )

            node = ready[0]
            if (
                node.human_gate
                and (self.ctx.mode == "gated" or node.requires_unblinded_data)
                and node.id not in self.ctx.approved_gates
            ):
                halt_summary = self._build_gate_halt_summary(plan, node, tickets_path)
                self.executor.halt(
                    plan,
                    node,
                    dag_path,
                    tag="halted_human_gate",
                    reason=None,
                    agent_role="orchestrator",
                    proposal=halt_summary,
                )
                return plan

            self.node_runner.run_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                spec_path=spec_path,
                tickets_path=tickets_path,
            )

        return plan
