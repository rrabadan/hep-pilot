"""OrchestratorEngine: deterministic DAG control plane."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from orchestrator.decision_gate import DecisionGate
from orchestrator.environment import EnvironmentManager
from orchestrator.harness_adapter import (
    MockHandler,
)
from orchestrator.mcp_client import McpToolClient
from orchestrator.schemas import (
    AnalysisInput,
    DagPlan,
    DecisionLogEntry,
    HarnessesConfig,
    McpServersConfig,
    NodeStatus,
    ResearchRequestsError,
    ThresholdsConfig,
    load_dag_plan,
    load_research_requests,
    save_dag_plan,
)
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.node_runner import NodeRunnerMixin
from orchestrator.state_machine.planning import PlanningRunner
from orchestrator.state_machine.regression import RegressionMixin
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
)


class OrchestratorEngine(NodeRunnerMixin, RegressionMixin):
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
        decision_gate: DecisionGate | None = None,
        mcp_client: McpToolClient | None = None,
        benchmark_defect: bool = False,
        command_str: str = "hep-pilot run",
        progress_callback: Callable[[str], None] | None = None,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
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
            decision_gate=decision_gate,
            mcp_client=mcp_client,
            benchmark_defect=benchmark_defect,
            command_str=command_str,
            progress_callback=progress_callback,
            max_full_hash_bytes=max_full_hash_bytes,
        )
        self.roles = RoleRunner(self.ctx)
        self.planning = PlanningRunner(self.ctx, self.roles)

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

        # The data profiler reads the datasets through `hep-run`, so with datasets the
        # environment is needed during Planning already.
        has_datasets = bool(analysis_input and analysis_input.datasets)
        bootstrapped = False
        try:
            if not planning_only or has_datasets:  # fail before Planning spends money
                self._check_environment_tool(analysis_input)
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

            if resume and self.ctx.approved_gates:
                for node in plan.nodes:
                    if (
                        node.id in self.ctx.approved_gates
                        and node.status == NodeStatus.HALTED_HUMAN_GATE
                    ):
                        node.status = NodeStatus.PENDING
                save_dag_plan(plan, dag_path)

            final_plan = self._run_dag_loop(plan, dag_path)
            self.ctx.emit_progress(
                f"Run finished: complete={final_plan.is_complete()}, "
                f"total_cost=${self.ctx.total_cost:.4f}"
            )
            return final_plan
        finally:
            self.ctx.telemetry.shutdown()

    def _check_environment_tool(self, analysis_input: AnalysisInput | None) -> None:
        """Fail early if the configured environment manager (pixi or uv) is not installed."""
        if analysis_input is None:
            return
        env_mgr = EnvironmentManager(self.ctx.workspace_dir, analysis_input.environment)
        if env_mgr.enabled:
            env_mgr.check_tool()

    def _register_data_targets(self, analysis_input: AnalysisInput | None) -> None:
        """Record the datasets for provenance when Planning is skipped (a resumed run)."""
        if analysis_input is not None:
            for ds in analysis_input.datasets:
                self.ctx.register_data_target(ds.path)
        req_path = self.ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        if req_path.exists():
            try:
                for p in load_research_requests(req_path).data_profile_request.data_paths:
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
        if analysis_input is None:
            return
        env_mgr = EnvironmentManager(self.ctx.workspace_dir, analysis_input.environment)
        if env_mgr.enabled:
            self.ctx.emit_progress(
                f"Bootstrapping {analysis_input.environment.manager} environment "
                f"in {self.ctx.workspace_dir}..."
            )
            env_mgr.bootstrap()

    def _run_dag_loop(
        self,
        plan: DagPlan,
        dag_path: Path,
    ) -> DagPlan:
        spec_path = self.ctx.workspace_dir / "METHODOLOGY_SPEC.md"
        methodology_text = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
        tickets_path = self.ctx.workspace_dir / "REGRESSION_TICKETS.md"

        while not plan.is_complete():
            self.ctx.check_budget()
            ready = plan.ready_nodes()
            if not ready:
                halted = [n.id for n in plan.nodes if n.status == NodeStatus.HALTED_HUMAN_GATE]
                if halted:
                    return plan
                failed = [n.id for n in plan.nodes if n.status == NodeStatus.FAILED]
                raise RuntimeError(
                    f"DAG stalled with no ready nodes. Failed={failed}, Halted={halted}"
                )

            node = ready[0]
            if (
                self.ctx.mode == "gated"
                and node.human_gate
                and node.id not in self.ctx.approved_gates
            ):
                node.status = NodeStatus.HALTED_HUMAN_GATE
                save_dag_plan(plan, dag_path)
                self.ctx.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=f"Paused at human_gate for node '{node.id}'",
                        tier2_verdict="halted_human_gate",
                    )
                )
                self.ctx.emit_progress(
                    f"[{node.id}] halted at human_gate "
                    f"(resume with --resume --approve-gate {node.id})"
                )
                return plan

            self._execute_single_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                spec_path=spec_path,
                methodology_text=methodology_text,
                tickets_path=tickets_path,
            )

        return plan
