"""OrchestratorEngine: deterministic DAG control plane."""

from __future__ import annotations

import glob
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.decision_gate import DecisionGate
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
    ThresholdsConfig,
    load_dag_plan,
    save_dag_plan,
)
from orchestrator.state_machine.node_runner import NodeRunnerMixin
from orchestrator.state_machine.phase0 import Phase0Mixin
from orchestrator.state_machine.provenance import GitProvenanceManager
from orchestrator.state_machine.regression import RegressionMixin
from orchestrator.state_machine.roles import RoleInvocationMixin
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
    DecisionLogger,
    ProvenanceLogger,
    TelemetryManager,
    TranscriptLogger,
    is_remote_uri,
)


class OrchestratorEngine(RoleInvocationMixin, Phase0Mixin, NodeRunnerMixin, RegressionMixin):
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
        self.repo_root = repo_root
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.harnesses_config = harnesses_config
        self.thresholds_config = thresholds_config
        self.mcp_config = mcp_config
        self.mode = mode
        self.override_adapter = override_adapter
        self.mock_handlers = mock_handlers or {}
        self.mcp_client = mcp_client
        self.benchmark_defect = benchmark_defect
        self.command_str = command_str

        self.telemetry = TelemetryManager(self.workspace_dir)
        self.decision_logger = DecisionLogger(self.workspace_dir)
        self.provenance = GitProvenanceManager(
            self.workspace_dir,
            ProvenanceLogger(self.workspace_dir),
            max_full_hash_bytes=max_full_hash_bytes,
        )
        self.transcript_logger = TranscriptLogger(self.workspace_dir)
        self.decision_gate = decision_gate or DecisionGate(
            thresholds_config.tier1, telemetry=self.telemetry
        )

        self.progress_callback = progress_callback
        self._progress_lock = threading.Lock()
        self.total_cost_usd: float = 0.0
        self._cost_lock = threading.Lock()
        self._data_paths: list[str | Path] = []

    def _register_data_target(self, raw: str) -> None:
        cleaned = raw.strip()
        if not cleaned:
            return
        if is_remote_uri(cleaned):
            target: str | Path = cleaned
        elif glob.has_magic(cleaned):
            target = cleaned if Path(cleaned).is_absolute() else str(self.repo_root / cleaned)
        else:
            p = Path(cleaned)
            target = p if p.is_absolute() else (self.repo_root / p)
        if target not in self._data_paths:
            self._data_paths.append(target)
            self.provenance.invalidate_data_cache()

    def _total_cost_snapshot(self) -> float:
        with self._cost_lock:
            return self.total_cost_usd

    def _emit_progress(self, message: str) -> None:
        if self.progress_callback is None:
            return
        stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
        line = f"[{stamp}] {message}"
        with self._progress_lock:
            try:
                self.progress_callback(line)
            except Exception:
                # Progress output is optional (e.g. BrokenPipeError on closed stderr).
                self.progress_callback = None

    @staticmethod
    def _truncate_inline(text: str, limit: int = 160) -> str:
        first = ""
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                first = " ".join(stripped.split())
                break
        if not first:
            return ""
        if len(first) <= limit:
            return first
        return first[: limit - 3] + "..."

    def _check_budget(self) -> None:
        limit = self.thresholds_config.guardrails.max_total_cost_usd
        if self.total_cost_usd > limit:
            raise RuntimeError(
                f"Guardrail exceeded: total cost ${self.total_cost_usd:.4f} > limit ${limit:.4f}"
            )

    def run(
        self,
        *,
        goal: str,
        analysis_input: AnalysisInput | None = None,
        resume: bool = False,
        approved_gates: set[str] | None = None,
        phase0_only: bool = False,
        allow_blocked: bool = False,
        stop_after: str | None = None,
    ) -> DagPlan | None:
        """Execute Phase 0 (unless resuming an existing DAG) and the deterministic DAG loop.

        With `phase0_only`, stop once Phase 0 has produced the plan; a later `--resume`
        run executes the DAG nodes. With `stop_after` ("pass1" or "fanout"), stop earlier
        and return None; `--resume` continues from there.
        """
        approved_gate_set = approved_gates or set()
        dag_path = self.workspace_dir / "DAG_PLAN.yaml"
        spec_path = self.workspace_dir / "METHODOLOGY_SPEC.md"

        try:
            if not (resume and dag_path.exists() and spec_path.exists()):
                self._emit_progress(
                    f"Phase 0: starting (mode={self.mode}, workspace={self.workspace_dir})"
                )
                finished = self._run_phase0(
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
                plan = load_dag_plan(dag_path)
                approved_count = sum(1 for n in plan.nodes if n.status == NodeStatus.APPROVED)
                self._emit_progress(
                    f"Resuming DAG '{plan.analysis_name}' "
                    f"({approved_count}/{len(plan.nodes)} nodes approved)"
                )

            if phase0_only:
                self._emit_progress(
                    f"Phase 0 complete ({len(plan.nodes)} nodes planned); stopping before DAG "
                    f"execution. Review the workspace, then re-run with --resume."
                )
                return plan

            if resume and approved_gate_set:
                for node in plan.nodes:
                    if node.id in approved_gate_set and node.status == NodeStatus.HALTED_HUMAN_GATE:
                        node.status = NodeStatus.PENDING
                save_dag_plan(plan, dag_path)

            final_plan = self._run_dag_loop(plan, dag_path, approved_gate_set)
            self._emit_progress(
                f"Run finished: complete={final_plan.is_complete()}, "
                f"total_cost=${self._total_cost_snapshot():.4f}"
            )
            return final_plan
        finally:
            self.telemetry.shutdown()

    def _run_dag_loop(
        self,
        plan: DagPlan,
        dag_path: Path,
        approved_gates: set[str],
    ) -> DagPlan:
        spec_path = self.workspace_dir / "METHODOLOGY_SPEC.md"
        methodology_text = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
        tickets_path = self.workspace_dir / "REGRESSION_TICKETS.md"

        while not plan.is_complete():
            self._check_budget()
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
            if self.mode == "gated" and node.human_gate and node.id not in approved_gates:
                node.status = NodeStatus.HALTED_HUMAN_GATE
                save_dag_plan(plan, dag_path)
                self.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=f"Paused at human_gate for node '{node.id}'",
                        tier2_verdict="halted_human_gate",
                    )
                )
                self._emit_progress(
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
