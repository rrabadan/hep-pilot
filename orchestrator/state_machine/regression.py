"""Regression-ticket routing and downstream invalidation."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import (
    AgentResult,
)
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    NodeStatus,
    RegressionTicket,
    save_dag_plan,
)


class RegressionMixin:
    """Regression-ticket routing and downstream invalidation."""

    def _handle_regression(
        self,
        *,
        plan: DagPlan,
        source_node: DagNode,
        tickets: list[RegressionTicket],
        dag_path: Path,
        confidence: float,
        rev_res: AgentResult,
    ) -> None:
        # Target earliest upstream node in topological order
        topo = plan.topological_order()
        valid_targets = [t for t in tickets if t.target_node in topo]
        if not valid_targets:
            self._handle_retry(
                plan=plan,
                node=source_node,
                dag_path=dag_path,
                impl_res=rev_res,
                confidence=confidence,
                reason=(
                    f"Regression ticket targeted unknown node(s): "
                    f"{[t.target_node for t in tickets]}"
                ),
            )
            return

        primary = min(valid_targets, key=lambda t: topo.index(t.target_node))
        target_node = plan.get_node(primary.target_node)
        target_node.regression_count += 1
        max_reg = self.ctx.thresholds_config.guardrails.max_regressions_per_node
        if target_node.regression_count > max_reg:
            target_node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            raise RuntimeError(
                f"Guardrail exceeded: node '{target_node.id}' exceeded "
                f"max_regressions_per_node ({max_reg})."
            )

        # Invalidate target_node and all transitive downstream nodes (including source_node)
        affected_ids = [target_node.id, *plan.downstream_nodes(target_node.id)]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        archive_dir = self.ctx.workspace_dir / ".invalidated" / f"{stamp}_{primary.ticket_id}"
        archive_dir.mkdir(parents=True, exist_ok=True)

        for nid in affected_ids:
            phase_dir = self.ctx.workspace_dir / "phases" / nid
            if phase_dir.exists():
                dest = archive_dir / nid
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(phase_dir), str(dest))
            n = plan.get_node(nid)
            n.status = NodeStatus.REGRESSED
            n.last_error = f"Invalidated by {primary.ticket_id}: {primary.summary}"

        save_dag_plan(plan, dag_path)
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=source_node.id,
                agent_role="adversarial_reviewer",
                proposal=rev_res.summary,
                citations=rev_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=f"regressed->{target_node.id} ({primary.ticket_id})",
            )
        )

        # Reset invalidated nodes to pending so the deterministic loop re-executes them
        for nid in affected_ids:
            plan.get_node(nid).status = NodeStatus.PENDING
        save_dag_plan(plan, dag_path)
        self.ctx.emit_progress(
            f"[{source_node.id}] REGRESSED -> {target_node.id} "
            f"({primary.ticket_id}; invalidated {len(affected_ids)} node(s): "
            f"{', '.join(affected_ids)})"
        )
