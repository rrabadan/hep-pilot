"""Regression-ticket routing, non-destructive snapshots, and downstream impact checks."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DecisionLogEntry,
    NodeStatus,
    RegressionTicket,
    parse_downstream_impact,
    save_dag_plan,
)
from orchestrator.state_machine.context import RunContext

SNAPSHOT_MAX_FILE_BYTES: int = 50 * 1024 * 1024
_TEXT_EXTENSIONS = frozenset({".md", ".yaml", ".yml", ".json", ".csv", ".txt", ".log"})


def _snapshot_phase(
    phase_dir: Path,
    dest: Path,
    *,
    max_file_bytes: int | None = None,
) -> list[str]:
    """Copy `phase_dir` into `dest` non-destructively, skipping regular files above the size cap."""
    limit = SNAPSHOT_MAX_FILE_BYTES if max_file_bytes is None else max_file_bytes
    skipped: list[str] = []

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        base = Path(dirpath)
        for name in names:
            candidate = base / name
            if candidate.is_symlink() or not candidate.is_file():
                continue
            try:
                if candidate.stat().st_size > limit:
                    ignored.add(name)
                    skipped.append(str(candidate.relative_to(phase_dir)))
            except OSError:
                continue
        return ignored

    shutil.copytree(phase_dir, dest, symlinks=True, dirs_exist_ok=True, ignore=_ignore)
    return skipped


def latest_phase_snapshot(workspace_dir: Path, node_id: str) -> Path | None:
    """Return the newest `.invalidated/*/<node_id>/` snapshot since the last planning rerun."""
    inv_root = workspace_dir / ".invalidated"
    if not inv_root.is_dir():
        return None
    subs = [sub for sub in sorted(inv_root.iterdir(), key=lambda p: p.name) if sub.is_dir()]
    rerun_stamps = [
        sub.name.split("_", 1)[0] for sub in subs if sub.name.endswith("_planning_rerun")
    ]
    cutoff = max(rerun_stamps) if rerun_stamps else ""
    matches = [
        sub / node_id
        for sub in subs
        if not sub.name.endswith("_planning_rerun")
        and sub.name.split("_", 1)[0] >= cutoff
        and (sub / node_id).is_dir()
    ]
    return matches[-1] if matches else None


def snapshot_text_files(snapshot_dir: Path) -> list[Path]:
    """Return sorted text files inside a snapshot directory for re-run comparison."""
    if not snapshot_dir.is_dir():
        return []
    return sorted(
        p
        for p in snapshot_dir.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix.lower() in _TEXT_EXTENSIONS
    )


TicketRoutingOutcome = Literal["full_invalidation", "in_place", "noop", "unknown_target"]


class RegressionHandler:
    """Regression-ticket routing, non-destructive snapshots, and downstream impact checks."""

    def __init__(
        self,
        ctx: RunContext,
        *,
        cancel_job: Callable[[str], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self._cancel_job = cancel_job

    def snapshot_and_reset_nodes(
        self,
        *,
        plan: DagPlan,
        node_ids: list[str],
        target_id: str,
        ticket_id: str,
        summary: str,
        requested_fix: str,
        dag_path: Path,
        descendant_reason: str | None = None,
    ) -> list[str]:
        """Snapshot phases to `.invalidated/`, clear stale checks, and reset to PENDING."""
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        archive_dir = self.ctx.workspace_dir / ".invalidated" / f"{stamp}_{ticket_id}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        skipped_all: list[str] = []

        for nid in node_ids:
            n = plan.get_node(nid)
            if n.status == NodeStatus.AWAITING_JOB and self._cancel_job is not None:
                self._cancel_job(nid)
            phase_dir = self.ctx.workspace_dir / "phases" / nid
            if phase_dir.is_dir() and any(phase_dir.iterdir()):
                skipped = _snapshot_phase(phase_dir, archive_dir / nid)
                skipped_all.extend(f"{nid}/{rel}" for rel in skipped)
                for stale in (phase_dir / f"REVIEW_{nid}.md", phase_dir / "smoke_test.log"):
                    stale.unlink(missing_ok=True)
                cmds_log = phase_dir / "commands.jsonl"
                if cmds_log.is_file():
                    with cmds_log.open("a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps(
                                {
                                    "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                                    "kind": "attempt_reset",
                                    "node_id": nid,
                                }
                            )
                            + "\n"
                        )
            self.ctx.approved_gates.discard(nid)
            n.status = NodeStatus.REGRESSED
            if nid == target_id and descendant_reason is None:
                n.last_error = (
                    f"Fix required by {ticket_id}: {summary}. "
                    f"Requested fix: {requested_fix}. "
                    "Edit existing code incrementally; do not rewrite working scripts."
                )
            else:
                n.last_error = descendant_reason or (
                    f"Upstream '{target_id}' changed under {ticket_id}: {summary}. "
                    "Keep existing scripts unless edits are needed, re-run them against "
                    "the updated upstream deliverables."
                )

        save_dag_plan(plan, dag_path)
        for nid in node_ids:
            plan.get_node(nid).status = NodeStatus.PENDING
        save_dag_plan(plan, dag_path)
        return skipped_all

    def route_tickets(
        self,
        *,
        plan: DagPlan,
        source_node: DagNode,
        tickets: list[RegressionTicket],
        verdict: str | None,
        rev_success: bool,
        dag_path: Path,
        confidence: float,
        rev_res: AgentResult,
    ) -> TicketRoutingOutcome:
        """Route target side of new open tickets.

        Returns one of `"full_invalidation"`, `"in_place"`, `"noop"`, or `"unknown_target"`.
        """
        topo = plan.topological_order()
        valid_targets = [t for t in tickets if t.target_node in topo]
        if not valid_targets:
            return "unknown_target"

        invalidating = [t for t in valid_targets if t.effective_invalidates_outputs()]
        full_invalidation = bool(invalidating)
        pool = invalidating if full_invalidation else valid_targets
        primary = min(pool, key=lambda t: topo.index(t.target_node))
        target_node = plan.get_node(primary.target_node)

        # If an approved review filed a non-invalidating ticket against the node itself,
        # keep the node approved and leave the ticket open on approval.
        if (
            not full_invalidation
            and target_node.id == source_node.id
            and rev_success
            and verdict == "approved"
        ):
            return "noop"

        target_node.regression_count += 1
        max_reg = self.ctx.thresholds_config.guardrails.max_regressions_per_node
        if target_node.regression_count > max_reg:
            target_node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            raise RuntimeError(
                f"Guardrail exceeded: node '{target_node.id}' exceeded "
                f"max_regressions_per_node ({max_reg})."
            )

        if full_invalidation:
            affected_ids = list(
                dict.fromkeys(
                    [target_node.id, *plan.downstream_nodes(target_node.id), source_node.id]
                )
            )
        else:
            affected_ids = [target_node.id]

        skipped = self.snapshot_and_reset_nodes(
            plan=plan,
            node_ids=affected_ids,
            target_id=target_node.id,
            ticket_id=primary.ticket_id,
            summary=primary.summary,
            requested_fix=primary.requested_fix,
            dag_path=dag_path,
        )
        verdict_kind = "regressed" if full_invalidation else "in_place"
        self.ctx.decision_logger.log(
            DecisionLogEntry(
                node_id=source_node.id,
                agent_role="adversarial_reviewer",
                proposal=rev_res.summary,
                citations=rev_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=f"{verdict_kind}->{target_node.id} ({primary.ticket_id})",
            )
        )
        mode_label = "full invalidation" if full_invalidation else "in-place fix"
        skip_note = f"; skipped >50MB: {', '.join(skipped)}" if skipped else ""
        self.ctx.emit_progress(
            f"[{source_node.id}] REGRESSED -> {target_node.id} "
            f"({primary.ticket_id}, {mode_label}; reset {len(affected_ids)} node(s): "
            f"{', '.join(affected_ids)}{skip_note})"
        )
        return "full_invalidation" if full_invalidation else "in_place"

    def handle_inplace_approval_impact(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        review_path: Path,
        dag_path: Path,
        prev_snapshot: Path | None,
    ) -> None:
        """Check `Downstream impact:` on in-place fixes and emit re-run comparison summary."""
        descendants = plan.downstream_nodes(node.id)
        approved_descendants = [
            nid for nid in descendants if plan.get_node(nid).status == NodeStatus.APPROVED
        ]
        if approved_descendants:
            impact = parse_downstream_impact(review_path)
            impact_label = (impact or "missing").upper()
            self.ctx.emit_progress(
                f"[{node.id}] re-run approved vs previous result "
                f"(downstream impact: {impact_label}) — see {review_path.name} §Comparison"
            )
            if impact != "none":
                to_reset = [
                    nid for nid in descendants if plan.get_node(nid).status != NodeStatus.FAILED
                ]
                skipped = self.snapshot_and_reset_nodes(
                    plan=plan,
                    node_ids=to_reset,
                    target_id=node.id,
                    ticket_id=f"downstream_impact_{node.id}",
                    summary=f"Downstream impact {impact_label} in {review_path.name}",
                    requested_fix="",
                    dag_path=dag_path,
                    descendant_reason=(
                        f"Upstream '{node.id}' in-place fix reported downstream impact "
                        f"{impact_label} in phases/{node.id}/{review_path.name}. "
                        "Keep existing scripts unless edits are needed, re-run them against "
                        "the updated upstream deliverables."
                    ),
                )
                skip_note = f" (skipped >50MB: {', '.join(skipped)})" if skipped else ""
                self.ctx.emit_progress(
                    f"[{node.id}] downstream impact {impact_label}; invalidated "
                    f"{len(to_reset)} descendant(s): {', '.join(to_reset)}{skip_note}"
                )
        elif prev_snapshot is not None:
            self.ctx.emit_progress(
                f"[{node.id}] re-run approved vs previous result — "
                f"see {review_path.name} §Comparison"
            )
