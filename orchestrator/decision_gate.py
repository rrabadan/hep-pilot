"""Tier-1 deterministic pass/fail checklist (`evaluate_tier1`)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import DagNode, GateDecision


def _newest_mtime(path: Path) -> float | None:
    """Return mtime for a file or the newest contained file for a directory."""
    try:
        if path.is_file():
            return path.stat().st_mtime
        if path.is_dir():
            mtimes = [p.stat().st_mtime for p in path.rglob("*") if p.is_file()]
            return max(mtimes) if mtimes else None
    except OSError:
        return None
    return None


def _parse_iso_epoch(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _inspect_commands_log(
    phase_dir: Path, *, attempt_started_at: float | None = None
) -> tuple[bool, bool, bool]:
    """Inspect `commands.jsonl`: `(has_passing_run, latest_run_failed, has_blinding_violation)`."""
    log_path = phase_dir / "commands.jsonl"
    if not log_path.is_file():
        return False, False, False
    has_passing_run = False
    latest_run_failed = False
    has_blinding_violation = False
    cutoff = math.floor(attempt_started_at) if attempt_started_at is not None else None
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False, False, False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        kind = str(rec.get("kind", "run"))
        if kind == "attempt_reset":
            has_passing_run = False
            latest_run_failed = False
            has_blinding_violation = False
            continue
        if kind not in ("run", "run_detached", "run_detached_done"):
            continue
        if cutoff is not None:
            ts = _parse_iso_epoch(rec.get("timestamp"))
            if ts is None or ts < cutoff:
                continue
        if bool(rec.get("blinding_violation", False)):
            has_blinding_violation = True
        if kind == "run_detached":
            continue
        passed = (not bool(rec.get("timed_out", False))) and (rec.get("exit_code") == 0)
        if passed:
            has_passing_run = True
        latest_run_failed = not passed
    return has_passing_run, latest_run_failed, has_blinding_violation


@dataclass
class Tier1Evaluation:
    """Structured output of a Tier-1 checklist evaluation."""

    confidence: float
    decision: GateDecision
    rationale: str
    findings: list[str] = field(default_factory=list)
    model: str = "tier1-checklist"
    duration_seconds: float = 0.0


def evaluate_tier1(
    *,
    node: DagNode,
    agent_result: AgentResult,
    phase_dir: Path,
    mode: str,
    attempt_started_at: float | None = None,
    enforce_deliverable_freshness: bool = True,
    is_unblinded: bool | None = None,
) -> Tier1Evaluation:
    """Run the deterministic Tier-1 checklist over implementer deliverables and logs."""
    start = time.monotonic()
    node_unblinded = node.requires_unblinded_data if is_unblinded is None else is_unblinded
    has_passing_run, latest_run_failed, has_blinding_violation = _inspect_commands_log(
        phase_dir, attempt_started_at=attempt_started_at
    )
    if not node_unblinded and has_blinding_violation:
        return Tier1Evaluation(
            confidence=0.0,
            decision=GateDecision.HALT_HUMAN_GATE,
            rationale=(
                "Blinding violation detected in current-attempt commands.jsonl; "
                "halting for human review."
            ),
            findings=["blinding_violation"],
            duration_seconds=time.monotonic() - start,
        )

    fail_dec = GateDecision.HALT_HUMAN_GATE if mode == "gated" else GateDecision.RETRY
    if not agent_result.success:
        err = agent_result.error or agent_result.summary
        return Tier1Evaluation(
            confidence=0.0,
            decision=fail_dec,
            rationale=f"Implementer failed for node '{node.id}': {err}",
            findings=["agent_execution_failed"],
            duration_seconds=time.monotonic() - start,
        )

    fail_findings: list[str] = []
    advisory: list[str] = []

    # 1. Deliverables existence, non-emptiness (file or dir), and freshness
    missing, empty, stale, fresh_delivs = [], [], [], []
    for rel in node.deliverables:
        target = phase_dir / rel
        if not target.exists():
            missing.append(rel)
        elif (target.is_file() and target.stat().st_size == 0) or (
            target.is_dir() and not any(target.iterdir())
        ):
            empty.append(rel)
        elif attempt_started_at is not None and enforce_deliverable_freshness:
            mtime = _newest_mtime(target)
            if mtime is None or mtime < attempt_started_at:
                stale.append(rel)
            else:
                fresh_delivs.append(rel)
        else:
            fresh_delivs.append(rel)
    if missing:
        fail_findings.append(f"Missing deliverables: {', '.join(missing)}")
    # At least one deliverable must be refreshed this attempt; unchanged ones are
    # advisory (frozen models, untouched variants) and left to the Tier-2 reviewer.
    if stale:
        if fresh_delivs:
            advisory.append(
                f"Unchanged deliverables reused from earlier attempt: {', '.join(stale)}"
            )
        else:
            fail_findings.append(f"Stale deliverables: {', '.join(stale)}")
    if empty:
        fail_findings.append(f"Empty deliverables: {', '.join(empty)}")

    # 2. Deliverable marked BLOCKED
    blocked = [
        f"{rel} ({marker})"
        for rel in node.deliverables
        if (marker := brief_is_blocked(phase_dir / rel)) is not None
    ]
    if blocked:
        fail_findings.append(f"Deliverable marked BLOCKED: {', '.join(blocked)}")

    # 3. Current-attempt execution evidence
    smoke_log = phase_dir / "smoke_test.log"
    fresh_smoke = smoke_log.exists() and (
        attempt_started_at is None or smoke_log.stat().st_mtime >= attempt_started_at
    )
    if latest_run_failed:
        fail_findings.append("Latest hep-run command failed or timed out")
    if not fresh_smoke and not has_passing_run:
        fail_findings.append("No fresh smoke_test.log or passing hep-run command found")

    # 4. Advisory non-failing findings (fed to reviewer prompt and retry feedback)
    if not agent_result.citations:
        advisory.append("No explicit literature/repo citations attached")

    stat_val_path = phase_dir / "stat_validation.json"
    if stat_val_path.exists():
        try:
            sv = json.loads(stat_val_path.read_text(encoding="utf-8"))
            pull = abs(float(sv.get("closure_pull", 0.0)))
            if pull >= 2.0:
                advisory.append(
                    f"Elevated closure_pull={pull:.2f} (>= 2.0) requires Tier-2 review"
                )
        except (ValueError, json.JSONDecodeError):
            advisory.append("Malformed stat_validation.json")

    fit_res_path = phase_dir / "fit_results.json"
    if fit_res_path.exists():
        try:
            fr = json.loads(fit_res_path.read_text(encoding="utf-8"))
            if int(fr.get("n_sideband", 1)) == 0:
                advisory.append("Zero sideband events detected in fit_results.json")
        except (ValueError, json.JSONDecodeError):
            advisory.append("Malformed fit_results.json")

    findings = [*fail_findings, *advisory]
    passed = not fail_findings
    return Tier1Evaluation(
        confidence=1.0 if passed else 0.0,
        decision=GateDecision.ESCALATE_TIER2 if passed else fail_dec,
        rationale="All Tier-1 checklist checks passed." if not findings else "; ".join(findings),
        findings=findings,
        duration_seconds=time.monotonic() - start,
    )
