"""Tier-1 deterministic pass/fail gate (`DecisionGate`, `HeuristicDecisionEvaluator`)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import DagNode, GateDecision, Tier1Config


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
        if not isinstance(rec, dict) or str(rec.get("kind", "run")) != "run":
            continue
        if cutoff is not None:
            ts = _parse_iso_epoch(rec.get("timestamp"))
            if ts is None or ts < cutoff:
                continue
        if bool(rec.get("blinding_violation", False)):
            has_blinding_violation = True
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
    input_tokens: int = 0
    output_tokens: int = 0


class HeuristicDecisionEvaluator:
    """Deterministic pass/fail checklist over deliverables, BLOCKED status, and execution logs."""

    def score(
        self,
        *,
        node: DagNode,
        agent_result: AgentResult,
        phase_dir: Path,
        methodology_excerpt: str,
        plot_paths: list[Path],
        attempt_started_at: float | None = None,
        enforce_deliverable_freshness: bool = True,
    ) -> tuple[float, str, list[str], int, int]:
        """Return `(confidence_1_or_0, rationale, findings, input_tokens, output_tokens)`."""
        if not agent_result.success:
            err = agent_result.error or agent_result.summary
            return (
                0.0,
                f"Implementer failed for node '{node.id}': {err}",
                ["agent_execution_failed"],
                0,
                0,
            )

        fail_findings: list[str] = []

        # 1. Deliverables existence, non-emptiness (file or dir), and freshness
        missing, empty, stale = [], [], []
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
        if missing:
            fail_findings.append(f"Missing deliverables: {', '.join(missing)}")
        if stale:
            fail_findings.append(f"Stale deliverables: {', '.join(stale)}")
        if empty:
            fail_findings.append(f"Empty deliverables: {', '.join(empty)}")

        for p in plot_paths:
            if not p.exists() or (p.is_file() and p.stat().st_size == 0):
                msg = f"Plot missing or empty: {p.name}"
                if msg not in fail_findings:
                    fail_findings.append(msg)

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
        has_passing_run, latest_run_failed, _ = _inspect_commands_log(
            phase_dir, attempt_started_at=attempt_started_at
        )
        if latest_run_failed:
            fail_findings.append("Latest hep-run command failed or timed out")
        if not fresh_smoke and not has_passing_run:
            fail_findings.append("No fresh smoke_test.log or passing hep-run command found")

        # 4. Advisory non-failing findings (fed to reviewer prompt and retry feedback)
        advisory: list[str] = []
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
        confidence = 0.0 if fail_findings else 1.0
        rationale = "All Tier-1 checklist checks passed." if not findings else "; ".join(findings)
        return confidence, rationale, findings, 0, 0


class DecisionGate:
    """Applies the deterministic Tier-1 checklist before escalating to Tier-2 review."""

    def __init__(
        self,
        config: Tier1Config,
        evaluator: HeuristicDecisionEvaluator | None = None,
    ) -> None:
        self.config = config
        self.evaluator = evaluator or HeuristicDecisionEvaluator()

    def route_confidence(self, confidence: float, *, mode: str) -> GateDecision:
        """Map binary checklist result (`1.0` pass / `0.0` fail) to routing decision."""
        if confidence < 1.0:
            return GateDecision.HALT_HUMAN_GATE if mode == "gated" else GateDecision.RETRY
        return GateDecision.ESCALATE_TIER2

    def evaluate(
        self,
        *,
        node: DagNode,
        agent_result: AgentResult,
        phase_dir: Path,
        methodology_excerpt: str,
        mode: str,
        plot_paths: list[Path] | None = None,
        attempt_started_at: float | None = None,
        enforce_deliverable_freshness: bool = True,
        is_unblinded: bool | None = None,
    ) -> Tier1Evaluation:
        """Evaluate node deliverables deterministically."""
        plots = plot_paths or [
            phase_dir / rel
            for rel in node.deliverables
            if Path(rel).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}
        ]
        start = time.monotonic()
        node_unblinded = node.requires_unblinded_data if is_unblinded is None else is_unblinded
        if not node_unblinded:
            _, _, has_blinding_violation = _inspect_commands_log(
                phase_dir, attempt_started_at=attempt_started_at
            )
            if has_blinding_violation:
                return Tier1Evaluation(
                    confidence=0.0,
                    decision=GateDecision.HALT_HUMAN_GATE,
                    rationale=(
                        "Blinding violation detected in current-attempt commands.jsonl; "
                        "halting for human review."
                    ),
                    findings=["blinding_violation"],
                    model="tier1-checklist",
                    duration_seconds=time.monotonic() - start,
                )

        conf, rationale, findings, in_tok, out_tok = self.evaluator.score(
            node=node,
            agent_result=agent_result,
            phase_dir=phase_dir,
            methodology_excerpt=methodology_excerpt,
            plot_paths=plots,
            attempt_started_at=attempt_started_at,
            enforce_deliverable_freshness=enforce_deliverable_freshness,
        )
        return Tier1Evaluation(
            confidence=conf,
            decision=self.route_confidence(conf, mode=mode),
            rationale=rationale,
            findings=findings,
            model="tier1-checklist",
            duration_seconds=time.monotonic() - start,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
