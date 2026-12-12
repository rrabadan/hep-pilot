"""Tier-1 calibrated confidence gate (`DecisionGate`, Heuristic & Gemini evaluators)."""

from __future__ import annotations

import base64
import json
import math
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from orchestrator.blocked import brief_is_blocked
from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import DagNode, Tier1Config
from orchestrator.telemetry import TelemetryManager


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
        if str(rec.get("kind", "run")) != "run":
            continue
        if cutoff is not None:
            ts = _parse_iso_epoch(rec.get("timestamp"))
            if ts is None or ts < cutoff:
                continue
        if bool(rec.get("blinding_violation", False)):
            has_blinding_violation = True
        timed_out = bool(rec.get("timed_out", False))
        exit_code = rec.get("exit_code")
        passed = (not timed_out) and (exit_code == 0)
        if passed:
            has_passing_run = True
        latest_run_failed = not passed
    return has_passing_run, latest_run_failed, has_blinding_violation


class GateDecision(str, Enum):
    """Routing outcomes produced by the Tier-1 Decision Gate."""

    AUTO_APPROVE = "auto_approve"
    ESCALATE_TIER2 = "escalate_tier2"
    RETRY = "retry"
    HALT_HUMAN_GATE = "halt_human_gate"


@dataclass
class Tier1Evaluation:
    """Structured output of a Tier-1 rubric evaluation."""

    confidence: float
    decision: GateDecision
    rationale: str
    findings: list[str] = field(default_factory=list)
    model: str = "heuristic"
    duration_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class BaseDecisionEvaluator(ABC):
    """Abstract confidence scoring backend for Tier-1 verification."""

    @abstractmethod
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
        """Return `(confidence, rationale, findings, input_tokens, output_tokens)`."""


class HeuristicDecisionEvaluator(BaseDecisionEvaluator):
    """Deterministic offline rubric evaluator checking deliverables, logs, citations, and sanity."""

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
        if not agent_result.success:
            return (
                0.20,
                (
                    f"Implementer failed for node '{node.id}': "
                    f"{agent_result.error or agent_result.summary}"
                ),
                ["agent_execution_failed"],
                200,
                40,
            )

        override_conf = agent_result.metadata.get("tier1_confidence_override")
        if isinstance(override_conf, (int, float)):
            c = max(0.0, min(1.0, float(override_conf)))
            return (c, "Explicit metadata confidence override", [], 150, 30)

        findings: list[str] = []
        score = 1.0

        # 1. Deliverables existence, non-emptiness, and freshness
        missing: list[str] = []
        empty: list[str] = []
        stale: list[str] = []
        for rel in node.deliverables:
            target = phase_dir / rel
            if not target.exists():
                missing.append(rel)
            elif target.is_file() and target.stat().st_size == 0:
                empty.append(rel)
            elif attempt_started_at is not None and enforce_deliverable_freshness:
                mtime = _newest_mtime(target)
                if mtime is None or mtime < attempt_started_at:
                    stale.append(rel)

        if missing or stale:
            bad_count = len(missing) + len(stale)
            penalty = (
                0.60 if bad_count >= len(node.deliverables) else min(0.60, 0.30 * bad_count)
            )
            score -= penalty
        if missing:
            findings.append(f"Missing deliverables: {', '.join(missing)}")
        if stale:
            findings.append(f"Stale deliverables: {', '.join(stale)}")
        if empty:
            score -= min(0.30, 0.15 * len(empty))
            findings.append(f"Empty deliverables: {', '.join(empty)}")

        # 1b. A deliverable that declares itself BLOCKED is not a completed deliverable
        blocked = [
            f"{rel} ({marker})"
            for rel in node.deliverables
            if (marker := brief_is_blocked(phase_dir / rel)) is not None
        ]
        if blocked:
            score = min(score, 0.30)
            findings.append(f"Deliverable marked BLOCKED: {', '.join(blocked)}")

        # 2. Execution evidence from the current attempt
        smoke_log = phase_dir / "smoke_test.log"
        fresh_smoke = smoke_log.exists() and (
            attempt_started_at is None or smoke_log.stat().st_mtime >= attempt_started_at
        )
        has_passing_run, latest_run_failed, _ = _inspect_commands_log(
            phase_dir, attempt_started_at=attempt_started_at
        )
        if (
            not fresh_smoke
            and not agent_result.metadata.get("smoke_test_passed", False)
            and not has_passing_run
        ):
            score -= 0.15
            findings.append("No fresh smoke_test.log or passing hep-run command found")
        if latest_run_failed:
            score -= 0.20
            findings.append("Latest hep-run command failed or timed out")

        # 3. Citations grounded
        if not agent_result.citations:
            score -= 0.10
            findings.append("No explicit literature/repo citations attached")

        # 4. Statistical validation sanity check (stat_validation.json / fit_results.json)
        stat_val_path = phase_dir / "stat_validation.json"
        if stat_val_path.exists():
            try:
                sv = json.loads(stat_val_path.read_text(encoding="utf-8"))
                pull = abs(float(sv.get("closure_pull", 0.0)))
                if pull >= 2.0:
                    score = min(score, 0.72)
                    findings.append(
                        f"Elevated closure_pull={pull:.2f} (>= 2.0) requires Tier-2 review"
                    )
            except (ValueError, json.JSONDecodeError):
                score -= 0.25
                findings.append("Malformed stat_validation.json")

        fit_res_path = phase_dir / "fit_results.json"
        if fit_res_path.exists():
            try:
                fr = json.loads(fit_res_path.read_text(encoding="utf-8"))
                if int(fr.get("n_sideband", 1)) == 0:
                    score = min(score, 0.70)
                    findings.append("Zero sideband events detected in fit_results.json")
            except (ValueError, json.JSONDecodeError):
                score -= 0.25
                findings.append("Malformed fit_results.json")

        # 5. Plot deliverables exist if requested
        for p in plot_paths:
            if not p.exists() or p.stat().st_size == 0:
                score -= 0.20
                findings.append(f"Plot missing or empty: {p.name}")

        confidence = max(0.0, min(1.0, round(score, 4)))
        rationale = "All Tier-1 rubric checks passed." if not findings else "; ".join(findings)
        return confidence, rationale, findings, 350, 80


class GeminiDecisionEvaluator(BaseDecisionEvaluator):
    """Calibrated Tier-1 evaluator calling the Gemini generateContent REST API."""

    def __init__(self, model: str = "gemini-2.5-flash", timeout_seconds: int = 60) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds

    def build_payload(
        self,
        *,
        node: DagNode,
        agent_result: AgentResult,
        phase_dir: Path,
        methodology_excerpt: str,
        plot_paths: list[Path],
    ) -> dict[str, Any]:
        deliverable_status = {rel: (phase_dir / rel).exists() for rel in node.deliverables}
        prompt_text = (
            "You are a calibrated HEP Tier-1 Decision Gate evaluator.\n"
            "Score the node deliverables from 0.0 to 1.0 against METHODOLOGY_SPEC.\n"
            "Return strict JSON: "
            '{"confidence": float, "rationale": str, "findings": [str]}.\n\n'
            f"Node ID: {node.id}\n"
            f"Node Description: {node.description}\n"
            f"Agent Summary: {agent_result.summary}\n"
            f"Agent Success: {agent_result.success}\n"
            f"Deliverables Present: {json.dumps(deliverable_status)}\n"
            f"Citations: {json.dumps(agent_result.citations)}\n"
            f"Methodology Excerpt:\n{methodology_excerpt[:3000]}\n"
        )
        parts: list[dict[str, Any]] = [{"text": prompt_text}]
        for plot in plot_paths:
            if plot.exists() and plot.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                mime = "image/png" if plot.suffix.lower() == ".png" else "image/jpeg"
                b64 = base64.b64encode(plot.read_bytes()).decode("ascii")
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }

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
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            # Safe fallback to heuristic evaluator when no key is provided
            return HeuristicDecisionEvaluator().score(
                node=node,
                agent_result=agent_result,
                phase_dir=phase_dir,
                methodology_excerpt=methodology_excerpt,
                plot_paths=plot_paths,
                attempt_started_at=attempt_started_at,
                enforce_deliverable_freshness=enforce_deliverable_freshness,
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={api_key}"
        )
        payload = self.build_payload(
            node=node,
            agent_result=agent_result,
            phase_dir=phase_dir,
            methodology_excerpt=methodology_excerpt,
            plot_paths=plot_paths,
        )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        usage = data.get("usageMetadata", {}) or {}
        in_tok = int(usage.get("promptTokenCount", 0) or 0)
        out_tok = int(usage.get("candidatesTokenCount", 0) or 0)

        candidates = data.get("candidates", []) or []
        text = candidates[0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        confidence = max(0.0, min(1.0, float(parsed["confidence"])))
        rationale = str(parsed.get("rationale", ""))
        findings = [str(f) for f in parsed.get("findings", [])]
        return confidence, rationale, findings, in_tok, out_tok


class DecisionGate:
    """Applies calibrated Tier-1 thresholds and records OTel `chat` spans."""

    def __init__(
        self,
        config: Tier1Config,
        evaluator: BaseDecisionEvaluator | None = None,
        telemetry: TelemetryManager | None = None,
    ) -> None:
        self.config = config
        if evaluator is not None:
            self.evaluator = evaluator
        elif config.evaluator == "gemini":
            self.evaluator = GeminiDecisionEvaluator(
                model=config.gemini_model,
                timeout_seconds=config.timeout_seconds,
            )
        else:
            self.evaluator = HeuristicDecisionEvaluator()
        self.telemetry = telemetry

    def route_confidence(
        self, confidence: float, *, mode: str, force_review: bool = False
    ) -> GateDecision:
        """Map confidence score to deterministic routing decision."""
        if confidence < self.config.escalate_threshold:
            if mode == "gated":
                return GateDecision.HALT_HUMAN_GATE
            return GateDecision.RETRY
        if self.config.require_tier2_review or force_review:
            return GateDecision.ESCALATE_TIER2
        if confidence >= self.config.auto_approve_threshold:
            return GateDecision.AUTO_APPROVE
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
        force_tier2_review: bool = False,
        is_unblinded: bool | None = None,
    ) -> Tier1Evaluation:
        """Evaluate node deliverables and emit an OTel `chat` span."""
        plots = plot_paths or [
            phase_dir / rel
            for rel in node.deliverables
            if Path(rel).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}
        ]
        model_name = (
            self.config.gemini_model
            if isinstance(self.evaluator, GeminiDecisionEvaluator)
            else "tier1-heuristic"
        )

        start = time.monotonic()
        node_unblinded = node.requires_unblinded_data if is_unblinded is None else is_unblinded
        if not node_unblinded:
            _, _, has_blinding_violation = _inspect_commands_log(
                phase_dir, attempt_started_at=attempt_started_at
            )
            if has_blinding_violation:
                conf = 0.0
                decision = GateDecision.HALT_HUMAN_GATE
                rationale = (
                    "Blinding violation detected in current-attempt commands.jsonl; "
                    "halting for human review."
                )
                findings = ["blinding_violation"]
                duration = time.monotonic() - start
                if self.telemetry is not None:
                    with self.telemetry.span_chat(model=model_name, node_id=node.id) as span:
                        self.telemetry.record_usage(
                            span,
                            model=model_name,
                            operation="chat",
                            input_tokens=0,
                            output_tokens=0,
                            duration_seconds=duration,
                            extra_attributes={
                                "hep.tier1.confidence": conf,
                                "hep.tier1.decision": decision.value,
                            },
                        )
                return Tier1Evaluation(
                    confidence=conf,
                    decision=decision,
                    rationale=rationale,
                    findings=findings,
                    model=model_name,
                    duration_seconds=duration,
                )

        if self.telemetry is not None:
            with self.telemetry.span_chat(model=model_name, node_id=node.id) as span:
                conf, rationale, findings, in_tok, out_tok = self.evaluator.score(
                    node=node,
                    agent_result=agent_result,
                    phase_dir=phase_dir,
                    methodology_excerpt=methodology_excerpt,
                    plot_paths=plots,
                    attempt_started_at=attempt_started_at,
                    enforce_deliverable_freshness=enforce_deliverable_freshness,
                )
                duration = time.monotonic() - start
                decision = self.route_confidence(
                    conf, mode=mode, force_review=force_tier2_review
                )
                self.telemetry.record_usage(
                    span,
                    model=model_name,
                    operation="chat",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    duration_seconds=duration,
                    extra_attributes={
                        "hep.tier1.confidence": conf,
                        "hep.tier1.decision": decision.value,
                    },
                )
        else:
            conf, rationale, findings, in_tok, out_tok = self.evaluator.score(
                node=node,
                agent_result=agent_result,
                phase_dir=phase_dir,
                methodology_excerpt=methodology_excerpt,
                plot_paths=plots,
                attempt_started_at=attempt_started_at,
                enforce_deliverable_freshness=enforce_deliverable_freshness,
            )
            duration = time.monotonic() - start
            decision = self.route_confidence(conf, mode=mode, force_review=force_tier2_review)

        return Tier1Evaluation(
            confidence=conf,
            decision=decision,
            rationale=rationale,
            findings=findings,
            model=model_name,
            duration_seconds=duration,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
