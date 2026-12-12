import json
from pathlib import Path

from orchestrator.decision_gate import (
    DecisionGate,
    GateDecision,
    GeminiDecisionEvaluator,
)
from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import DagNode, Tier1Config


def test_decision_gate_thresholds_autonomous_and_gated(tmp_path: Path) -> None:
    gate = DecisionGate(Tier1Config(auto_approve_threshold=0.90, escalate_threshold=0.50))
    node = DagNode(
        id="n1",
        name="N1",
        description="desc",
        deliverables=["out.json"],
    )
    (tmp_path / "out.json").write_text('{"ok": true}', encoding="utf-8")
    (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")

    # >= 0.90 -> AUTO_APPROVE
    ev_high = gate.evaluate(
        node=node,
        agent_result=AgentResult(
            success=True,
            summary="ok",
            citations=["core §2"],
            metadata={"tier1_confidence_override": 0.94},
        ),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev_high.decision == GateDecision.AUTO_APPROVE

    # 0.50 <= c < 0.90 -> ESCALATE_TIER2
    ev_mid = gate.evaluate(
        node=node,
        agent_result=AgentResult(
            success=True,
            summary="ok",
            citations=["core §2"],
            metadata={"tier1_confidence_override": 0.72},
        ),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev_mid.decision == GateDecision.ESCALATE_TIER2

    # < 0.50 -> RETRY in autonomous, HALT_HUMAN_GATE in gated
    ev_low_auto = gate.evaluate(
        node=node,
        agent_result=AgentResult(
            success=True, summary="ok", metadata={"tier1_confidence_override": 0.35}
        ),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev_low_auto.decision == GateDecision.RETRY

    ev_low_gated = gate.evaluate(
        node=node,
        agent_result=AgentResult(
            success=True, summary="ok", metadata={"tier1_confidence_override": 0.35}
        ),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="gated",
    )
    assert ev_low_gated.decision == GateDecision.HALT_HUMAN_GATE


def test_heuristic_evaluator_detects_missing_and_sideband_defect(tmp_path: Path) -> None:
    gate = DecisionGate(Tier1Config())
    node = DagNode(
        id="stat_fit",
        name="Fit",
        description="fit",
        deliverables=["fit_results.json", "stat_validation.json"],
    )
    # Missing deliverables -> < 0.50 -> RETRY
    ev_missing = gate.evaluate(
        node=node,
        agent_result=AgentResult(success=True, summary="ok"),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev_missing.confidence < 0.50
    assert ev_missing.decision == GateDecision.RETRY

    # Present deliverables but truncated sideband -> escalates to Tier-2
    (tmp_path / "fit_results.json").write_text(json.dumps({"n_sideband": 0}), encoding="utf-8")
    (tmp_path / "stat_validation.json").write_text(
        json.dumps({"closure_pull": 2.5}), encoding="utf-8"
    )
    (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    ev_defect = gate.evaluate(
        node=node,
        agent_result=AgentResult(success=True, summary="ok", citations=["core §2"]),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert 0.50 <= ev_defect.confidence < 0.90
    assert ev_defect.decision == GateDecision.ESCALATE_TIER2


def test_gemini_decision_evaluator_payload_and_response(monkeypatch, tmp_path: Path) -> None:
    plot = tmp_path / "plot.png"
    plot.write_bytes(b"\x89PNG\r\n\x1a\n")
    node = DagNode(id="final_plots", name="Plots", description="plots", deliverables=["plot.png"])
    evaluator = GeminiDecisionEvaluator(model="gemini-2.5-flash")

    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 50},
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "confidence": 0.93,
                                            "rationale": "Clean plot",
                                            "findings": [],
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
            }

    class FakeClient:
        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json):
            assert "gemini-2.5-flash:generateContent" in url
            parts = json["contents"][0]["parts"]
            assert any("inline_data" in p for p in parts)
            return FakeResp()

    monkeypatch.setattr("httpx.Client", FakeClient)
    conf, rationale, findings, in_tok, out_tok = evaluator.score(
        node=node,
        agent_result=AgentResult(success=True, summary="done", citations=["core §2"]),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        plot_paths=[plot],
    )
    assert conf == 0.93
    assert rationale == "Clean plot"
    assert findings == []
    assert in_tok == 400
    assert out_tok == 50


def test_tier1_rejects_deliverable_marked_blocked(tmp_path: Path) -> None:
    gate = DecisionGate(Tier1Config())
    node = DagNode(id="input_audit", name="Audit", description="audit", deliverables=["audit.md"])
    (tmp_path / "audit.md").write_text(
        "# Audit\n\nStatus: BLOCKED — no datasets\n", encoding="utf-8"
    )
    (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    ev = gate.evaluate(
        node=node,
        agent_result=AgentResult(success=True, summary="ok", citations=["x"]),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev.confidence <= 0.30
    assert ev.decision == GateDecision.RETRY
    assert "BLOCKED" in ev.rationale


def test_p0_shipped_thresholds_always_escalates_to_tier2(tmp_path: Path) -> None:
    from orchestrator.schemas import load_thresholds_config

    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_thresholds_config(repo_root / "config" / "thresholds.yaml")
    gate = DecisionGate(cfg.tier1)
    node = DagNode(id="n1", name="N1", description="d", deliverables=["out.json"])
    (tmp_path / "out.json").write_text('{"ok": true}', encoding="utf-8")
    (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")

    ev = gate.evaluate(
        node=node,
        agent_result=AgentResult(success=True, summary="ok", citations=["core §1"]),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
    )
    assert ev.confidence == 1.0
    assert ev.decision == GateDecision.ESCALATE_TIER2


def test_p0_execution_evidence_requires_current_attempt_and_skips_malformed(
    tmp_path: Path,
) -> None:
    import os
    import time
    from datetime import UTC, datetime

    gate = DecisionGate(Tier1Config())
    node = DagNode(id="n1", name="N1", description="d", deliverables=["out.json"])
    (tmp_path / "out.json").write_text('{"ok": true}', encoding="utf-8")
    smoke = tmp_path / "smoke_test.log"
    smoke.write_text("old ok", encoding="utf-8")

    now = time.time()
    old_ts = now - 30.0
    os.utime(smoke, (old_ts, old_ts))
    old_iso = datetime.fromtimestamp(old_ts, tz=UTC).isoformat(timespec="seconds")
    now_iso = datetime.fromtimestamp(now, tz=UTC).isoformat(timespec="seconds")
    (tmp_path / "commands.jsonl").write_text(
        "\n".join(
            [
                "{malformed json",
                json.dumps(
                    {"timestamp": old_iso, "kind": "run", "exit_code": 0, "timed_out": False}
                ),
                json.dumps(
                    {"timestamp": now_iso, "kind": "run", "exit_code": 1, "timed_out": False}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ev = gate.evaluate(
        node=node,
        agent_result=AgentResult(success=True, summary="ok", citations=["core §1"]),
        phase_dir=tmp_path,
        methodology_excerpt="spec",
        mode="autonomous",
        attempt_started_at=now - 1.0,
    )
    # Missing fresh pass (-0.15) and latest current-attempt failure (-0.20) -> 0.65
    assert ev.confidence == 0.65
    assert any("No fresh smoke_test.log" in f for f in ev.findings)
    assert any("Latest hep-run command failed" in f for f in ev.findings)
