import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from orchestrator.decision_gate import evaluate_tier1
from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import DagNode, GateDecision, Tier1Config, load_thresholds_config
from tests.conftest import REPO_ROOT


def _setup_passing_phase(phase_dir: Path, *, rel: str = "out.json") -> None:
    (phase_dir / rel).write_text('{"ok": true}', encoding="utf-8")
    (phase_dir / "smoke_test.log").write_text("ok", encoding="utf-8")


@pytest.mark.parametrize(
    ("case", "mode", "fresh", "expected_dec", "expected_conf", "finding_sub"),
    [
        ("pass_clean", "autonomous", True, GateDecision.ESCALATE_TIER2, 1.0, None),
        (
            "pass_with_advisory", "autonomous", True,
            GateDecision.ESCALATE_TIER2, 1.0, "closure_pull",
        ),
        ("fail_agent_error", "autonomous", True, GateDecision.RETRY, 0.0, "agent_execution_failed"),
        ("fail_missing_deliv", "autonomous", True, GateDecision.RETRY, 0.0, "Missing deliverables"),
        (
            "fail_missing_gated", "gated", True,
            GateDecision.HALT_HUMAN_GATE, 0.0, "Missing deliverables",
        ),
        ("fail_empty_file", "autonomous", True, GateDecision.RETRY, 0.0, "Empty deliverables"),
        ("fail_empty_dir", "autonomous", True, GateDecision.RETRY, 0.0, "Empty deliverables"),
        ("fail_stale_deliv", "autonomous", True, GateDecision.RETRY, 0.0, "Stale deliverables"),
        ("pass_stale_waived_inplace", "autonomous", False, GateDecision.ESCALATE_TIER2, 1.0, None),
        ("fail_blocked_deliv", "autonomous", True, GateDecision.RETRY, 0.0, "BLOCKED"),
        (
            "fail_no_smoke_or_run", "autonomous", True,
            GateDecision.RETRY, 0.0, "No fresh smoke_test.log",
        ),
        (
            "fail_latest_hep_run", "autonomous", True,
            GateDecision.RETRY, 0.0, "Latest hep-run command",
        ),
    ],
)
def test_tier1_checklist(
    tmp_path: Path, case: str, mode: str, fresh: bool,
    expected_dec: GateDecision, expected_conf: float, finding_sub: str | None,
) -> None:
    deliv = "dir_out" if case == "fail_empty_dir" else "out.json"
    if case == "pass_with_advisory":
        delivs = ["fit_results.json", "stat_validation.json"]
    elif case == "fail_blocked_deliv":
        delivs = ["audit.md"]
    else:
        delivs = [deliv]
    node = DagNode(id="n1", name="N1", description="d", deliverables=delivs)
    now = time.time()
    old_ts = now - 30.0
    started: float | None = None
    agent_ok = case != "fail_agent_error"

    if case == "pass_clean":
        _setup_passing_phase(tmp_path)
    elif case == "pass_with_advisory":
        (tmp_path / "fit_results.json").write_text(json.dumps({"n_sideband": 0}), encoding="utf-8")
        (tmp_path / "stat_validation.json").write_text(
            json.dumps({"closure_pull": 2.5}), encoding="utf-8",
        )
        (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    elif case == "fail_agent_error":
        _setup_passing_phase(tmp_path)
    elif case in ("fail_missing_deliv", "fail_missing_gated"):
        (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    elif case == "fail_empty_file":
        (tmp_path / "out.json").write_text("", encoding="utf-8")
        (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    elif case == "fail_empty_dir":
        (tmp_path / "dir_out").mkdir()
        (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    elif case in ("fail_stale_deliv", "pass_stale_waived_inplace"):
        _setup_passing_phase(tmp_path)
        os.utime(tmp_path / "out.json", (old_ts, old_ts))
        started = now - 1.0
    elif case == "fail_blocked_deliv":
        (tmp_path / "audit.md").write_text(
            "# Audit\n\nStatus: BLOCKED — no data\n", encoding="utf-8",
        )
        (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")
    elif case == "fail_no_smoke_or_run":
        (tmp_path / "out.json").write_text('{"ok": true}', encoding="utf-8")
    elif case == "fail_latest_hep_run":
        (tmp_path / "out.json").write_text('{"ok": true}', encoding="utf-8")
        smoke = tmp_path / "smoke_test.log"
        smoke.write_text("old", encoding="utf-8")
        os.utime(smoke, (old_ts, old_ts))
        old_iso = datetime.fromtimestamp(old_ts, tz=UTC).isoformat(timespec="seconds")
        now_iso = datetime.fromtimestamp(now, tz=UTC).isoformat(timespec="seconds")
        (tmp_path / "commands.jsonl").write_text(
            "\n".join([
                "{malformed json",
                json.dumps({"timestamp": old_iso, "kind": "run", "exit_code": 0}),
                json.dumps({"timestamp": now_iso, "kind": "run", "exit_code": 1}),
            ]) + "\n", encoding="utf-8",
        )
        started = now - 1.0

    ev = evaluate_tier1(
        node=node,
        agent_result=AgentResult(
            success=agent_ok, summary="ok",
            error=None if agent_ok else "err", citations=["core §1"],
        ),
        phase_dir=tmp_path, mode=mode,
        attempt_started_at=started, enforce_deliverable_freshness=fresh,
    )
    assert ev.decision == expected_dec and ev.confidence == expected_conf
    if finding_sub is not None:
        assert any(finding_sub in f for f in ev.findings) or finding_sub in ev.rationale


def test_tier1_blinding_halt_and_legacy_config_compat(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy_thresholds.yaml"
    legacy.write_text(
        "tier1:\n  auto_approve_threshold: 0.9\n  escalate_threshold: 0.5\n"
        "  require_tier2_review: true\n  evaluator: heuristic\n  gemini_model: gemini-2.5-flash\n"
        "  timeout_seconds: 45\n", encoding="utf-8",
    )
    assert isinstance(load_thresholds_config(legacy).tier1, Tier1Config)
    cfg = load_thresholds_config(REPO_ROOT / "config" / "thresholds.yaml")
    assert cfg.guardrails.max_retries_per_node == 3

    _setup_passing_phase(tmp_path)
    (tmp_path / "commands.jsonl").write_text(
        json.dumps({"kind": "run", "exit_code": 2, "blinding_violation": True}) + "\n",
        encoding="utf-8",
    )
    node = DagNode(id="n1", name="N1", description="d", deliverables=["out.json"])
    res = AgentResult(success=True, summary="ok", citations=["core §1"])

    ev_blind = evaluate_tier1(
        node=node, agent_result=res, phase_dir=tmp_path, mode="autonomous",
    )
    assert ev_blind.decision == GateDecision.HALT_HUMAN_GATE
    assert ev_blind.findings == ["blinding_violation"]

    ev_unblind = evaluate_tier1(
        node=node, agent_result=res, phase_dir=tmp_path, mode="autonomous", is_unblinded=True,
    )
    assert ev_unblind.decision == GateDecision.RETRY and ev_unblind.confidence == 0.0


def test_tier1_partial_freshness_retry_behavior(tmp_path: Path) -> None:
    node = DagNode(id="mva", name="MVA", description="d", deliverables=["mva.json", "models"])
    (tmp_path / "mva.json").write_text('{"wp": 0.9}', encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "f0.cbm").write_text("model", encoding="utf-8")
    (tmp_path / "smoke_test.log").write_text("ok", encoding="utf-8")

    now = time.time()
    old_ts = now - 30.0
    os.utime(tmp_path / "models" / "f0.cbm", (old_ts, old_ts))
    os.utime(tmp_path / "models", (old_ts, old_ts))
    res = AgentResult(success=True, summary="ok", citations=["core §1"])

    # One fresh deliverable + one reused deliverable passes with allow_partial_freshness=True
    ev_partial = evaluate_tier1(
        node=node,
        agent_result=res,
        phase_dir=tmp_path,
        mode="autonomous",
        attempt_started_at=now - 1.0,
        allow_partial_freshness=True,
    )
    assert ev_partial.decision == GateDecision.ESCALATE_TIER2
    assert any("Unchanged deliverables reused" in f for f in ev_partial.findings)

    # Zero fresh deliverables still fails even with allow_partial_freshness=True
    os.utime(tmp_path / "mva.json", (old_ts, old_ts))
    ev_all_stale = evaluate_tier1(
        node=node,
        agent_result=res,
        phase_dir=tmp_path,
        mode="autonomous",
        attempt_started_at=now - 1.0,
        allow_partial_freshness=True,
    )
    assert ev_all_stale.decision == GateDecision.RETRY
    assert any("Stale deliverables" in f for f in ev_all_stale.findings)
