"""Pure unit tests for `orchestrator.state_machine.routing.decide()`."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from orchestrator.schemas import GateDecision, RegressionTicket
from orchestrator.state_machine import routing
from orchestrator.state_machine.routing import (
    Amend,
    Approve,
    AwaitingJob,
    Fail,
    FixInPlace,
    Halt,
    Invalidate,
    NodeFacts,
    Outcome,
    Requeue,
    Retry,
    decide,
)


def _ticket(
    tid: str = "T1", *, source: str = "b", target: str = "a", inv: bool | None = True
) -> RegressionTicket:
    return RegressionTicket(
        ticket_id=tid, source_node=source, target_node=target,
        invalidates_outputs=inv, summary="s", requested_fix="f",
    )


def _facts(**over: object) -> NodeFacts:
    defaults: dict[str, object] = {
        "node_id": "b", "is_inplace": False, "is_unblinded_node": False,
        "run_unblinded": False, "blinding_active": False, "gated": False,
        "human_approved": False, "amendments_used": 0, "max_amendments": 3,
        "topo": ("a", "b", "c"), "unblinded_targets": frozenset(),
    }
    defaults.update(over)
    return NodeFacts(**defaults)  # type: ignore[arg-type]


def _outcome(**over: object) -> Outcome:
    defaults: dict[str, object] = {
        "tier1": GateDecision.ESCALATE_TIER2, "review_ok": True, "verdict": "approved",
    }
    defaults.update(over)
    return Outcome(**defaults)  # type: ignore[arg-type]


def test_routing_module_has_no_io_or_context_imports() -> None:
    src = Path(routing.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = {
        "pathlib", "io", "os", "subprocess", "json",
        "orchestrator.state_machine.context", "orchestrator.state_machine.roles",
    }
    assert not (imported & forbidden), f"Unexpected imports: {imported & forbidden}"


@pytest.mark.parametrize(
    ("case", "o_kw", "f_kw", "check"),
    [
        # Row 0a/0b: Async job submission and budget
        (
            "row0a_job_budget_exhausted_fails",
            {"job_submitted": True, "tier1": None},
            {"jobs_used": 5, "max_jobs": 5},
            lambda act: isinstance(act, Fail) and act.tag == "failed_max_jobs"
            and "max_jobs_per_node (5)" in act.reason,
        ),
        (
            "row0b_job_submitted_awaits",
            {"job_submitted": True, "tier1": None},
            {"jobs_used": 4, "max_jobs": 5},
            lambda act: isinstance(act, AwaitingJob),
        ),
        # Row 1: Tier-1 HALT_HUMAN_GATE
        (
            "row1_tier1_blinding_halt",
            {"tier1": GateDecision.HALT_HUMAN_GATE, "tier1_findings": ("blinding_violation",),
             "tier1_rationale": "bv", "review_ok": False, "verdict": None},
            {},
            lambda act: isinstance(act, Halt) and act.tag == "blinding_violation"
            and act.reason == "bv" and act.source == "implementer",
        ),
        (
            "row1_tier1_gated_halt",
            {"tier1": GateDecision.HALT_HUMAN_GATE, "tier1_findings": ("missing",),
             "tier1_rationale": "gated fail", "review_ok": False, "verdict": None},
            {"gated": True},
            lambda act: isinstance(act, Halt) and act.tag == "halted_human_gate"
            and act.reason == "gated fail" and act.source == "implementer",
        ),
        # Row 2: Tier-1 RETRY
        (
            "row2_tier1_retry",
            {"tier1": GateDecision.RETRY, "tier1_rationale": "missing deliverable",
             "review_ok": False, "verdict": None},
            {},
            lambda act: isinstance(act, Retry) and act.reason == "missing deliverable",
        ),
        # Row 3: Review blinding violation on blinded node
        (
            "row3_review_blinding_violation",
            {"blinding_check": "violation", "verdict": "rejected"},
            {"blinding_active": True, "is_unblinded_node": False},
            lambda act: isinstance(act, Halt) and act.tag == "blinding_violation"
            and act.source == "adversarial_reviewer",
        ),
        # Row 4: Missing blinding line on blinded node when review_ok=True
        (
            "row4_missing_blinding_line_retries",
            {"blinding_check": None, "verdict": "approved"},
            {"blinding_active": True, "is_unblinded_node": False},
            lambda act: isinstance(act, Retry) and "Blinding check" in act.reason,
        ),
        (
            "row4_unblinded_node_skips_blinding_check",
            {"blinding_check": None, "verdict": "approved"},
            {"blinding_active": True, "is_unblinded_node": True},
            lambda act: isinstance(act, Approve),
        ),
        # Row 5: Post-unblinding freeze
        (
            "row5_post_unblinding_blinded_ticket_halts",
            {"verdict": "regressed", "new_tickets": (_ticket("T-B", target="a", inv=True),)},
            {"node_id": "c", "run_unblinded": True, "is_unblinded_node": True,
             "unblinded_targets": frozenset({"b", "c"})},
            lambda act: isinstance(act, Halt) and act.tag == "post_unblinding_change_requested"
            and act.ticket_ids == ("T-B",),
        ),
        (
            "row5_post_unblinding_amendment_halts",
            {"verdict": "needs_amendment"},
            {"node_id": "b", "run_unblinded": True, "is_unblinded_node": True,
             "unblinded_targets": frozenset({"b", "c"})},
            lambda act: isinstance(act, Halt) and act.tag == "post_unblinding_change_requested",
        ),
        (
            "row5_crashed_review_with_amendment_retries",
            {"review_ok": False, "verdict": "needs_amendment", "review_error": "CLI crash"},
            {"node_id": "b", "run_unblinded": True, "is_unblinded_node": True,
             "unblinded_targets": frozenset({"b", "c"})},
            lambda act: isinstance(act, Retry) and "Tier-2 reviewer failed" in act.reason,
        ),
        (
            "row5_unblinded_target_routes_without_freeze",
            {"verdict": "regressed",
             "new_tickets": (_ticket("T-U", source="c", target="b", inv=True),)},
            {"node_id": "c", "run_unblinded": True, "is_unblinded_node": True,
             "unblinded_targets": frozenset({"b", "c"})},
            lambda act: isinstance(act, Invalidate)
            and [t.ticket_id for t in act.tickets] == ["T-U"],
        ),
        (
            "row5_human_approved_bypasses_freeze",
            {"verdict": "regressed", "new_tickets": (_ticket("T-B", target="a", inv=True),)},
            {"node_id": "c", "run_unblinded": True, "human_approved": True,
             "unblinded_targets": frozenset({"b", "c"})},
            lambda act: isinstance(act, Invalidate),
        ),
        # Rows 6-8: Spec amendments
        (
            "row6_gated_amendment_halts",
            {"verdict": "needs_amendment", "new_tickets": (_ticket("T-A"),)},
            {"gated": True},
            lambda act: isinstance(act, Halt) and act.tag == "amendment_requested"
            and act.ticket_ids == ("T-A",),
        ),
        (
            "row6_gated_amendment_approved_executes",
            {"verdict": "needs_amendment", "new_tickets": (_ticket("T-A"),)},
            {"gated": True, "human_approved": True},
            lambda act: isinstance(act, Amend) and act.ticket_ids == ("T-A",),
        ),
        (
            "row7_max_amendments_fails",
            {"verdict": "needs_amendment"},
            {"amendments_used": 3, "max_amendments": 3},
            lambda act: isinstance(act, Fail) and "max_spec_amendments" in act.reason,
        ),
        (
            "row8_autonomous_amendment_executes",
            {"verdict": "needs_amendment"},
            {"amendments_used": 1, "max_amendments": 3},
            lambda act: isinstance(act, Amend),
        ),
        # Row 9: Unknown ticket target
        (
            "row9_unknown_target_retries",
            {"verdict": "regressed", "new_tickets": (_ticket("T-BAD", target="nonexistent"),)},
            {},
            lambda act: isinstance(act, Retry) and "unknown node" in act.reason,
        ),
        # Row 10: Invalidating tickets
        (
            "row10_invalidating_true",
            {"verdict": "regressed", "new_tickets": (_ticket("T-INV", target="a", inv=True),)},
            {},
            lambda act: isinstance(act, Invalidate)
            and [t.ticket_id for t in act.tickets] == ["T-INV"],
        ),
        (
            "row10_omitted_invalidates_outputs_fails_safe",
            {"verdict": "regressed",
             "new_tickets": (_ticket("T-NONE", target="a", inv=None),
                             _ticket("T-DOC", target="a", inv=False))},
            {},
            lambda act: isinstance(act, Invalidate)
            and [t.ticket_id for t in act.tickets] == ["T-NONE"],
        ),
        # Row 11: In-place tickets
        (
            "row11_inplace_upstream_with_approved_source",
            {"verdict": "approved", "new_tickets": (_ticket("T-DOC", target="a", inv=False),)},
            {},
            lambda act: isinstance(act, FixInPlace) and act.primary.ticket_id == "T-DOC"
            and isinstance(act.source_action, Approve)
            and act.source_action.exclude_ids == frozenset({"T-DOC"}),
        ),
        (
            "row11_inplace_upstream_with_regressed_source",
            {"verdict": "regressed", "new_tickets": (_ticket("T-DOC", target="a", inv=False),)},
            {},
            lambda act: isinstance(act, FixInPlace) and isinstance(act.source_action, Requeue),
        ),
        (
            "row11_inplace_upstream_with_rejected_source_retries",
            {"verdict": "rejected", "review_summary": "bad",
             "new_tickets": (_ticket("T-DOC", target="a", inv=False),)},
            {},
            lambda act: isinstance(act, FixInPlace) and isinstance(act.source_action, Retry)
            and "REJECTED" in act.source_action.reason,
        ),
        (
            "row11_inplace_upstream_with_failed_review_retries",
            {"review_ok": False, "verdict": None, "review_error": "boom",
             "new_tickets": (_ticket("T-DOC", target="a", inv=False),)},
            {},
            lambda act: isinstance(act, FixInPlace) and isinstance(act.source_action, Retry)
            and "Tier-2 reviewer failed" in act.source_action.reason,
        ),
        (
            "row11_self_inplace_approved_skips_fix_inplace",
            {"verdict": "approved",
             "new_tickets": (_ticket("T-SELF", source="b", target="b", inv=False),)},
            {"node_id": "b"},
            lambda act: isinstance(act, Approve) and act.exclude_ids == frozenset({"T-SELF"}),
        ),
        (
            "row11_self_inplace_regressed_uses_fix_inplace",
            {"verdict": "regressed",
             "new_tickets": (_ticket("T-SELF", source="b", target="b", inv=False),)},
            {"node_id": "b"},
            lambda act: isinstance(act, FixInPlace) and isinstance(act.source_action, Requeue),
        ),
        # Row 12: Approved
        (
            "row12_approved",
            {"verdict": "approved"},
            {},
            lambda act: isinstance(act, Approve) and act.exclude_ids == frozenset(),
        ),
        # Row 13: Fallback retries
        (
            "row13_review_failed",
            {"review_ok": False, "verdict": "approved", "review_error": "timeout"},
            {},
            lambda act: isinstance(act, Retry) and "timeout" in act.reason,
        ),
        (
            "row13_missing_verdict_fails_closed",
            {"verdict": None, "review_summary": "unclear"},
            {},
            lambda act: isinstance(act, Retry) and "did not emit a valid Verdict" in act.reason,
        ),
        (
            "row13_regressed_without_ticket",
            {"verdict": "regressed", "new_tickets": ()},
            {},
            lambda act: isinstance(act, Retry)
            and "without appending a new open ticket" in act.reason,
        ),
        (
            "row13_rejected",
            {"verdict": "rejected", "review_summary": "poor fit"},
            {},
            lambda act: isinstance(act, Retry) and "REJECTED" in act.reason,
        ),
    ],
)
def test_decide_routing_table(case: str, o_kw: dict, f_kw: dict, check) -> None:
    act = decide(_outcome(**o_kw), _facts(**f_kw))
    assert check(act), f"{case}: unexpected action {act!r}"
