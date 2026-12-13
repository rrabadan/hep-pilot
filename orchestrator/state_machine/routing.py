"""Pure node-routing policy (`decide(Outcome, NodeFacts) -> Action`)."""

from __future__ import annotations

from dataclasses import dataclass

from orchestrator.schemas import GateDecision, RegressionTicket


@dataclass(frozen=True)
class Outcome:
    """What happened in the current attempt (or stored review on gate resume)."""

    tier1: GateDecision | None = None
    tier1_findings: tuple[str, ...] = ()
    job_submitted: bool = False
    review_ok: bool = False
    verdict: str | None = None
    blinding_check: str | None = None
    new_tickets: tuple[RegressionTicket, ...] = ()
    tier1_rationale: str = ""
    review_summary: str = ""
    review_error: str | None = None


@dataclass(frozen=True)
class NodeFacts:
    """Derived state read before deciding how to transition a node."""

    node_id: str
    is_inplace: bool
    is_unblinded_node: bool
    run_unblinded: bool
    blinding_active: bool
    gated: bool
    human_approved: bool
    amendments_used: int
    max_amendments: int
    topo: tuple[str, ...]
    unblinded_targets: frozenset[str]
    jobs_used: int = 0
    max_jobs: int = 5


@dataclass(frozen=True)
class Approve:
    exclude_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class AwaitingJob:
    pass


@dataclass(frozen=True)
class Retry:
    reason: str


@dataclass(frozen=True)
class Requeue:
    pass


@dataclass(frozen=True)
class Halt:
    tag: str
    reason: str
    ticket_ids: tuple[str, ...] = ()
    source: str = "orchestrator"


@dataclass(frozen=True)
class Amend:
    ticket_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Invalidate:
    tickets: tuple[RegressionTicket, ...]


@dataclass(frozen=True)
class FixInPlace:
    primary: RegressionTicket
    tickets: tuple[RegressionTicket, ...]
    source_action: Approve | Requeue | Retry


@dataclass(frozen=True)
class Fail:
    reason: str
    tag: str = "failed_max_spec_amendments"


Action = Approve | AwaitingJob | Retry | Requeue | Halt | Amend | Invalidate | FixInPlace | Fail


def _review_retry_reason(o: Outcome, f: NodeFacts) -> str:
    if not o.review_ok:
        return f"Tier-2 reviewer failed: {o.review_error or o.review_summary}"
    if o.verdict is None:
        return (
            f"Tier-2 reviewer did not emit a valid Verdict in REVIEW_{f.node_id}.md "
            f"(summary: {o.review_summary})"
        )
    if o.verdict == "regressed":
        return (
            f"Tier-2 reviewer returned REGRESSED in REVIEW_{f.node_id}.md without appending "
            f"a new open ticket to REGRESSION_TICKETS.md (summary: {o.review_summary})"
        )
    return f"Tier-2 reviewer verdict '{o.verdict.upper()}': {o.review_summary}"


def decide(o: Outcome, f: NodeFacts) -> Action:
    """Pure ordered node-routing table (Rows 0a-0b and 1-13 of SPEC_PRUNE / SPEC_P1b)."""
    review_name = f"REVIEW_{f.node_id}.md"

    # Row 0a: Async job budget exhausted
    if o.job_submitted and f.jobs_used >= f.max_jobs:
        return Fail(
            reason=f"Guardrail exceeded: max_jobs_per_node ({f.max_jobs}) reached.",
            tag="failed_max_jobs",
        )

    # Row 0b: Valid async job submitted
    if o.job_submitted:
        return AwaitingJob()

    # Row 1: Tier-1 HALT_HUMAN_GATE
    if o.tier1 == GateDecision.HALT_HUMAN_GATE:
        tag = (
            "blinding_violation"
            if "blinding_violation" in o.tier1_findings
            else "halted_human_gate"
        )
        return Halt(tag=tag, reason=o.tier1_rationale, source="implementer")

    # Row 2: Tier-1 RETRY
    if o.tier1 == GateDecision.RETRY:
        return Retry(o.tier1_rationale)

    # Row 3: Blinding active, blinded node, blinding violation in review
    if f.blinding_active and not f.is_unblinded_node and o.blinding_check == "violation":
        return Halt(
            tag="blinding_violation",
            reason=f"Blinding violation reported in phases/{f.node_id}/{review_name}.",
            source="adversarial_reviewer",
        )

    # Row 4: Blinding active, blinded node, review ok, missing blinding check line
    if f.blinding_active and not f.is_unblinded_node and o.review_ok and o.blinding_check is None:
        return Retry(
            f"Tier-2 reviewer did not emit a valid 'Blinding check: PASS | VIOLATION' "
            f"in {review_name} (summary: {o.review_summary})"
        )

    wants_amend = o.review_ok and o.verdict == "needs_amendment"
    all_new_ids = tuple(t.ticket_id for t in o.new_tickets)
    topo_set = set(f.topo)

    # Row 5: Post-unblinding freeze (tickets targeting valid blinded nodes, or NEEDS_AMENDMENT)
    if f.run_unblinded and not f.human_approved:
        upstream_blinded = [
            t
            for t in o.new_tickets
            if t.target_node in topo_set and t.target_node not in f.unblinded_targets
        ]
        if upstream_blinded or wants_amend:
            what_ids = [t.ticket_id for t in upstream_blinded]
            what = f"tickets {', '.join(what_ids)}" if what_ids else "NEEDS_AMENDMENT"
            return Halt(
                tag="post_unblinding_change_requested",
                reason=(
                    f"Post-unblinding change requested ({what}); "
                    f"see phases/{f.node_id}/{review_name}."
                ),
                ticket_ids=all_new_ids,
            )

    # Row 6: Gated amendment approval halt
    if wants_amend and f.gated and not f.human_approved:
        return Halt(
            tag="amendment_requested",
            reason=(
                f"Spec amendment requested; awaiting gated approval "
                f"(see phases/{f.node_id}/{review_name})."
            ),
            ticket_ids=all_new_ids,
        )

    # Row 7: Amendment budget exhausted
    if wants_amend and f.amendments_used >= f.max_amendments:
        return Fail(f"Guardrail exceeded: max_spec_amendments ({f.max_amendments}) reached.")

    # Row 8: Execute spec amendment
    if wants_amend:
        return Amend(ticket_ids=all_new_ids)

    # Row 9: New tickets present, none targeting a valid node
    valid_tickets = tuple(t for t in o.new_tickets if t.target_node in topo_set)
    if o.new_tickets and not valid_tickets:
        return Retry(
            f"Regression ticket targeted unknown node(s): {[t.target_node for t in o.new_tickets]}"
        )

    # Row 10: Any valid ticket with effective_invalidates_outputs() -> full invalidation
    invalidating = tuple(t for t in valid_tickets if t.effective_invalidates_outputs())
    if invalidating:
        return Invalidate(tickets=invalidating)

    # Row 11: All valid tickets are in-place (skip FixInPlace for self-targeted APPROVED)
    if valid_tickets:
        primary = min(valid_tickets, key=lambda t: f.topo.index(t.target_node))
        if not (primary.target_node == f.node_id and o.review_ok and o.verdict == "approved"):
            if o.review_ok and o.verdict == "approved":
                source_action: Approve | Requeue | Retry = Approve(
                    exclude_ids=frozenset(all_new_ids)
                )
            elif o.review_ok and o.verdict == "regressed":
                source_action = Requeue()
            else:
                source_action = Retry(_review_retry_reason(o, f))
            return FixInPlace(primary=primary, tickets=valid_tickets, source_action=source_action)

    # Row 12: Review ok, verdict approved
    if o.review_ok and o.verdict == "approved":
        return Approve(exclude_ids=frozenset(all_new_ids))

    # Row 13: Otherwise retry
    return Retry(_review_retry_reason(o, f))
