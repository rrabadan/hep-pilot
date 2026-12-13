"""Artifact schemas and parsers/serializers for tickets, decisions, and provenance logs."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# REGRESSION_TICKETS.md
# ---------------------------------------------------------------------------


class RegressionTicket(BaseModel):
    """Cross-phase defect ticket recorded in REGRESSION_TICKETS.md."""

    ticket_id: str
    status: Literal["open", "resolved"] = "open"
    source_node: str
    target_node: str
    severity: Literal["critical", "high", "medium", "low"] = "high"
    invalidates_outputs: bool | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    summary: str
    evidence: str = ""
    requested_fix: str = ""

    def effective_invalidates_outputs(self) -> bool:
        """Whether this ticket invalidates downstream-consumed deliverables (fail-safe True)."""
        return True if self.invalidates_outputs is None else self.invalidates_outputs


_TICKET_HEADER_RE = re.compile(r"^##\s+Ticket\s+([A-Za-z0-9_.-]+)\s*$")
_FIELD_RE = re.compile(r"^-\s*\*\*([a-zA-Z_]+)\*\*:\s*(.*)$")


def parse_regression_tickets(path: Path) -> list[RegressionTicket]:
    """Parse structured markdown blocks from REGRESSION_TICKETS.md."""
    if not path.exists():
        return []

    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[str, list[str]]] = []
    current_id: str | None = None
    current_lines: list[str] = []

    for line in lines:
        match = _TICKET_HEADER_RE.match(line.strip())
        if match:
            if current_id is not None:
                blocks.append((current_id, current_lines))
            current_id = match.group(1)
            current_lines = []
        elif current_id is not None:
            current_lines.append(line)

    if current_id is not None:
        blocks.append((current_id, current_lines))

    tickets: list[RegressionTicket] = []
    for ticket_id, body_lines in blocks:
        fields: dict[str, str] = {"ticket_id": ticket_id}
        last_key: str | None = None
        for line in body_lines:
            fmatch = _FIELD_RE.match(line.strip())
            if fmatch:
                key = fmatch.group(1).strip().lower()
                val = fmatch.group(2).strip()
                fields[key] = val
                last_key = key
            elif last_key and line.strip():
                fields[last_key] = f"{fields[last_key]}\n{line.strip()}".strip()

        if "source_node" in fields and "target_node" in fields and "summary" in fields:
            status_val = fields.get("status", "open").lower()
            if status_val not in ("open", "resolved"):
                status_val = "open"
            sev_val = fields.get("severity", "high").lower()
            if sev_val not in ("critical", "high", "medium", "low"):
                sev_val = "high"
            raw_inv = fields.get("invalidates_outputs", "").strip().lower()
            inv_val: bool | None = None
            if raw_inv in ("true", "yes", "1"):
                inv_val = True
            elif raw_inv in ("false", "no", "0"):
                inv_val = False
            tickets.append(
                RegressionTicket(
                    ticket_id=ticket_id,
                    status=status_val,  # type: ignore[arg-type]
                    source_node=fields["source_node"],
                    target_node=fields["target_node"],
                    severity=sev_val,  # type: ignore[arg-type]
                    invalidates_outputs=inv_val,
                    created_at=fields.get("created_at", utc_now_iso()),
                    summary=fields["summary"],
                    evidence=fields.get("evidence", ""),
                    requested_fix=fields.get("requested_fix", ""),
                )
            )
    return tickets


def format_regression_tickets(tickets: list[RegressionTicket]) -> str:
    """Render tickets to REGRESSION_TICKETS.md Markdown format."""
    lines = ["# Regression Tickets", ""]
    for t in tickets:
        lines.extend(
            [
                f"## Ticket {t.ticket_id}",
                f"- **status**: {t.status}",
                f"- **source_node**: {t.source_node}",
                f"- **target_node**: {t.target_node}",
                f"- **severity**: {t.severity}",
                *(
                    [f"- **invalidates_outputs**: {str(t.invalidates_outputs).lower()}"]
                    if t.invalidates_outputs is not None
                    else []
                ),
                f"- **created_at**: {t.created_at}",
                f"- **summary**: {t.summary}",
                f"- **evidence**: {t.evidence}",
                f"- **requested_fix**: {t.requested_fix}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def save_regression_tickets(tickets: list[RegressionTicket], path: Path) -> None:
    """Write all tickets atomically to REGRESSION_TICKETS.md."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_regression_tickets(tickets), encoding="utf-8")


def append_regression_ticket(ticket: RegressionTicket, path: Path) -> None:
    """Append or update a ticket in REGRESSION_TICKETS.md."""
    tickets = parse_regression_tickets(path)
    tickets = [t for t in tickets if t.ticket_id != ticket.ticket_id]
    tickets.append(ticket)
    save_regression_tickets(tickets, path)


def mark_tickets_resolved(
    target_node: str, path: Path, *, exclude_ids: set[str] | None = None
) -> list[str]:
    """Mark open tickets targeting `target_node` as resolved, skipping `exclude_ids`."""
    tickets = parse_regression_tickets(path)
    excluded = exclude_ids or set()
    resolved_ids: list[str] = []
    for t in tickets:
        if t.target_node == target_node and t.status == "open" and t.ticket_id not in excluded:
            t.status = "resolved"
            resolved_ids.append(t.ticket_id)
    if resolved_ids:
        save_regression_tickets(tickets, path)
    return resolved_ids


_REVIEW_VERDICT_RE = re.compile(
    r"^\s*(?:[-*#]+\s*)?(?:\*\*verdict:\*\*|\*\*verdict\*\*\s*:|\*\*verdict\s*:|verdict\s*:)"
    r"\s*(?:\*\*)?`?(approved|rejected|regressed|retry|failed|needs[_ ]amendment)`?\b",
    re.IGNORECASE | re.MULTILINE,
)

_DOWNSTREAM_IMPACT_RE = re.compile(
    r"^\s*(?:[-*#]+\s*)?"
    r"(?:\*\*downstream\s+impact:\*\*|\*\*downstream\s+impact\*\*\s*:|\*\*downstream\s+impact\s*:|downstream\s+impact\s*:)"
    r"\s*(?:\*\*)?`?(none|changed)`?\b",
    re.IGNORECASE | re.MULTILINE,
)

_BLINDING_CHECK_RE = re.compile(
    r"^\s*(?:[-*#]+\s*)?"
    r"(?:\*\*blinding\s+check:\*\*|\*\*blinding\s+check\*\*\s*:|\*\*blinding\s+check\s*:|blinding\s+check\s*:)"
    r"\s*(?:\*\*)?`?(pass|violation)`?\b",
    re.IGNORECASE | re.MULTILINE,
)


def parse_review_verdict(path: Path) -> str | None:
    """Parse lowercase Tier-2 verdict (`approved|rejected|regressed|retry|failed|needs_amendment`)."""  # noqa: E501
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    matches = list(_REVIEW_VERDICT_RE.finditer(text))
    # Last match wins: the final conclusion supersedes quoted/template/draft lines.
    return matches[-1].group(1).lower().replace(" ", "_") if matches else None


def parse_downstream_impact(path: Path) -> str | None:
    """Parse lowercase `Downstream impact: none | changed` from an in-place re-run review."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    matches = list(_DOWNSTREAM_IMPACT_RE.finditer(text))
    return matches[-1].group(1).lower() if matches else None


def parse_blinding_check(path: Path) -> str | None:
    """Parse lowercase `Blinding check: pass | violation` from a blinded node review."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    matches = list(_BLINDING_CHECK_RE.finditer(text))
    return matches[-1].group(1).lower() if matches else None


# ---------------------------------------------------------------------------
# Observability Logs: DECISION_LOG.jsonl & provenance.jsonl
# ---------------------------------------------------------------------------


class DecisionLogEntry(BaseModel):
    """Scientific decision ledger entry matching Layer 5 spec."""

    timestamp: str = Field(default_factory=utc_now_iso)
    node_id: str
    agent_role: str
    proposal: str
    alternatives_rejected: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    tier1_confidence: float | None = None
    tier2_verdict: str | None = None


class ProvenanceEntry(BaseModel):
    """Append-only artifact lineage entry."""

    timestamp: str = Field(default_factory=utc_now_iso)
    node_id: str
    git_commit: str
    data_hashes: dict[str, str] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    env_lock_hash: str | None = None
    orchestrator_version: str | None = None
    harness_versions: dict[str, str] = Field(default_factory=dict)
    command: str
    status: str


def append_jsonl(entry: BaseModel, path: Path) -> None:
    """Append a Pydantic model as a single JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry.model_dump(mode="json"), sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# Async Job Handoff (`phases/<node>/JOB_HANDLE.yaml`)
# ---------------------------------------------------------------------------


class JobHandle(BaseModel):
    """Detached/async job handoff contract written by `hep-run`."""

    backend: str = Field(default="local", min_length=1)
    job_id: str = Field(..., min_length=1)
    event_log: str = Field(..., min_length=1)
    stdout_glob: str = ""
    stderr_glob: str = ""
    poll_interval_seconds: int = Field(default=120, ge=1)
    max_wait_hours: float = Field(default=24.0, gt=0)
    collect: str = ""
    submitted_at: str = Field(default_factory=utc_now_iso)


def load_job_handle(path: Path) -> JobHandle:
    """Load and validate `JOB_HANDLE.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return JobHandle.model_validate(raw)


def save_job_handle(handle: JobHandle, path: Path) -> None:
    """Serialize `JOB_HANDLE.yaml`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(handle.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
