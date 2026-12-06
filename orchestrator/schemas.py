"""Pydantic v2 schemas and workspace artifact parsers/serializers."""

from __future__ import annotations

import json
import re
from collections import deque
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Phase 0: RESEARCH_REQUESTS.yaml
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-Analysis Input Manifest (`ANALYSIS_INPUT.yaml`) & Indexed Refs
# ---------------------------------------------------------------------------


class ReferenceDocument(BaseModel):
    """Single reference paper or internal note in `ANALYSIS_INPUT.yaml`."""

    source: str
    doc_id: str | None = None
    kind: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    force: bool = False


class ReferenceSpec(BaseModel):
    """Pinned core vs. broad literature references for an analysis."""

    core: list[ReferenceDocument] = Field(default_factory=list)
    broad: list[ReferenceDocument] = Field(default_factory=list)


class ReferenceRepo(BaseModel):
    """External reference repository (GitHub/GitLab/local) to inspect."""

    url: str
    provider: Literal["github", "gitlab", "local"] = "github"
    ref: str = "main"
    focus: list[str] = Field(default_factory=list)
    notes: str = ""


class DatasetInput(BaseModel):
    """Target dataset/ntuple specification."""

    path: str
    tree: str = "Events"
    notes: str = ""


class AnalysisInput(BaseModel):
    """Per-analysis input manifest (`ANALYSIS_INPUT.yaml`)."""

    analysis_name: str = "hep_analysis"
    goal: str
    references: ReferenceSpec = Field(default_factory=ReferenceSpec)
    reference_repos: list[ReferenceRepo] = Field(default_factory=list)
    datasets: list[DatasetInput] = Field(default_factory=list)


class IndexedReference(BaseModel):
    """Resolved knowledgebase reference recorded by Phase 0 Pre-Flight."""

    source: str
    tier: Literal["core", "broad"]
    doc_id: str
    status: str
    sha256: str | None = None
    notes: str = ""
    error: str | None = None


class IndexedReferences(BaseModel):
    """Manifest of resolved/ingested references (`INDEXED_REFERENCES.yaml`)."""

    server: str | None = None
    references: list[IndexedReference] = Field(default_factory=list)


class IngestDocumentItem(BaseModel):
    """Wire schema for a single document sent to a knowledgebase `ingest_tool`."""

    source: str
    filename: str | None = None
    content_base64: str | None = None
    tags: list[str] = Field(default_factory=list)
    kind: str | None = None
    force: bool = False


class IngestRequest(BaseModel):
    """Wire payload sent by Phase 0 Pre-Flight to a knowledgebase `ingest_tool`."""

    documents: list[IngestDocumentItem] = Field(default_factory=list)


class IngestResultItem(BaseModel):
    """Wire schema for a single document result returned by `ingest_tool`."""

    model_config = ConfigDict(extra="allow")

    doc_id: str | None = None
    status: str = "unknown"
    error: str | None = None


class IngestResponse(BaseModel):
    """Wire response parsed from a knowledgebase `ingest_tool` call."""

    model_config = ConfigDict(extra="allow")

    results: list[IngestResultItem] = Field(default_factory=list)


def load_analysis_input(path: Path) -> AnalysisInput:
    """Load and validate an `ANALYSIS_INPUT.yaml` manifest."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AnalysisInput.model_validate(raw)


def save_analysis_input(manifest: AnalysisInput, path: Path) -> None:
    """Serialize `ANALYSIS_INPUT.yaml`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


def load_indexed_references(path: Path) -> IndexedReferences:
    """Load `INDEXED_REFERENCES.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return IndexedReferences.model_validate(raw)


def save_indexed_references(refs: IndexedReferences, path: Path) -> None:
    """Serialize `INDEXED_REFERENCES.yaml`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(refs.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


class LiteratureQuery(BaseModel):
    """Single query dispatched to a Literature Scout sub-agent."""

    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    topic: str
    query: str
    pinned_refs: list[str] = Field(default_factory=list)
    required_outputs: list[str] = Field(default_factory=list)


class CodeArchaeologyQuery(BaseModel):
    """Single query dispatched to a Code-Archaeologist sub-agent."""

    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    feature: str
    query: str
    target_hints: list[str] = Field(default_factory=list)
    repo_url: str | None = None
    provider: str | None = None
    ref: str | None = None
    focus: list[str] = Field(default_factory=list)


class DataProfileRequest(BaseModel):
    """Data profiling request dispatched to the Data Profiler sub-agent."""

    data_paths: list[str] = Field(default_factory=list)
    expected_trees: list[str] = Field(default_factory=list)
    notes: str = ""


class ResearchRequests(BaseModel):
    """Lead Architect Pass 1 output schema (`RESEARCH_REQUESTS.yaml`)."""

    goal: str
    literature_queries: list[LiteratureQuery] = Field(default_factory=list)
    code_archaeology_queries: list[CodeArchaeologyQuery] = Field(default_factory=list)
    data_profile_request: DataProfileRequest = Field(default_factory=DataProfileRequest)


def load_research_requests(path: Path) -> ResearchRequests:
    """Load and validate RESEARCH_REQUESTS.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ResearchRequests.model_validate(raw)


def save_research_requests(req: ResearchRequests, path: Path) -> None:
    """Serialize RESEARCH_REQUESTS.yaml."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(req.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Phase 0 Pass 2 / Execution: DAG_PLAN.yaml
# ---------------------------------------------------------------------------


class NodeStatus(str, Enum):
    """Deterministic lifecycle states for a DAG node."""

    PENDING = "pending"
    RUNNING = "running"
    TIER1_GATE = "tier1_gate"
    TIER2_REVIEW = "tier2_review"
    APPROVED = "approved"
    REGRESSED = "regressed"
    HALTED_HUMAN_GATE = "halted_human_gate"
    FAILED = "failed"


class DagNode(BaseModel):
    """Single executable analysis node in DAG_PLAN.yaml."""

    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    name: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    deliverables: list[str] = Field(default_factory=list)
    human_gate: bool = False
    status: NodeStatus = NodeStatus.PENDING
    retries: int = 0
    regression_count: int = 0
    last_confidence: float | None = None
    last_error: str | None = None


class DagPlan(BaseModel):
    """Directed Acyclic Graph of analysis phases (`DAG_PLAN.yaml`)."""

    analysis_name: str
    goal: str
    nodes: list[DagNode] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dag(self) -> DagPlan:
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate node IDs found in DAG_PLAN.yaml")

        id_set = set(ids)
        for node in self.nodes:
            for dep in node.depends_on:
                if dep not in id_set:
                    raise ValueError(f"Node '{node.id}' depends on unknown node '{dep}'")
                if dep == node.id:
                    raise ValueError(f"Node '{node.id}' cannot depend on itself")

        # Cycle check via Kahn's algorithm
        in_deg: dict[str, int] = {n.id: len(n.depends_on) for n in self.nodes}
        children: dict[str, list[str]] = {n.id: [] for n in self.nodes}
        for node in self.nodes:
            for dep in node.depends_on:
                children[dep].append(node.id)

        q = deque([nid for nid, deg in in_deg.items() if deg == 0])
        visited = 0
        while q:
            curr = q.popleft()
            visited += 1
            for child in children[curr]:
                in_deg[child] -= 1
                if in_deg[child] == 0:
                    q.append(child)

        if visited != len(self.nodes):
            raise ValueError("Cycle detected in DAG_PLAN.yaml")
        return self

    def get_node(self, node_id: str) -> DagNode:
        """Return node by ID or raise KeyError."""
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(f"Unknown DAG node '{node_id}'")

    def downstream_nodes(self, node_id: str) -> list[str]:
        """Return all transitive downstream node IDs in topological order."""
        children: dict[str, list[str]] = {n.id: [] for n in self.nodes}
        for node in self.nodes:
            for dep in node.depends_on:
                children[dep].append(node.id)

        downstream: set[str] = set()
        queue = deque(children.get(node_id, []))
        while queue:
            curr = queue.popleft()
            if curr not in downstream:
                downstream.add(curr)
                queue.extend(children.get(curr, []))

        return [nid for nid in self.topological_order() if nid in downstream]

    def topological_order(self) -> list[str]:
        """Return node IDs in deterministic topological order."""
        in_deg: dict[str, int] = {n.id: len(n.depends_on) for n in self.nodes}
        children: dict[str, list[str]] = {n.id: [] for n in self.nodes}
        for node in self.nodes:
            for dep in node.depends_on:
                children[dep].append(node.id)

        q = deque([n.id for n in self.nodes if in_deg[n.id] == 0])
        order: list[str] = []
        while q:
            curr = q.popleft()
            order.append(curr)
            for child in children[curr]:
                in_deg[child] -= 1
                if in_deg[child] == 0:
                    q.append(child)
        return order

    def ready_nodes(self) -> list[DagNode]:
        """Return pending nodes whose dependencies are all approved."""
        approved = {n.id for n in self.nodes if n.status == NodeStatus.APPROVED}
        return [
            n
            for n in self.nodes
            if n.status == NodeStatus.PENDING and all(d in approved for d in n.depends_on)
        ]

    def is_complete(self) -> bool:
        """Return True iff every node is approved."""
        return bool(self.nodes) and all(n.status == NodeStatus.APPROVED for n in self.nodes)


def load_dag_plan(path: Path) -> DagPlan:
    """Load and validate DAG_PLAN.yaml."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return DagPlan.model_validate(raw)


def save_dag_plan(plan: DagPlan, path: Path) -> None:
    """Serialize DAG_PLAN.yaml."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(plan.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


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
    created_at: str = Field(default_factory=utc_now_iso)
    summary: str
    evidence: str = ""
    requested_fix: str = ""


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
            tickets.append(
                RegressionTicket(
                    ticket_id=ticket_id,
                    status=status_val,  # type: ignore[arg-type]
                    source_node=fields["source_node"],
                    target_node=fields["target_node"],
                    severity=sev_val,  # type: ignore[arg-type]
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


def mark_tickets_resolved(target_node: str, path: Path) -> list[str]:
    """Mark all open tickets targeting `target_node` as resolved. Returns resolved IDs."""
    tickets = parse_regression_tickets(path)
    resolved_ids: list[str] = []
    for t in tickets:
        if t.target_node == target_node and t.status == "open":
            t.status = "resolved"
            resolved_ids.append(t.ticket_id)
    if resolved_ids:
        save_regression_tickets(tickets, path)
    return resolved_ids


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
    command: str
    status: str


def append_jsonl(entry: BaseModel, path: Path) -> None:
    """Append a Pydantic model as a single JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry.model_dump(mode="json"), sort_keys=False) + "\n")


# ---------------------------------------------------------------------------
# Configuration Schemas
# ---------------------------------------------------------------------------


McpCategory = Literal["knowledgebase", "code_archaeology", "compute", "custom"]
McpAccess = Literal["read_only", "read_write"]
McpTransport = Literal["stdio", "streamable_http", "sse"]


class RoleHarnessConfig(BaseModel):
    """Harness adapter configuration for a single role."""

    adapter: Literal["claude_code", "generic_cli", "mock"] = "mock"
    model: str = "default"
    command: str = "claude"
    args_template: list[str] = Field(default_factory=list)
    prompt_mode: Literal["arg", "stdin", "file"] = "arg"
    output_format: Literal["text", "json", "jsonl"] = "text"
    allow_internal_subagents: bool = False
    permission_mode: str | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    strict_mcp_config: bool = False
    mcp_settings_path: str | None = None
    timeout_seconds: int = 300
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    env: dict[str, str] = Field(default_factory=dict)
    mcp_categories: list[McpCategory] | None = None
    mcp_servers: list[str] | None = None
    mcp_max_access: McpAccess | None = None


class HarnessesConfig(BaseModel):
    """Top-level `config/harnesses.yaml` schema."""

    roles: dict[str, RoleHarnessConfig]


class Tier1Config(BaseModel):
    """Tier-1 Decision Gate thresholds & backend settings."""

    auto_approve_threshold: float = 0.90
    escalate_threshold: float = 0.50
    evaluator: Literal["heuristic", "gemini"] = "heuristic"
    gemini_model: str = "gemini-2.5-flash"
    timeout_seconds: int = 60


class GuardrailsConfig(BaseModel):
    """Deterministic orchestrator guardrails."""

    max_retries_per_node: int = 3
    max_regressions_per_node: int = 3
    max_total_cost_usd: float = 25.0
    max_parallel_subagents: int = 4


class ThresholdsConfig(BaseModel):
    """Top-level `config/thresholds.yaml` schema."""

    tier1: Tier1Config = Field(default_factory=Tier1Config)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)


class McpServerConfig(BaseModel):
    """Single independent MCP server entry in `config/mcp_servers.json`."""

    category: McpCategory = "custom"
    access: McpAccess = "read_only"
    transport: McpTransport = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    allowed_tools: list[str] = Field(default_factory=list)
    read_only_tools: list[str] = Field(default_factory=list)
    read_only_args: list[str] = Field(default_factory=list)
    ingest_tool: str | None = None
    enabled: bool = True
    description: str = ""

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> McpServerConfig:
        if not self.enabled:
            return self
        if self.transport == "stdio" and not self.command:
            raise ValueError("MCP server with transport='stdio' requires 'command'")
        if self.transport in ("streamable_http", "sse") and not self.url:
            raise ValueError(f"MCP server with transport='{self.transport}' requires 'url'")
        return self

    def to_harness_dict(
        self, *, style: Literal["standard", "gemini"] = "standard"
    ) -> dict[str, Any]:
        """Serialize standard or Gemini MCP client fields without framework-only metadata."""
        if self.transport == "stdio":
            data: dict[str, Any] = {
                "command": self.command,
                "args": list(self.args),
            }
            if self.env:
                data["env"] = dict(self.env)
            if self.cwd:
                data["cwd"] = self.cwd
            return data

        if style == "gemini":
            if self.transport == "streamable_http":
                data = {"httpUrl": self.url}
            else:
                data = {"url": self.url}
        else:
            data = {
                "type": "http" if self.transport == "streamable_http" else "sse",
                "url": self.url,
            }
        if self.headers:
            data["headers"] = dict(self.headers)
        return data


class McpServersConfig(BaseModel):
    """Top-level `config/mcp_servers.json` schema."""

    mcpServers: dict[str, McpServerConfig] = Field(default_factory=dict)


def load_harnesses_config(path: Path) -> HarnessesConfig:
    """Load `config/harnesses.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return HarnessesConfig.model_validate(raw)


def load_thresholds_config(path: Path) -> ThresholdsConfig:
    """Load `config/thresholds.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ThresholdsConfig.model_validate(raw)


def load_mcp_servers_config(path: Path) -> McpServersConfig:
    """Load `config/mcp_servers.json`."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return McpServersConfig.model_validate(raw)
