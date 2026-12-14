"""Planning synthesis step / Execution DAG schemas (`DAG_PLAN.yaml`) and graph queries."""

from __future__ import annotations

from collections import deque
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


class GateDecision(str, Enum):
    """Routing outcomes produced by the Tier-1 Decision Gate."""

    ESCALATE_TIER2 = "escalate_tier2"
    RETRY = "retry"
    HALT_HUMAN_GATE = "halt_human_gate"


class NodeStatus(str, Enum):
    """Deterministic lifecycle states for a DAG node."""

    PENDING = "pending"
    RUNNING = "running"
    AWAITING_JOB = "awaiting_job"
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
    gate_reason: str | None = None
    requires_unblinded_data: bool = False
    status: NodeStatus = NodeStatus.PENDING
    retries: int = 0
    regression_count: int = 0
    last_confidence: float | None = None
    last_error: str | None = None

    @model_validator(mode="after")
    def _normalize_deliverables(self) -> DagNode:
        """Deliverables are relative to `phases/<id>/`; accept `phases/<id>/x` and `./x` too."""
        prefix = f"phases/{self.id}/"
        cleaned: list[str] = []
        for rel in self.deliverables:
            rel = rel.strip()
            while rel.startswith("./"):
                rel = rel[2:]
            if rel.startswith(prefix):
                rel = rel[len(prefix) :]
            cleaned.append(rel)
        self.deliverables = cleaned
        return self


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

        for node in self.nodes:
            if node.human_gate and not (node.gate_reason or "").strip():
                raise ValueError(
                    f"Node '{node.id}' sets human_gate=True and must provide a "
                    "non-empty gate_reason."
                )
            if node.requires_unblinded_data and not node.human_gate:
                raise ValueError(
                    f"Node '{node.id}' sets requires_unblinded_data=True and must set "
                    "human_gate=True."
                )
            if node.requires_unblinded_data:
                for desc_id in self.downstream_nodes(node.id):
                    if desc_id != "result" or children[desc_id]:
                        raise ValueError(
                            f"Node '{desc_id}' runs after unblinding node '{node.id}'; "
                            "only the terminal 'result' node may depend on an unblinding node "
                            "(move systematics and other analysis nodes upstream)."
                        )
        return self

    def ancestors(self, node_id: str) -> list[str]:
        """Return all transitive ancestor node IDs in topological order."""
        target = self.get_node(node_id)
        seen: set[str] = set()
        queue = deque(target.depends_on)
        while queue:
            curr = queue.popleft()
            if curr not in seen:
                seen.add(curr)
                queue.extend(self.get_node(curr).depends_on)
        return [nid for nid in self.topological_order() if nid in seen]

    def is_unblinded_node(self, node_id: str) -> bool:
        """True iff `node_id` or any transitive ancestor sets `requires_unblinded_data`."""
        if self.get_node(node_id).requires_unblinded_data:
            return True
        return any(self.get_node(aid).requires_unblinded_data for aid in self.ancestors(node_id))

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
        """Return pending nodes whose dependencies are all approved.

        Excludes `AWAITING_JOB` nodes and their descendants automatically.
        """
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
