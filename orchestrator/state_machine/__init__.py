"""Deterministic DAG state machine, Planning gather/synthesize, and git provenance."""

from __future__ import annotations

from orchestrator.state_machine.engine import OrchestratorEngine
from orchestrator.state_machine.planning import PlanningBlockedError
from orchestrator.state_machine.provenance import (
    DEFAULT_WORKSPACE_GITIGNORE,
    GitProvenanceManager,
)
from orchestrator.state_machine.roles import ROLE_CAPABILITIES, resolve_mcps_for_role

__all__ = [
    "DEFAULT_WORKSPACE_GITIGNORE",
    "ROLE_CAPABILITIES",
    "GitProvenanceManager",
    "OrchestratorEngine",
    "PlanningBlockedError",
    "resolve_mcps_for_role",
]
