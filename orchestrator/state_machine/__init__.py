"""Deterministic DAG state machine, Phase 0 fan-out/fan-in, and git provenance."""

from __future__ import annotations

from orchestrator.state_machine.engine import OrchestratorEngine
from orchestrator.state_machine.phase0 import Phase0BlockedError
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
    "Phase0BlockedError",
    "resolve_mcps_for_role",
]
