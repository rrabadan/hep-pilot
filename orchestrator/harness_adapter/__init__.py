"""Harness-agnostic agent execution adapters (Claude Code, Generic CLI, and Mock)."""

from __future__ import annotations

from orchestrator.harness_adapter.base import (
    AgentResult,
    HarnessAdapter,
    MockHandler,
    WorkspaceContext,
    build_agent_prompt,
)
from orchestrator.harness_adapter.claude_code import ClaudeCodeAdapter
from orchestrator.harness_adapter.generic_cli import GenericCLIAdapter
from orchestrator.harness_adapter.mock_benchmark import MockAdapter
from orchestrator.harness_adapter.output_parsers import (
    RateLimitedError,
    is_rate_limit_result,
    is_rate_limit_text,
)
from orchestrator.schemas import RoleHarnessConfig


def create_adapter(
    role_name: str,
    config: RoleHarnessConfig,
    *,
    override_adapter: str | None = None,
    mock_handler: MockHandler | None = None,
    benchmark_defect: bool = False,
) -> HarnessAdapter:
    """Instantiate the configured HarnessAdapter for a role."""
    adapter_name = override_adapter or config.adapter
    if adapter_name == "claude_code":
        return ClaudeCodeAdapter(config)
    if adapter_name == "generic_cli":
        return GenericCLIAdapter(config)
    if adapter_name == "mock":
        return MockAdapter(config, handler=mock_handler, benchmark_defect=benchmark_defect)
    raise ValueError(f"Unsupported harness adapter '{adapter_name}' for role '{role_name}'")


__all__ = [
    "AgentResult",
    "ClaudeCodeAdapter",
    "GenericCLIAdapter",
    "HarnessAdapter",
    "MockAdapter",
    "MockHandler",
    "WorkspaceContext",
    "RateLimitedError",
    "build_agent_prompt",
    "create_adapter",
    "is_rate_limit_result",
    "is_rate_limit_text",
]
