"""Configuration schemas and loaders (`harnesses.yaml`, `thresholds.yaml`, `mcp_servers.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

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
    add_dirs: list[str] = Field(default_factory=list)  # extra readable dirs (claude_code)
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
    require_tier2_review: bool = False
    evaluator: Literal["heuristic", "gemini"] = "heuristic"
    gemini_model: str = "gemini-2.5-flash"
    timeout_seconds: int = 60


class GuardrailsConfig(BaseModel):
    """Deterministic orchestrator guardrails."""

    max_retries_per_node: int = 3
    max_regressions_per_node: int = 3
    max_spec_amendments: int = 3
    max_total_cost_usd: float = 25.0
    max_parallel_subagents: int = 4
    max_local_command_seconds: int = 1800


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
