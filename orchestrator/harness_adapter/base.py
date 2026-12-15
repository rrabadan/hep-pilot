"""Base types, context/result dataclasses, prompt builder, and adapter ABC."""

from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from orchestrator.schemas import McpServerConfig, RegressionTicket, RoleHarnessConfig


@dataclass
class WorkspaceContext:
    """Scoped execution context passed to any harness adapter."""

    goal: str
    workspace_dir: Path
    repo_root: Path
    role_name: str
    node_id: str = "planning"
    pass_name: str = ""
    task_prompt: str = ""
    relevant_files: list[Path] = field(default_factory=list)
    open_tickets: list[RegressionTicket] = field(default_factory=list)
    retry_feedback: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def build_hep_env(
    ctx: WorkspaceContext, base_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Variables `hep-run` / `hep-env` read, plus this interpreter's bin dir on PATH.

    `base_env` is the environment the agent will get (default: this process's); PATH is
    extended from it, so a PATH set in a role's `env:` is kept.
    """
    env = {
        "HEP_ROLE": ctx.role_name,
        "HEP_WORKSPACE": str(ctx.workspace_dir.resolve()),
        "HEP_NODE_ID": ctx.node_id,
    }
    limit = ctx.metadata.get("max_command_seconds")
    if isinstance(limit, int) and limit > 0:
        env["HEP_MAX_COMMAND_SECONDS"] = str(limit)
    digests = ctx.metadata.get("blinded_digests")
    if isinstance(digests, (list, tuple)) and digests:
        env["HEP_BLINDED_DIGESTS"] = os.pathsep.join(str(d) for d in digests if d)
    else:
        env["HEP_BLINDED_DIGESTS"] = ""
    bin_dir = str(Path(sys.executable).parent)
    path = (os.environ if base_env is None else base_env).get("PATH", "")
    if bin_dir not in path.split(os.pathsep):
        env["PATH"] = bin_dir + (os.pathsep + path if path else "")
    return env


@dataclass
class AgentResult:
    """Normalized execution result returned by any HarnessAdapter."""

    success: bool
    summary: str
    output_files: list[Path] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    alternatives_rejected: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_seconds: float = 0.0
    raw_output: str = ""
    raw_stderr: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _format_skill_entry(path: Path) -> str:
    """Format a skill bullet with its frontmatter name and description when available."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return f"- {path}"
    if text.startswith("---\n"):
        parts = text.split("---\n", 2)
        if len(parts) >= 3:
            try:
                fm = yaml.safe_load(parts[1])
            except yaml.YAMLError:
                fm = None
            if isinstance(fm, dict):
                name = str(fm.get("name") or path.parent.name).strip()
                desc = " ".join(str(fm.get("description") or "").split())
                if desc:
                    return f"- `{name}` ({path}): {desc}"
    return f"- {path}"


def build_agent_prompt(
    ctx: WorkspaceContext,
    allowed_skills: list[Path],
    mcp_config: dict[str, McpServerConfig],
    *,
    allow_internal_subagents: bool = False,
) -> str:
    """Render a deterministic, harness-neutral task prompt for any CLI/API runner."""
    parts: list[str] = [
        f"# Role: {ctx.role_name}",
        f"# Node: {ctx.node_id}" + (f" ({ctx.pass_name})" if ctx.pass_name else ""),
        f"# Workspace (your current working directory): {ctx.workspace_dir}\n"
        "All workspace paths (e.g. RESEARCH_REQUESTS.yaml, research_briefs/..., "
        "DATA_PROFILE.md, phases/...) are relative to this directory; "
        "do not add a leading 'workspace/' prefix.",
        f"## Analysis Goal\n{ctx.goal}",
    ]
    if ctx.task_prompt:
        parts.append(f"## Specific Assignment\n{ctx.task_prompt}")
    if allowed_skills:
        skill_lines = "\n".join(_format_skill_entry(p) for p in allowed_skills)
        parts.append(f"## Allowed Skills (Read SKILL.md before executing)\n{skill_lines}")
    if mcp_config:
        mcp_lines = []
        for name in sorted(mcp_config.keys()):
            srv = mcp_config[name]
            line = f"- `{name}` (category={srv.category}, access={srv.access}"
            if srv.allowed_tools:
                line += f", allowed_tools={srv.allowed_tools}"
            line += ")"
            if srv.description:
                line += f": {srv.description}"
            mcp_lines.append(line)
        parts.append(
            "## Permitted MCP Servers (Discover exact tool schemas via MCP list_tools)\n"
            + "\n".join(mcp_lines)
        )
    if ctx.relevant_files:
        file_lines = "\n".join(f"- {p}" for p in ctx.relevant_files)
        parts.append(f"## Relevant Workspace Inputs\n{file_lines}")
    if ctx.open_tickets:
        ticket_lines = "\n".join(
            (
                f"- [{t.ticket_id}] ({t.severity}) from `{t.source_node}`: "
                f"{t.summary} | Fix: {t.requested_fix}"
            )
            for t in ctx.open_tickets
        )
        parts.append(f"## Open Regression Tickets Targeting This Node\n{ticket_lines}")
    if ctx.retry_feedback:
        parts.append(f"## Previous Attempt Feedback (Fix Before Finishing)\n{ctx.retry_feedback}")
    if not allow_internal_subagents:
        parts.append(
            "## Execution Constraints\n"
            "Do NOT spawn internal subagents or nested agent loops. "
            "Complete your assigned task directly and write your required workspace artifact(s); "
            "Planning gather step and multi-role orchestration are owned exclusively by hep-pilot."
        )
    return "\n\n".join(parts)


class HarnessAdapter(ABC):
    """Abstract interface wrapping any LLM coding harness."""

    def __init__(self, config: RoleHarnessConfig) -> None:
        self.config = config

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000.0) * self.config.input_cost_per_1m + (
            output_tokens / 1_000_000.0
        ) * self.config.output_cost_per_1m

    @abstractmethod
    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        """Execute an agent turn under this harness."""


MockHandler = Callable[[str, WorkspaceContext, list[Path], dict[str, McpServerConfig]], AgentResult]
