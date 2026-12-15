"""Claude Code CLI harness adapter (`claude -p ... --output-format json`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from orchestrator.harness_adapter.base import (
    AgentResult,
    HarnessAdapter,
    WorkspaceContext,
    build_agent_prompt,
    build_hep_env,
)
from orchestrator.harness_adapter.output_parsers import (
    _coerce_subprocess_text,
    _parse_claude_json_output,
)
from orchestrator.mcp_client import write_scoped_mcp_json
from orchestrator.schemas import McpServerConfig


def _has_flag(args: list[str], *flags: str) -> bool:
    """Return True if any flag in `flags` appears in `args` (exact or `--flag=...`)."""
    return any(a == flag or a.startswith(f"{flag}=") for a in args for flag in flags)


def _build_claude_allowed_tools(
    explicit_tools: list[str],
    mcp_config: dict[str, McpServerConfig] | None,
) -> list[str]:
    """Combine explicit `--allowedTools` entries with MCP server tool patterns."""
    tools: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        if item and item not in seen:
            seen.add(item)
            tools.append(item)

    for tool in explicit_tools:
        _add(tool)
    if mcp_config:
        for server_name in sorted(mcp_config.keys()):
            srv = mcp_config[server_name]
            if srv.allowed_tools:
                for tool in srv.allowed_tools:
                    _add(f"mcp__{server_name}__{tool}")
            else:
                _add(f"mcp__{server_name}__*")
    return tools


def _build_claude_disallowed_tools(
    allow_internal_subagents: bool,
    mcp_config: dict[str, McpServerConfig] | None,
) -> list[str]:
    """Collect disallowed tools: internal subagents (when off) + write tools on read-only MCPs."""
    tools: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        if item and item not in seen:
            seen.add(item)
            tools.append(item)

    if not allow_internal_subagents:
        _add("Agent")
        _add("Task")
    if mcp_config:
        for server_name in sorted(mcp_config.keys()):
            srv = mcp_config[server_name]
            if srv.access != "read_only":
                continue
            allowed = set(srv.allowed_tools)
            candidates = list(srv.write_tools)
            if srv.ingest_tool:
                candidates.append(srv.ingest_tool)
            for tool in candidates:
                if tool not in allowed:
                    _add(f"mcp__{server_name}__{tool}")
    return tools


class ClaudeCodeAdapter(HarnessAdapter):
    """Adapter for Claude Code CLI (`claude -p ... --output-format json`)."""

    def build_command(
        self,
        *,
        prompt: str,
        role_prompt: str,
        mcp_json_path: Path | None,
        mcp_config: dict[str, McpServerConfig] | None = None,
        add_dirs: list[Path] | None = None,
    ) -> list[str]:
        cmd = [
            self.config.command or "claude",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--append-system-prompt",
            role_prompt,
        ]
        if self.config.model and self.config.model != "default":
            cmd.extend(["--model", self.config.model])
        if self.config.permission_mode and not _has_flag(
            self.config.args_template, "--permission-mode"
        ):
            cmd.extend(["--permission-mode", self.config.permission_mode])
        already = {
            self.config.args_template[i + 1]
            for i, a in enumerate(self.config.args_template[:-1])
            if a == "--add-dir"
        }
        for directory in add_dirs or []:
            if str(directory) not in already:
                cmd.extend(["--add-dir", str(directory)])
        if mcp_json_path is not None:
            cmd.extend(["--mcp-config", str(mcp_json_path)])
        if self.config.strict_mcp_config and not _has_flag(
            self.config.args_template, "--strict-mcp-config"
        ):
            cmd.append("--strict-mcp-config")
        if not _has_flag(self.config.args_template, "--setting-sources"):
            cmd.extend(["--setting-sources", ""])
        if not _has_flag(self.config.args_template, "--disable-slash-commands"):
            cmd.append("--disable-slash-commands")
        allowed_tools = _build_claude_allowed_tools(self.config.allowed_tools, mcp_config)
        if allowed_tools and not _has_flag(
            self.config.args_template, "--allowedTools", "--allowed-tools"
        ):
            cmd.extend(["--allowedTools", ",".join(allowed_tools)])
        disallowed_tools = _build_claude_disallowed_tools(
            self.config.allow_internal_subagents, mcp_config
        )
        if disallowed_tools and not _has_flag(
            self.config.args_template, "--disallowedTools", "--disallowed-tools"
        ):
            cmd.extend(["--disallowedTools", ",".join(disallowed_tools)])
        if self.config.args_template:
            cmd.extend(self.config.args_template)
        return cmd

    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        start = time.monotonic()
        binary = self.config.command or "claude"
        if shutil.which(binary) is None:
            return AgentResult(
                success=False,
                summary=f"Claude Code CLI binary '{binary}' not found on PATH.",
                duration_seconds=time.monotonic() - start,
                error=f"Missing CLI executable: {binary}",
            )

        prompt = build_agent_prompt(
            workspace_context,
            allowed_skills,
            mcp_config,
            allow_internal_subagents=self.config.allow_internal_subagents,
        )
        env = os.environ.copy()
        env.update(self.config.env)
        env.update(build_hep_env(workspace_context, env))
        env["HEP_ALLOW_INTERNAL_SUBAGENTS"] = "1" if self.config.allow_internal_subagents else "0"

        repo_resolved = workspace_context.repo_root.resolve()
        ws_resolved = workspace_context.workspace_dir.resolve()
        add_dirs = [repo_resolved] if repo_resolved != ws_resolved else []
        extras = [*self.config.add_dirs, *workspace_context.metadata.get("data_dirs", [])]
        for extra in extras:
            resolved = Path(extra).expanduser().resolve()
            if resolved not in add_dirs and resolved != ws_resolved:
                add_dirs.append(resolved)

        with tempfile.TemporaryDirectory() as tmpdir:
            mcp_json_path: Path | None = None
            if mcp_config:
                mcp_json_path = write_scoped_mcp_json(mcp_config, Path(tmpdir) / "mcp.json")
            cmd = self.build_command(
                prompt=prompt,
                role_prompt=role_prompt,
                mcp_json_path=mcp_json_path,
                mcp_config=mcp_config,
                add_dirs=add_dirs,
            )
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(workspace_context.workspace_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return AgentResult(
                    success=False,
                    summary=f"Claude Code CLI timed out after {self.config.timeout_seconds}s.",
                    duration_seconds=time.monotonic() - start,
                    raw_output=_coerce_subprocess_text(exc.stdout),
                    raw_stderr=_coerce_subprocess_text(exc.stderr),
                    error="TimeoutExpired",
                    metadata={"timed_out": True},
                )

        duration = time.monotonic() - start
        stdout_text = _coerce_subprocess_text(proc.stdout)
        stderr_text = _coerce_subprocess_text(proc.stderr)
        if proc.returncode != 0:
            # The JSON result is still printed on failure (e.g. a usage limit): keep its cost
            # and its message, so the spend is counted and the reason is visible.
            parsed = _parse_claude_json_output(stdout_text, duration, self.estimate_cost)
            from_json = parsed.metadata.get("usage_source") == "parsed_json"
            reason = (parsed.error if from_json else None) or stderr_text.strip()
            return AgentResult(
                success=False,
                summary=f"Claude Code exited with code {proc.returncode}"
                + (f": {reason}" if reason else ""),
                input_tokens=parsed.input_tokens if from_json else 0,
                output_tokens=parsed.output_tokens if from_json else 0,
                cost_usd=parsed.cost_usd if from_json else 0.0,
                duration_seconds=duration,
                raw_output=stdout_text,
                raw_stderr=stderr_text,
                error=reason or f"Exit code {proc.returncode}",
                metadata={**(parsed.metadata if from_json else {}), "returncode": proc.returncode},
            )

        res = _parse_claude_json_output(stdout_text, duration, self.estimate_cost)
        res.raw_stderr = stderr_text
        res.metadata.setdefault("returncode", proc.returncode)
        return res
