"""Harness-agnostic agent execution adapters (Claude Code, Generic CLI, and Mock)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from orchestrator.mcp_client import write_scoped_mcp_json
from orchestrator.schemas import (
    CodeArchaeologyQuery,
    DagNode,
    DagPlan,
    DataProfileRequest,
    LiteratureQuery,
    McpServerConfig,
    RegressionTicket,
    ResearchRequests,
    RoleHarnessConfig,
    append_regression_ticket,
    save_dag_plan,
    save_research_requests,
)


@dataclass
class WorkspaceContext:
    """Scoped execution context passed to any harness adapter."""

    goal: str
    workspace_dir: Path
    repo_root: Path
    role_name: str
    node_id: str = "phase0"
    pass_name: str = ""
    task_prompt: str = ""
    relevant_files: list[Path] = field(default_factory=list)
    open_tickets: list[RegressionTicket] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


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
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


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
        f"# Workspace: {ctx.workspace_dir}",
        f"## Analysis Goal\n{ctx.goal}",
    ]
    if ctx.task_prompt:
        parts.append(f"## Specific Assignment\n{ctx.task_prompt}")
    if allowed_skills:
        skill_lines = "\n".join(f"- {p}" for p in allowed_skills)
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
    if not allow_internal_subagents:
        parts.append(
            "## Execution Constraints\n"
            "Do NOT spawn internal subagents or nested agent loops. "
            "Complete your assigned task directly and write your required workspace artifact(s); "
            "Phase 0 fan-out and multi-role orchestration are owned exclusively by hep-pilot."
        )
    return "\n\n".join(parts)


_SETTINGS_LOCKS_GUARD = threading.Lock()
_SETTINGS_LOCKS: dict[Path, threading.Lock] = {}


def _get_settings_lock(path: Path) -> threading.Lock:
    with _SETTINGS_LOCKS_GUARD:
        lock = _SETTINGS_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _SETTINGS_LOCKS[path] = lock
        return lock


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
    for server_name in sorted((mcp_config or {}).keys()):
        srv = mcp_config[server_name]  # type: ignore[index]
        if srv.allowed_tools:
            for tool in srv.allowed_tools:
                _add(f"mcp__{server_name}__{tool}")
        else:
            _add(f"mcp__{server_name}__*")
    return tools


@contextmanager
def _scoped_workspace_mcp_settings(
    workspace_dir: Path,
    rel_path: str,
    mcp_config: dict[str, McpServerConfig],
    *,
    style: Literal["standard", "gemini"],
) -> Iterator[Path]:
    """Temporarily inject scoped `mcpServers` into a workspace settings file and restore on exit."""
    ws_root = workspace_dir.resolve()
    target = (ws_root / rel_path).resolve()
    if not target.is_relative_to(ws_root) or target == ws_root:
        raise ValueError(
            f"mcp_settings_path '{rel_path}' resolves outside workspace '{ws_root}': {target}"
        )

    lock = _get_settings_lock(target)
    with lock:
        existed = target.exists()
        original_bytes = target.read_bytes() if existed else None

        created_dirs: list[Path] = []
        cur = target.parent
        while cur != ws_root and cur.is_relative_to(ws_root):
            if not cur.exists():
                created_dirs.append(cur)
            cur = cur.parent

        data: dict[str, Any] = {}
        if original_bytes is not None:
            try:
                parsed = json.loads(original_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    data = parsed
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = {}

        data["mcpServers"] = {
            name: srv.to_harness_dict(style=style) for name, srv in sorted(mcp_config.items())
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

        try:
            yield target
        finally:
            if existed and original_bytes is not None:
                target.write_bytes(original_bytes)
            else:
                if target.exists():
                    target.unlink()
                for d in created_dirs:
                    if d.is_dir():
                        try:
                            d.rmdir()
                        except OSError:
                            break


class HarnessAdapter(ABC):
    """Abstract interface wrapping any LLM coding harness."""

    def __init__(self, config: RoleHarnessConfig) -> None:
        self.config = config

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.config.input_cost_per_1m
            + (output_tokens / 1_000_000.0) * self.config.output_cost_per_1m
        )

    @abstractmethod
    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        """Execute an agent turn under this harness."""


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
        if add_dirs and not _has_flag(self.config.args_template, "--add-dir"):
            for directory in add_dirs:
                cmd.extend(["--add-dir", str(directory)])
        if mcp_json_path is not None:
            cmd.extend(["--mcp-config", str(mcp_json_path)])
        if self.config.strict_mcp_config and not _has_flag(
            self.config.args_template, "--strict-mcp-config"
        ):
            cmd.append("--strict-mcp-config")
        allowed_tools = _build_claude_allowed_tools(self.config.allowed_tools, mcp_config)
        if allowed_tools and not _has_flag(
            self.config.args_template, "--allowedTools", "--allowed-tools"
        ):
            cmd.extend(["--allowedTools", ",".join(allowed_tools)])
        if not self.config.allow_internal_subagents and not _has_flag(
            self.config.args_template, "--disallowedTools", "--disallowed-tools"
        ):
            cmd.extend(["--disallowedTools", "Agent,Task"])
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
        env["HEP_ALLOW_INTERNAL_SUBAGENTS"] = "1" if self.config.allow_internal_subagents else "0"

        repo_resolved = workspace_context.repo_root.resolve()
        ws_resolved = workspace_context.workspace_dir.resolve()
        add_dirs = [repo_resolved] if repo_resolved != ws_resolved else []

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
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return AgentResult(
                    success=False,
                    summary=f"Claude Code CLI timed out after {self.config.timeout_seconds}s.",
                    duration_seconds=time.monotonic() - start,
                    error="TimeoutExpired",
                )

        duration = time.monotonic() - start
        if proc.returncode != 0:
            return AgentResult(
                success=False,
                summary=f"Claude Code exited with code {proc.returncode}",
                duration_seconds=duration,
                raw_output=proc.stdout,
                error=proc.stderr.strip() or f"Exit code {proc.returncode}",
            )

        return _parse_claude_json_output(proc.stdout, duration, self.estimate_cost)


def _parse_claude_json_output(
    stdout: str,
    duration: float,
    cost_fn: Callable[[int, int], float],
) -> AgentResult:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return AgentResult(
            success=True,
            summary=stdout.strip()[:500] or "Completed",
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "raw_text_fallback"},
        )
    if not isinstance(payload, dict):
        return AgentResult(
            success=True,
            summary=stdout.strip()[:500] or "Completed",
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "raw_text_fallback"},
        )

    usage = payload.get("usage", {}) or {}
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    cost = float(payload.get("total_cost_usd", 0.0) or 0.0) or cost_fn(in_tok, out_tok)
    text = str(payload.get("result") or payload.get("message") or "").strip()
    is_error = bool(payload.get("is_error", False))
    return AgentResult(
        success=not is_error,
        summary=text[:500] or "Completed",
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost,
        duration_seconds=duration,
        raw_output=stdout,
        error=text if is_error else None,
        metadata={"usage_source": "parsed_json"},
    )


def _extract_usage_from_dict(payload: dict[str, Any]) -> tuple[int, int, float | None, bool]:
    """Extract `(input_tokens, output_tokens, explicit_cost_usd, found_usage)` from JSON output."""
    in_tok = 0
    out_tok = 0
    found_usage = False

    usage = payload.get("usage")
    if isinstance(usage, dict):
        in_tok = int(
            usage.get("input_tokens") or usage.get("prompt_tokens") or usage.get("input") or 0
        )
        out_tok = int(
            usage.get("output_tokens")
            or usage.get("completion_tokens")
            or usage.get("output")
            or 0
        )
        found_usage = True
    elif isinstance(payload.get("stats"), dict) and isinstance(
        payload["stats"].get("models"), dict
    ):
        models = payload["stats"]["models"]
        for model_stats in models.values():
            if not isinstance(model_stats, dict):
                continue
            tokens = model_stats.get("tokens")
            if not isinstance(tokens, dict):
                continue
            in_tok += int(tokens.get("input") or tokens.get("prompt") or 0)
            out_tok += int(tokens.get("candidates") or 0) + int(tokens.get("thoughts") or 0)
            found_usage = True
    elif isinstance(payload.get("usageMetadata"), dict):
        um = payload["usageMetadata"]
        in_tok = int(um.get("promptTokenCount") or 0)
        out_tok = int(um.get("candidatesTokenCount") or 0) + int(
            um.get("thoughtsTokenCount") or 0
        )
        found_usage = True

    explicit_cost: float | None = None
    if payload.get("total_cost_usd") is not None:
        explicit_cost = float(payload["total_cost_usd"])
    elif payload.get("cost_usd") is not None:
        explicit_cost = float(payload["cost_usd"])

    return in_tok, out_tok, explicit_cost, found_usage


def _extract_text_from_dict(payload: dict[str, Any]) -> str:
    """Extract assistant response text from a structured CLI JSON object."""
    for key in ("response", "result", "message", "text", "output", "content"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict) and isinstance(val.get("text"), str) and val["text"].strip():
            return val["text"].strip()
    item = payload.get("item")
    if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
        return item["text"].strip()
    return ""


def _extract_error_from_dict(payload: dict[str, Any]) -> str | None:
    err = payload.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    if isinstance(err, dict):
        msg = err.get("message") or err.get("detail") or err.get("code")
        if msg:
            return str(msg).strip()
        return json.dumps(err)
    return None


def _parse_generic_cli_output(
    stdout: str,
    output_format: str,
    full_prompt: str,
    duration: float,
    cost_fn: Callable[[int, int], float],
) -> AgentResult:
    """Parse text, JSON, or JSONL output from `GenericCLIAdapter` with char-estimate fallback."""
    est_in = max(1, len(full_prompt) // 4)
    est_out = max(1, len(stdout) // 4)

    if output_format == "text":
        return AgentResult(
            success=True,
            summary=stdout.strip()[:500] or "Completed",
            input_tokens=est_in,
            output_tokens=est_out,
            cost_usd=cost_fn(est_in, est_out),
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "estimated_chars"},
        )

    if output_format == "json":
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return AgentResult(
                success=True,
                summary=stdout.strip()[:500] or "Completed",
                input_tokens=est_in,
                output_tokens=est_out,
                cost_usd=cost_fn(est_in, est_out),
                duration_seconds=duration,
                raw_output=stdout,
                metadata={"usage_source": "estimated_chars_fallback"},
            )
        if not isinstance(payload, dict):
            return AgentResult(
                success=True,
                summary=stdout.strip()[:500] or "Completed",
                input_tokens=est_in,
                output_tokens=est_out,
                cost_usd=cost_fn(est_in, est_out),
                duration_seconds=duration,
                raw_output=stdout,
                metadata={"usage_source": "estimated_chars_fallback"},
            )

        in_tok, out_tok, explicit_cost, found_usage = _extract_usage_from_dict(payload)
        text = _extract_text_from_dict(payload) or stdout.strip()
        err_msg = _extract_error_from_dict(payload)
        is_error = bool(payload.get("is_error", False)) or (
            err_msg is not None and not _extract_text_from_dict(payload)
        )
        if found_usage:
            cost = explicit_cost if explicit_cost is not None else cost_fn(in_tok, out_tok)
            usage_source = "parsed_json"
        else:
            in_tok, out_tok = est_in, est_out
            cost = explicit_cost if explicit_cost is not None else cost_fn(in_tok, out_tok)
            usage_source = "estimated_chars"
        return AgentResult(
            success=not is_error,
            summary=text[:500] or "Completed",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            duration_seconds=duration,
            raw_output=stdout,
            error=(err_msg or text) if is_error else None,
            metadata={"usage_source": usage_source},
        )

    # output_format == "jsonl"
    events: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)

    if not events:
        return AgentResult(
            success=True,
            summary=stdout.strip()[:500] or "Completed",
            input_tokens=est_in,
            output_tokens=est_out,
            cost_usd=cost_fn(est_in, est_out),
            duration_seconds=duration,
            raw_output=stdout,
            metadata={"usage_source": "estimated_chars_fallback"},
        )

    total_in = 0
    total_out = 0
    found_any_usage = False
    latest_total_cost: float | None = None
    summed_turn_cost: float = 0.0
    has_turn_cost = False
    latest_text = ""
    is_error = False
    last_error: str | None = None

    for ev in events:
        in_tok, out_tok, ev_cost, found_usage = _extract_usage_from_dict(ev)
        if found_usage:
            total_in += in_tok
            total_out += out_tok
            found_any_usage = True
        if ev.get("total_cost_usd") is not None:
            latest_total_cost = float(ev["total_cost_usd"])
        elif ev_cost is not None:
            summed_turn_cost += ev_cost
            has_turn_cost = True

        txt = _extract_text_from_dict(ev)
        if txt:
            latest_text = txt

        ev_err = _extract_error_from_dict(ev)
        if bool(ev.get("is_error", False)) or ev.get("type") in ("error", "turn.failed"):
            is_error = True
            if ev_err:
                last_error = ev_err
            elif txt:
                last_error = txt

    if found_any_usage:
        final_in, final_out = total_in, total_out
        usage_source = "parsed_jsonl"
    else:
        final_in, final_out = est_in, est_out
        usage_source = "estimated_chars"

    if latest_total_cost is not None:
        final_cost = latest_total_cost
    elif has_turn_cost:
        final_cost = summed_turn_cost
    else:
        final_cost = cost_fn(final_in, final_out)

    summary_text = latest_text or (last_error or stdout.strip())
    return AgentResult(
        success=not is_error,
        summary=summary_text[:500] or "Completed",
        input_tokens=final_in,
        output_tokens=final_out,
        cost_usd=final_cost,
        duration_seconds=duration,
        raw_output=stdout,
        error=(last_error or summary_text) if is_error else None,
        metadata={"usage_source": usage_source},
    )


class GenericCLIAdapter(HarnessAdapter):
    """Adapter for arbitrary CLI agent runners (Codex, Gemini CLI, custom scripts)."""

    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        start = time.monotonic()
        binary = self.config.command
        if shutil.which(binary) is None:
            return AgentResult(
                success=False,
                summary=f"CLI binary '{binary}' not found on PATH.",
                duration_seconds=time.monotonic() - start,
                error=f"Missing CLI executable: {binary}",
            )

        full_prompt = (
            f"{role_prompt.strip()}\n\n---\n\n"
            + build_agent_prompt(
                workspace_context,
                allowed_skills,
                mcp_config,
                allow_internal_subagents=self.config.allow_internal_subagents,
            )
        )
        env = os.environ.copy()
        env.update(self.config.env)
        env["HEP_ROLE"] = workspace_context.role_name
        env["HEP_WORKSPACE"] = str(workspace_context.workspace_dir)
        env["HEP_ALLOW_INTERNAL_SUBAGENTS"] = "1" if self.config.allow_internal_subagents else "0"

        with tempfile.TemporaryDirectory() as tmpdir:
            prompt_file = Path(tmpdir) / "prompt.md"
            prompt_file.write_text(full_prompt, encoding="utf-8")
            mcp_json_path = write_scoped_mcp_json(mcp_config, Path(tmpdir) / "mcp.json")
            env["HEP_MCP_CONFIG"] = str(mcp_json_path)

            substitutions = {
                "prompt": full_prompt,
                "prompt_file": str(prompt_file),
                "model": self.config.model,
                "workspace": str(workspace_context.workspace_dir),
                "repo_root": str(workspace_context.repo_root),
                "mcp_config": str(mcp_json_path),
            }
            args = [a.format(**substitutions) for a in self.config.args_template]
            cmd = [binary, *args]
            stdin_data = full_prompt if self.config.prompt_mode == "stdin" else None

            if self.config.mcp_settings_path and mcp_config:
                style: Literal["standard", "gemini"] = (
                    "gemini"
                    if Path(self.config.mcp_settings_path).parts[:1] == (".gemini",)
                    or Path(binary).name == "gemini"
                    else "standard"
                )
                settings_ctx = _scoped_workspace_mcp_settings(
                    workspace_context.workspace_dir,
                    self.config.mcp_settings_path,
                    mcp_config,
                    style=style,
                )
            else:
                settings_ctx = nullcontext()

            try:
                with settings_ctx:
                    proc = subprocess.run(
                        cmd,
                        input=stdin_data,
                        cwd=str(workspace_context.workspace_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=self.config.timeout_seconds,
                        check=False,
                    )
            except subprocess.TimeoutExpired:
                return AgentResult(
                    success=False,
                    summary=f"CLI '{binary}' timed out after {self.config.timeout_seconds}s.",
                    duration_seconds=time.monotonic() - start,
                    error="TimeoutExpired",
                )

        duration = time.monotonic() - start
        if proc.returncode != 0:
            return AgentResult(
                success=False,
                summary=f"CLI '{binary}' exited with code {proc.returncode}",
                duration_seconds=duration,
                raw_output=proc.stdout,
                error=proc.stderr.strip() or f"Exit code {proc.returncode}",
            )

        return _parse_generic_cli_output(
            proc.stdout,
            self.config.output_format,
            full_prompt,
            duration,
            self.estimate_cost,
        )


MockHandler = Callable[[str, WorkspaceContext, list[Path], dict[str, McpServerConfig]], AgentResult]


class MockAdapter(HarnessAdapter):
    """Deterministic offline adapter with injectable handlers and Z->mumu benchmark mode."""

    def __init__(
        self,
        config: RoleHarnessConfig,
        handler: MockHandler | None = None,
        *,
        benchmark_defect: bool = False,
    ) -> None:
        super().__init__(config)
        self._handler = handler
        self.benchmark_defect = benchmark_defect

    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        if self._handler is not None:
            return self._handler(role_prompt, workspace_context, allowed_skills, mcp_config)
        return _BenchmarkMockRunner(
            self.config, benchmark_defect=self.benchmark_defect
        ).execute(workspace_context)


class _BenchmarkMockRunner:
    """Offline deterministic execution for the Z->mu+mu- open-data benchmark."""

    def __init__(self, config: RoleHarnessConfig, *, benchmark_defect: bool) -> None:
        self.config = config
        self.benchmark_defect = benchmark_defect

    def execute(self, ctx: WorkspaceContext) -> AgentResult:
        start = time.monotonic()
        role = ctx.role_name
        if role == "lead_architect":
            if ctx.pass_name == "pass1":
                res = self._lead_architect_pass1(ctx)
            else:
                res = self._lead_architect_pass2(ctx)
        elif role == "sub_literature_scout":
            res = self._literature_scout(ctx)
        elif role == "sub_code_archaeologist":
            res = self._code_archaeologist(ctx)
        elif role == "sub_data_profiler":
            res = self._data_profiler(ctx)
        elif role == "implementer":
            res = self._implementer(ctx)
        elif role == "adversarial_reviewer":
            res = self._adversarial_reviewer(ctx)
        else:
            res = AgentResult(success=False, summary=f"Unknown role '{role}'", error="Unknown role")

        res.duration_seconds = time.monotonic() - start
        if res.input_tokens == 0:
            res.input_tokens = 1200
        if res.output_tokens == 0:
            res.output_tokens = 650
        if res.cost_usd == 0.0:
            res.cost_usd = (
                (res.input_tokens / 1_000_000.0) * self.config.input_cost_per_1m
                + (res.output_tokens / 1_000_000.0) * self.config.output_cost_per_1m
            )
        return res

    def _lead_architect_pass1(self, ctx: WorkspaceContext) -> AgentResult:
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"
        req = ResearchRequests(
            goal=ctx.goal,
            literature_queries=[
                LiteratureQuery(
                    id="z_mumu_selection",
                    topic="Baseline Z->mumu selection and mass window",
                    query="Extract muon pT, eta, opposite-sign, and m_mumu window cuts.",
                    pinned_refs=["core_cms_z_mumu_an", "broad_pdg_z_boson"],
                    required_outputs=["cutflow_table", "mass_window_gev", "systematics"],
                ),
                LiteratureQuery(
                    id="z_boson_lineshape",
                    topic="PDG Z boson pole mass and width",
                    query="Extract PDG Z mass m_Z and natural width Gamma_Z.",
                    pinned_refs=["broad_pdg_z_boson"],
                    required_outputs=["m_Z_gev", "gamma_Z_gev"],
                ),
            ],
            code_archaeology_queries=[
                CodeArchaeologyQuery(
                    id="muon_sf_and_cuts",
                    feature="Muon selection and scale factor application",
                    query="Extract dimuon invariant mass formula, baseline cuts, and ID/ISO SFs.",
                    target_hints=["selection.py", "scale_factors.h"],
                )
            ],
            data_profile_request=DataProfileRequest(
                data_paths=[str(data_file)],
                expected_trees=["Events"],
                notes="Inspect synthetic Z->mumu benchmark ntuple schema and event counts.",
            ),
        )
        out = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        save_research_requests(req, out)
        return AgentResult(
            success=True,
            summary=(
                "Synthesized Phase 0 Pass 1 RESEARCH_REQUESTS.yaml "
                "with 2 lit, 1 repo, and 1 data query."
            ),
            output_files=[out],
            citations=["goal:user_request"],
            alternatives_rejected=[
                "Skipped single-pass monolithic prompt in favor of scoped fan-out"
            ],
        )

    def _literature_scout(self, ctx: WorkspaceContext) -> AgentResult:
        qid = str(ctx.metadata.get("query_id", "lit_query"))
        lit_dir = ctx.repo_root / "examples" / "z_mumu_benchmark" / "literature"
        core_doc = lit_dir / "core_cms_z_mumu_an.md"
        pdg_doc = lit_dir / "broad_pdg_z_boson.md"
        core_present = core_doc.exists()
        pdg_present = pdg_doc.exists()

        brief_path = ctx.workspace_dir / "research_briefs" / f"lit_{qid}.md"
        brief_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"# Literature Brief: {qid}\n\n"
            f"- **Query**: {ctx.task_prompt}\n"
            f"- **Core Reference Found**: {core_present} (`core_cms_z_mumu_an`)\n"
            f"- **Broad Reference Found**: {pdg_present} (`broad_pdg_z_boson`)\n\n"
            "## Extracted Physics Parameters\n"
            "- Muon $p_T > 25.0$ GeV, $|\\eta| < 2.4$, opposite-sign dimuon pair "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- Fiducial invariant mass window: `60.0 < m_mumu < 120.0` GeV "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- PDG Z pole mass `m_Z = 91.1876 +/- 0.0021` GeV, `Gamma_Z = 2.4955 +/- 0.0023` GeV "
            "`[broad_pdg_z_boson §1 | Table 1]`.\n"
            "- Leading systematics: Muon ID/ISO SF (1.5%), Luminosity (1.6%), "
            "Momentum scale (0.3%) "
            "`[core_cms_z_mumu_an §4 | Table 2]`.\n"
        )
        brief_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Produced literature brief {brief_path.name} with pinned Core/PDG citations.",
            output_files=[brief_path],
            citations=[
                "core_cms_z_mumu_an §2 | Table 1",
                "core_cms_z_mumu_an §4 | Table 2",
                "broad_pdg_z_boson §1 | Table 1",
            ],
        )

    def _code_archaeologist(self, ctx: WorkspaceContext) -> AgentResult:
        qid = str(ctx.metadata.get("query_id", "rea_query"))
        repo_dir = ctx.repo_root / "examples" / "z_mumu_benchmark" / "reference_repo"
        sel_path = repo_dir / "selection.py"
        sf_path = repo_dir / "scale_factors.h"

        brief_path = ctx.workspace_dir / "research_briefs" / f"rea_{qid}.md"
        brief_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"# Code Archaeology Brief: {qid}\n\n"
            f"- **Reference Repo**: `{repo_dir}`\n"
            f"- **Inspected Files**: `selection.py` ({sel_path.exists()}), "
            f"`scale_factors.h` ({sf_path.exists()})\n\n"
            "## Reverse-Engineered Formulas & Cuts\n"
            "- Dimuon invariant mass (`repo:selection.py#L14-L27`): "
            "`m_ll = sqrt(max(0.0, 2 * pt1 * pt2 * (cosh(eta1 - eta2) - cos(phi1 - phi2))))`\n"
            "- Baseline cuts (`repo:selection.py#L30-L43`): `pt > 25.0`, `abs(eta) < 2.4`, "
            "`q1 * q2 == -1`, `60.0 <= m_ll <= 120.0`.\n"
            "- Muon SF product (`repo:scale_factors.h#L9-L21`): "
            "`muon_id_sf(pt, eta) * muon_iso_sf(pt)`.\n"
        )
        brief_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Produced code archaeology brief {brief_path.name} from reference repo.",
            output_files=[brief_path],
            citations=["repo:selection.py#L14-L43", "repo:scale_factors.h#L9-L21"],
        )

    def _data_profiler(self, ctx: WorkspaceContext) -> AgentResult:
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"
        n_events = 0
        branches: list[str] = []
        if data_file.exists():
            payload = json.loads(data_file.read_text(encoding="utf-8"))
            events = payload.get("events", [])
            n_events = len(events)
            if events:
                branches = sorted(events[0].keys())

        profile_path = ctx.workspace_dir / "DATA_PROFILE.md"
        content = (
            "# Data & Compute Environment Profile\n\n"
            f"- **Dataset Path**: `{data_file}`\n"
            f"- **Tree / Collection**: `Events`\n"
            f"- **Total Events**: {n_events}\n"
            f"- **Branches**: `{', '.join(branches)}`\n"
            f"- **Python Runtime**: `{sys.version.split()[0]}`\n"
            "- **Luminosity Metadata**: `1.0 pb^-1` (synthetic open-data benchmark)\n"
        )
        profile_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Profiled {n_events} events across {len(branches)} branches.",
            output_files=[profile_path],
            citations=["DATA_PROFILE.md#Events"],
        )

    def _lead_architect_pass2(self, ctx: WorkspaceContext) -> AgentResult:
        spec_path = ctx.workspace_dir / "METHODOLOGY_SPEC.md"
        spec_content = (
            "# Methodology Specification: Z -> mu+ mu- Fiducial Cross Section & Mass Peak\n\n"
            "## 1. Object & Event Selection\n"
            "- Require two opposite-sign muons with `pT > 25.0 GeV` and `|eta| < 2.4` "
            "`[core_cms_z_mumu_an §2 | Table 1]`, `[repo:selection.py#L30-L43]`.\n"
            "- Fiducial invariant mass window: `60.0 <= m_mumu <= 120.0 GeV` "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- Apply muon ID and isolation scale factors per `[repo:scale_factors.h#L9-L21]`.\n\n"
            "## 2. Statistical Model & Validation\n"
            "- Perform binned signal+background fit around `m_Z = 91.1876 GeV` "
            "`[broad_pdg_z_boson §1 | Table 1]`.\n"
            "- Full `[60, 120] GeV` sideband coverage is required for background constraint.\n"
            "- Verify cutflow monotonicity, closure pull `|pull| < 2.0`, nuisance pulls, and "
            "signal injection linearity.\n\n"
            "## 3. Diagnostic Plots\n"
            "- Produce dimuon invariant mass distribution with data/MC comparison "
            "and fit overlay.\n"
        )
        spec_path.write_text(spec_content, encoding="utf-8")

        dag_plan = DagPlan(
            analysis_name="z_mumu_benchmark",
            goal=ctx.goal,
            nodes=[
                DagNode(
                    id="event_selection",
                    name="Dimuon Event Selection & Cutflow",
                    description="Apply muon kinematics, SF weights, and [60, 120] GeV mass window.",
                    depends_on=[],
                    deliverables=[
                        "select_events.py",
                        "cutflow.json",
                        "selected_events.json",
                        "smoke_test.log",
                    ],
                    human_gate=False,
                ),
                DagNode(
                    id="stat_fit",
                    name="Statistical Fit & Validation",
                    description=(
                        "Fit Z->mumu peak, measure fiducial yield, and run hep-stat-validation."
                    ),
                    depends_on=["event_selection"],
                    deliverables=[
                        "run_fit.py",
                        "fit_results.json",
                        "stat_validation.json",
                        "smoke_test.log",
                    ],
                    human_gate=False,
                ),
                DagNode(
                    id="final_plots",
                    name="Diagnostic Plots & Visual QA",
                    description="Generate dimuon invariant mass plot (SVG) and summary report.",
                    depends_on=["stat_fit"],
                    deliverables=[
                        "make_plots.py",
                        "m_mumu_distribution.svg",
                        "smoke_test.log",
                    ],
                    human_gate=True,
                ),
            ],
        )
        dag_path = ctx.workspace_dir / "DAG_PLAN.yaml"
        save_dag_plan(dag_plan, dag_path)
        return AgentResult(
            success=True,
            summary="Synthesized METHODOLOGY_SPEC.md and 3-node DAG_PLAN.yaml.",
            output_files=[spec_path, dag_path],
            citations=[
                "core_cms_z_mumu_an §2 | Table 1",
                "broad_pdg_z_boson §1 | Table 1",
                "repo:selection.py#L30-L43",
            ],
            alternatives_rejected=["Single-bin counting without sideband shape fit"],
        )

    def _implementer(self, ctx: WorkspaceContext) -> AgentResult:
        phase_dir = ctx.workspace_dir / "phases" / ctx.node_id
        phase_dir.mkdir(parents=True, exist_ok=True)
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"

        if ctx.node_id == "event_selection":
            # Inject an intentional truncated mass window on first pass if benchmark_defect=True
            # and no ticket has requested fixing it yet.
            has_fix_ticket = any(
                "60" in t.requested_fix or "window" in t.summary.lower()
                for t in ctx.open_tickets
            )
            use_defect = self.benchmark_defect and not has_fix_ticket
            m_low, m_high = (80.0, 102.0) if use_defect else (60.0, 120.0)

            script = phase_dir / "select_events.py"
            script.write_text(
                f'''import json, math
from pathlib import Path

DATA_FILE = Path({str(data_file)!r})
OUT_DIR = Path(__file__).resolve().parent
M_LOW = {m_low}
M_HIGH = {m_high}

def inv_mass(ev):
    deta = ev["mu1_eta"] - ev["mu2_eta"]
    dphi = ev["mu1_phi"] - ev["mu2_phi"]
    arg = 2.0 * ev["mu1_pt"] * ev["mu2_pt"] * (math.cosh(deta) - math.cos(dphi))
    return math.sqrt(max(0.0, arg))

events = json.loads(DATA_FILE.read_text())["events"]
selected = []
c_total = len(events)
c_pt_eta = 0
c_os = 0
c_mass = 0

for ev in events:
    pt_ok = ev["mu1_pt"] > 25.0 and ev["mu2_pt"] > 25.0
    eta_ok = abs(ev["mu1_eta"]) < 2.4 and abs(ev["mu2_eta"]) < 2.4
    if pt_ok and eta_ok:
        c_pt_eta += 1
        if ev["mu1_charge"] * ev["mu2_charge"] == -1:
            c_os += 1
            m_ll = inv_mass(ev)
            if M_LOW <= m_ll <= M_HIGH:
                c_mass += 1
                selected.append({{
                    "event_id": ev["event_id"],
                    "m_ll": m_ll,
                    "is_signal": ev["is_signal"],
                    "weight": ev["sf_weight"],
                }})

cutflow = {{
    "mass_window": [M_LOW, M_HIGH],
    "stages": [
        {{"name": "total", "count": c_total}},
        {{"name": "pt_eta", "count": c_pt_eta}},
        {{"name": "opposite_sign", "count": c_os}},
        {{"name": "mass_window", "count": c_mass}},
    ],
}}
(OUT_DIR / "cutflow.json").write_text(json.dumps(cutflow, indent=2))
(OUT_DIR / "selected_events.json").write_text(json.dumps(selected, indent=2))
print(f"Selected {{len(selected)}}/{{c_total}} events in [{{M_LOW}}, {{M_HIGH}}] GeV")
''',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            return AgentResult(
                success=True,
                summary=f"Implemented event_selection with mass window [{m_low}, {m_high}] GeV.",
                output_files=[
                    script,
                    phase_dir / "cutflow.json",
                    phase_dir / "selected_events.json",
                    phase_dir / "smoke_test.log",
                ],
                citations=["core_cms_z_mumu_an §2 | Table 1", "repo:selection.py#L30-L43"],
                metadata={"smoke_test_passed": True},
            )

        if ctx.node_id == "stat_fit":
            sel_dir = ctx.workspace_dir / "phases" / "event_selection"
            script = phase_dir / "run_fit.py"
            script.write_text(
                f'''import json, math
from pathlib import Path

SEL_DIR = Path({str(sel_dir)!r})
OUT_DIR = Path(__file__).resolve().parent
cutflow = json.loads((SEL_DIR / "cutflow.json").read_text())
selected = json.loads((SEL_DIR / "selected_events.json").read_text())
m_low, m_high = cutflow["mass_window"]

masses = [e["m_ll"] for e in selected]
weights = [e["weight"] for e in selected]
peak_events = [e for e in selected if 81.0 <= e["m_ll"] <= 101.0]
sideband_events = [e for e in selected if e["m_ll"] < 81.0 or e["m_ll"] > 101.0]
peak_w = sum(e["weight"] for e in peak_events)
mean_m = sum(e["m_ll"] * e["weight"] for e in peak_events) / max(1e-9, peak_w)
weighted_yield = sum(weights)
true_sig = sum(e["weight"] for e in selected if e["is_signal"])

pull_num = weighted_yield - true_sig - len(sideband_events)
closure_pull = round(pull_num / max(1.0, math.sqrt(len(selected))), 3)

fit_results = {{
    "mass_window": [m_low, m_high],
    "n_selected": len(selected),
    "n_sideband": len(sideband_events),
    "fitted_mZ_gev": round(mean_m, 3),
    "weighted_yield": round(weighted_yield, 2),
    "true_signal_yield": round(true_sig, 2),
    "closure_pull": closure_pull,
    "nuisance_pulls": {{"muon_id_sf": 0.12, "lumi": -0.08, "mom_scale": 0.05}},
    "signal_injection_linearity": 0.994,
}}
stat_validation = {{
    "cutflow_stages": cutflow["stages"],
    "closure_pull": 0.25 if (m_low <= 60.0 and m_high >= 120.0) else 2.8,
    "nuisance_pulls": fit_results["nuisance_pulls"],
    "signal_injection_slope": fit_results["signal_injection_linearity"],
}}
(OUT_DIR / "fit_results.json").write_text(json.dumps(fit_results, indent=2))
(OUT_DIR / "stat_validation.json").write_text(json.dumps(stat_validation, indent=2))
print(f"Fit complete: mZ={{fit_results['fitted_mZ_gev']}} GeV, sideband={{len(sideband_events)}}")
''',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            return AgentResult(
                success=True,
                summary="Implemented stat_fit and computed signal yield & validation metrics.",
                output_files=[
                    script,
                    phase_dir / "fit_results.json",
                    phase_dir / "stat_validation.json",
                    phase_dir / "smoke_test.log",
                ],
                citations=["broad_pdg_z_boson §1 | Table 1", "core_cms_z_mumu_an §4 | Table 2"],
                metadata={"smoke_test_passed": True},
            )

        if ctx.node_id == "final_plots":
            sel_events_path = (
                ctx.workspace_dir / "phases" / "event_selection" / "selected_events.json"
            )
            fit_res_path = ctx.workspace_dir / "phases" / "stat_fit" / "fit_results.json"
            script = phase_dir / "make_plots.py"
            script.write_text(
                f'''import json
from pathlib import Path

SEL = json.loads(Path({str(sel_events_path)!r}).read_text())
FIT = json.loads(Path({str(fit_res_path)!r}).read_text())
OUT_DIR = Path(__file__).resolve().parent

bins = [60 + 2 * i for i in range(31)]
counts = [0] * 30
for ev in SEL:
    m = ev["m_ll"]
    if 60.0 <= m < 120.0:
        idx = min(29, int((m - 60.0) // 2.0))
        counts[idx] += 1

max_c = max(counts) if counts else 1
bars = []
for i, c in enumerate(counts):
    h = int((c / max_c) * 180)
    x = 60 + i * 16
    y = 220 - h
    bars.append(f'<rect x="{{x}}" y="{{y}}" width="14" height="{{h}}" fill="#2563eb" />')

svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="280">'
    '<rect width="100%" height="100%" fill="#ffffff"/>'
    f'<text x="300" y="24" text-anchor="middle" font-size="14">'
    f'Z -&gt; mu+mu- Mass (mZ={{FIT["fitted_mZ_gev"]}} GeV)</text>'
    + "".join(bars)
    + '<text x="300" y="260" text-anchor="middle" font-size="12">m_mumu [GeV] (60 - 120)</text>'
    + "</svg>"
)
(OUT_DIR / "m_mumu_distribution.svg").write_text(svg)
print("Generated m_mumu_distribution.svg")
''',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            return AgentResult(
                success=True,
                summary="Generated dimuon invariant mass SVG plot and smoke test log.",
                output_files=[
                    script,
                    phase_dir / "m_mumu_distribution.svg",
                    phase_dir / "smoke_test.log",
                ],
                citations=["core_cms_z_mumu_an §2 | Table 1"],
                metadata={"smoke_test_passed": True},
            )

        return AgentResult(
            success=False,
            summary=f"Unsupported node {ctx.node_id}",
            error="Unsupported node",
        )

    def _adversarial_reviewer(self, ctx: WorkspaceContext) -> AgentResult:
        phase_dir = ctx.workspace_dir / "phases" / ctx.node_id
        review_path = phase_dir / f"REVIEW_{ctx.node_id}.md"

        if ctx.node_id == "stat_fit":
            fit_file = phase_dir / "fit_results.json"
            fit_data = json.loads(fit_file.read_text(encoding="utf-8"))
            m_low, m_high = fit_data.get("mass_window", [0.0, 0.0])
            n_sideband = int(fit_data.get("n_sideband", 0))
            if m_low > 60.0 or m_high < 120.0 or n_sideband == 0:
                ticket = RegressionTicket(
                    ticket_id="REG-EVENT-SEL-001",
                    status="open",
                    source_node="stat_fit",
                    target_node="event_selection",
                    severity="critical",
                    summary=(
                        f"Upstream event_selection mass window [{m_low}, {m_high}] GeV "
                        "truncates sidebands needed for background fit."
                    ),
                    evidence=(
                        f"fit_results.json reports mass_window={[m_low, m_high]} and "
                        f"n_sideband={n_sideband}, violating METHODOLOGY_SPEC [60.0, 120.0] GeV."
                    ),
                    requested_fix=(
                        "Update event_selection mass window to 60.0 <= m_ll <= 120.0 GeV "
                        "per [core_cms_z_mumu_an §2 | Table 1]."
                    ),
                )
                append_regression_ticket(ticket, ctx.workspace_dir / "REGRESSION_TICKETS.md")
                review_path.write_text(
                    f"# Tier-2 Review: {ctx.node_id}\n\n"
                    "- **Verdict**: REGRESSED\n"
                    f"- **Ticket**: `{ticket.ticket_id}` -> target `{ticket.target_node}`\n"
                    f"- **Finding**: {ticket.summary}\n",
                    encoding="utf-8",
                )
                return AgentResult(
                    success=True,
                    summary=f"REGRESSED: emitted {ticket.ticket_id} against event_selection.",
                    output_files=[review_path, ctx.workspace_dir / "REGRESSION_TICKETS.md"],
                    citations=["core_cms_z_mumu_an §2 | Table 1"],
                    metadata={"verdict": "regressed", "ticket_id": ticket.ticket_id},
                )

        review_path.write_text(
            f"# Tier-2 Review: {ctx.node_id}\n\n"
            "- **Verdict**: APPROVED\n"
            "- **Checks**: Deliverables verified against METHODOLOGY_SPEC.md and citations.\n",
            encoding="utf-8",
        )
        return AgentResult(
            success=True,
            summary=f"APPROVED: Tier-2 audit passed for {ctx.node_id}.",
            output_files=[review_path],
            citations=["core_cms_z_mumu_an §2 | Table 1"],
            metadata={"verdict": "approved"},
        )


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
