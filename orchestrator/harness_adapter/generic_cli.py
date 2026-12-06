"""Generic CLI runner adapter (Codex, Gemini CLI, custom scripts)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal

from orchestrator.harness_adapter.base import (
    AgentResult,
    HarnessAdapter,
    WorkspaceContext,
    build_agent_prompt,
)
from orchestrator.harness_adapter.output_parsers import (
    _coerce_subprocess_text,
    _parse_generic_cli_output,
)
from orchestrator.mcp_client import write_scoped_mcp_json
from orchestrator.schemas import McpServerConfig

_SETTINGS_LOCKS_GUARD = threading.Lock()
_SETTINGS_LOCKS: dict[Path, threading.Lock] = {}


def _get_settings_lock(path: Path) -> threading.Lock:
    with _SETTINGS_LOCKS_GUARD:
        lock = _SETTINGS_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _SETTINGS_LOCKS[path] = lock
        return lock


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
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.config.timeout_seconds,
                        check=False,
                    )
            except subprocess.TimeoutExpired as exc:
                return AgentResult(
                    success=False,
                    summary=f"CLI '{binary}' timed out after {self.config.timeout_seconds}s.",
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
            return AgentResult(
                success=False,
                summary=f"CLI '{binary}' exited with code {proc.returncode}",
                duration_seconds=duration,
                raw_output=stdout_text,
                raw_stderr=stderr_text,
                error=stderr_text.strip() or f"Exit code {proc.returncode}",
                metadata={"returncode": proc.returncode},
            )

        res = _parse_generic_cli_output(
            stdout_text,
            self.config.output_format,
            full_prompt,
            duration,
            self.estimate_cost,
        )
        res.raw_stderr = stderr_text
        res.metadata.setdefault("returncode", proc.returncode)
        return res
