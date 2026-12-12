"""`hep-run` / `hep-env`: the implementer's sanctioned execution path inside the workspace.

`hep-run <cmd...>` runs a command in the analysis environment (at the workspace root) with a
timeout, inside the node's phase directory, and appends an audit record to
`phases/<node>/commands.jsonl`. `hep-env add <pkg...>` evolves the environment (updating its
lock file). Context comes from variables the orchestrator sets for each agent turn:
`HEP_WORKSPACE`, `HEP_NODE_ID`, `HEP_ROLE`, `HEP_MAX_COMMAND_SECONDS`.

This is an audit and convenience layer, not a sandbox: commands run as the invoking user.
"""

from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import click

from orchestrator.environment import (
    WorkspaceEnvironmentError,
    add_command,
    detect_manager,
    lock_hash_for,
    run_prefix,
)

DEFAULT_MAX_COMMAND_SECONDS = 1800
EXIT_TIMEOUT = 124


def _workspace() -> Path:
    raw = os.environ.get("HEP_WORKSPACE")
    return Path(raw).resolve() if raw else Path.cwd().resolve()


def _node_id() -> str:
    return os.environ.get("HEP_NODE_ID", "").strip()


def _phase_dir(workspace: Path, node_id: str) -> Path:
    """Working directory for commands: the node's phase dir (inside the workspace)."""
    if not node_id or _is_planning_id(node_id):
        return workspace
    target = (workspace / "phases" / node_id).resolve()
    if workspace != target and workspace not in target.parents:
        raise click.UsageError(f"Node id '{node_id}' resolves outside the workspace.")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _is_planning_id(node_id: str) -> bool:
    """Planning turns (`planning`, `planning_data_profile`, ...) run at the workspace level."""
    return node_id == "planning" or node_id.startswith("planning_")


def _log_path(workspace: Path, node_id: str) -> Path:
    if node_id and not _is_planning_id(node_id):
        return workspace / "phases" / node_id / "commands.jsonl"
    return workspace / "logs" / "commands.jsonl"  # /logs/ is git-excluded


def _append_log(workspace: Path, node_id: str, record: dict[str, object]) -> None:
    try:
        path = _log_path(workspace, node_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:  # auditing must never mask the command's own result
        click.echo(f"hep-run: could not write command log: {exc}", err=True)


def _run_env(workspace: Path) -> dict[str, str] | None:
    """Prepend `<workspace>/src` to `PYTHONPATH` when that directory exists."""
    src_dir = workspace / "src"
    if not src_dir.is_dir():
        return None
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "").strip()
    src_str = str(src_dir.resolve())
    if existing:
        parts = existing.split(os.pathsep)
        if src_str not in parts:
            env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = src_str
    return env


def _has_blinding_violation(command: Sequence[str], cwd: Path) -> bool:
    """True if `HEP_BLINDED_DIGESTS` is set and any command arg resolves to a blinded target."""
    raw_digests = os.environ.get("HEP_BLINDED_DIGESTS", "").strip()
    if not raw_digests:
        return False
    blinded = {d for d in raw_digests.split(os.pathsep) if d}
    if not blinded:
        return False

    tokens: list[str] = []
    for arg in command:
        tokens.append(arg)
        if any(ch.isspace() for ch in arg):
            try:
                tokens.extend(shlex.split(arg))
            except ValueError:
                tokens.extend(arg.split())

    candidates: list[str] = []
    for tok in tokens:
        candidates.append(tok)
        if "=" in tok:
            candidates.append(tok.split("=", 1)[1])

    for cand in candidates:
        cleaned = cand.strip().strip("\"'")
        if not cleaned:
            continue
        p = Path(cleaned).expanduser()
        if not p.is_absolute():
            p = cwd / p
        to_hash: list[Path] = []
        if glob.has_magic(cleaned):
            literal = list(itertools.takewhile(lambda part: not glob.has_magic(part), p.parts))
            if literal:
                to_hash.append(Path(*literal).resolve())
        elif p.exists() or p.is_symlink():
            to_hash.append(p.resolve())
        for resolved in to_hash:
            for check_path in (resolved, *resolved.parents):
                digest = hashlib.sha256(str(check_path).encode("utf-8")).hexdigest()
                if digest in blinded:
                    return True
    return False


def _execute(
    argv: list[str],
    *,
    workspace: Path,
    cwd: Path,
    node_id: str,
    kind: str,
    timeout: int,
    display: list[str],
) -> int:
    start = time.monotonic()
    timed_out = False
    if kind == "run" and _has_blinding_violation(display, cwd):
        click.echo(
            "hep-run: refusing command — an argument resolves to a blinded dataset.",
            err=True,
        )
        try:
            rel_cwd = str(cwd.relative_to(workspace)) or "."
        except ValueError:
            rel_cwd = str(cwd)
        _append_log(
            workspace,
            node_id,
            {
                "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
                "kind": kind,
                "node_id": node_id or None,
                "role": os.environ.get("HEP_ROLE") or None,
                "argv": display,
                "cwd": rel_cwd,
                "exit_code": 2,
                "timed_out": False,
                "blinding_violation": True,
                "timeout_seconds": timeout,
                "duration_seconds": 0.0,
                "env_manager": detect_manager(workspace),
                "env_lock_hash": lock_hash_for(workspace),
            },
        )
        return 2
    sub_env = _run_env(workspace) if kind == "run" else None
    try:
        proc = subprocess.Popen(argv, cwd=str(cwd), env=sub_env, start_new_session=True)
    except OSError as exc:
        click.echo(f"hep-run: cannot start {argv[0]!r}: {exc}", err=True)
        return 127
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
        click.echo(f"hep-run: command timed out after {timeout}s and was killed.", err=True)
        code = EXIT_TIMEOUT
    if code < 0:  # killed by signal -> shell convention
        code = 128 - code
    try:
        rel_cwd = str(cwd.relative_to(workspace)) or "."
    except ValueError:
        rel_cwd = str(cwd)
    _append_log(
        workspace,
        node_id,
        {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": kind,
            "node_id": node_id or None,
            "role": os.environ.get("HEP_ROLE") or None,
            "argv": display,
            "cwd": rel_cwd,
            "exit_code": code,
            "timed_out": timed_out,
            "timeout_seconds": timeout,
            "duration_seconds": round(time.monotonic() - start, 3),
            "env_manager": detect_manager(workspace),
            "env_lock_hash": lock_hash_for(workspace),
        },
    )
    return code


def _timeout(override: int | None) -> int:
    if override is not None:
        return override
    raw = os.environ.get("HEP_MAX_COMMAND_SECONDS", "")
    return int(raw) if raw.isdigit() and int(raw) > 0 else DEFAULT_MAX_COMMAND_SECONDS


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_interspersed_args": False},
)
@click.option(
    "--timeout",
    type=click.IntRange(min=1),
    default=None,
    help="Seconds before the command is killed (default: HEP_MAX_COMMAND_SECONDS).",
)
@click.argument("command", nargs=-1, type=click.UNPROCESSED, required=True)
def run_main(timeout: int | None, command: tuple[str, ...]) -> None:
    """Run COMMAND in the analysis environment, in this node's phase directory.

    No shell is involved; use `hep-run bash -c "..."` for pipes or `&&`.
    """
    workspace = _workspace()
    node_id = _node_id()
    cwd = _phase_dir(workspace, node_id)
    argv = [*run_prefix(workspace), *command]
    code = _execute(
        argv,
        workspace=workspace,
        cwd=cwd,
        node_id=node_id,
        kind="run",
        timeout=_timeout(timeout),
        display=list(command),
    )
    sys.exit(code)


@click.group()
def env_main() -> None:
    """Inspect or evolve the analysis environment (`<workspace>/env/`)."""


@env_main.command("add")
@click.option("--pypi", is_flag=True, help="Add as PyPI dependencies (pixi only).")
@click.argument("packages", nargs=-1, required=True)
def env_add(pypi: bool, packages: tuple[str, ...]) -> None:
    """Add PACKAGES to the environment and update its lock file."""
    workspace = _workspace()
    node_id = _node_id()
    try:
        argv = add_command(workspace, list(packages), pypi=pypi)
    except WorkspaceEnvironmentError as exc:
        raise click.ClickException(str(exc)) from exc
    code = _execute(
        argv,
        workspace=workspace,
        cwd=_phase_dir(workspace, node_id),
        node_id=node_id,
        kind="env-add",
        timeout=_timeout(None),
        display=["hep-env", "add", *(["--pypi"] if pypi else []), *packages],
    )
    sys.exit(code)


@env_main.command("info")
def env_info() -> None:
    """Print the environment manager and lock hash."""
    workspace = _workspace()
    click.echo(
        json.dumps(
            {
                "workspace": str(workspace),
                "manager": detect_manager(workspace),
                "env_lock_hash": lock_hash_for(workspace),
            },
            indent=2,
        )
    )
