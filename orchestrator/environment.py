"""Per-analysis runtime environment (workspace root), managed with pixi or uv.

The environment lives inside the workspace git repo (manifest + lock are committed; the
materialized `.pixi/` / `.venv/` directories are not), so each analysis is a self-contained,
reproducible project. Only the orchestrator creates it; agents evolve it through `hep-env`.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from orchestrator.schemas import EnvironmentSpec

# Materialized environment directories that must never be committed.
ENV_GIT_EXCLUDES = ("/.pixi/", "/.venv/")

_PIXI_PLATFORMS = {
    ("Linux", "x86_64"): "linux-64",
    ("Linux", "aarch64"): "linux-aarch64",
    ("Darwin", "x86_64"): "osx-64",
    ("Darwin", "arm64"): "osx-arm64",
}


class WorkspaceEnvironmentError(RuntimeError):
    """Raised when the analysis environment cannot be created or used."""


@dataclass(frozen=True)
class _Backend:
    manifest: str
    lock: str
    binary: str


_BACKENDS: dict[str, _Backend] = {
    "pixi": _Backend(manifest="pixi.toml", lock="pixi.lock", binary="pixi"),
    "uv": _Backend(manifest="pyproject.toml", lock="uv.lock", binary="uv"),
}


def detect_manager(workspace_dir: Path) -> str | None:
    """Return the manager whose manifest exists in the workspace root, if any."""
    for name, backend in _BACKENDS.items():
        if (workspace_dir / backend.manifest).is_file():
            return name
    return None


def resolve_manager(
    workspace_dir: Path, spec: EnvironmentSpec, *, is_mock: bool = False
) -> Literal["pixi", "uv", "none"]:
    """Resolve `auto` -> existing manifest -> `none` (mock) -> `pixi` -> `uv`."""
    if spec.manager != "auto":
        return spec.manager
    existing = detect_manager(workspace_dir)
    if existing in ("pixi", "uv"):
        return existing  # type: ignore[return-value]
    if is_mock:
        return "none"
    if shutil.which("pixi") is not None:
        return "pixi"
    if shutil.which("uv") is not None:
        return "uv"
    raise WorkspaceEnvironmentError(
        "environment.manager='auto' but neither 'pixi' nor 'uv' is on PATH. "
        "Install pixi or uv, or set `environment.manager: none` explicitly."
    )


def lock_hash_for(workspace_dir: Path) -> str | None:
    """SHA-256 of the environment lock file, or None if the workspace has no locked env."""
    manager = detect_manager(workspace_dir)
    if manager is None:
        return None
    lock = workspace_dir / _BACKENDS[manager].lock
    if not lock.is_file():
        return None
    try:
        return hashlib.sha256(lock.read_bytes()).hexdigest()
    except OSError:
        return None


def _quote(items: list[str]) -> str:
    return ", ".join('"' + i.replace('"', '\\"') + '"' for i in items)


def _split_requirement(req: str) -> tuple[str, str]:
    """Split `numpy>=1.26` into (`numpy`, `>=1.26`); a bare name maps to `*`."""
    for i, ch in enumerate(req):
        if ch in "<>=!~ ":
            return req[:i].strip(), req[i:].strip() or "*"
    return req.strip(), "*"


class EnvironmentManager:
    """Creates, locks, and describes the workspace root."""

    def __init__(
        self, workspace_dir: Path, spec: EnvironmentSpec, *, is_mock: bool = False
    ) -> None:
        self.workspace_dir = workspace_dir
        self.spec = spec
        self._is_mock = is_mock
        self._resolved: Literal["pixi", "uv", "none"] | None = None

    @property
    def resolved_manager(self) -> Literal["pixi", "uv", "none"]:
        if self._resolved is None:
            self._resolved = resolve_manager(
                self.workspace_dir, self.spec, is_mock=self._is_mock
            )
        return self._resolved

    @property
    def enabled(self) -> bool:
        return self.resolved_manager != "none"

    @property
    def backend(self) -> _Backend:
        return _BACKENDS[self.resolved_manager]

    @property
    def manifest_path(self) -> Path:
        return self.workspace_dir / self.backend.manifest

    def render_manifest(self) -> str:
        """Initial manifest text derived from the spec (only written if none exists)."""
        name = self.workspace_dir.resolve().name or "analysis"
        if self.resolved_manager == "pixi":
            plat = _PIXI_PLATFORMS.get((platform.system(), platform.machine()), "linux-64")
            lines = [
                "[workspace]",
                f'name = "{name}"',
                f"channels = [{_quote(self.spec.channels)}]",
                f'platforms = ["{plat}"]',
                "",
                "[dependencies]",
            ]
            for dep in self.spec.dependencies:
                pkg, ver = _split_requirement(dep)
                lines.append(f'{pkg} = "{ver}"')
            if self.spec.pypi_dependencies:
                lines += ["", "[pypi-dependencies]"]
                for dep in self.spec.pypi_dependencies:
                    pkg, ver = _split_requirement(dep)
                    if pkg.endswith("]") and "[" in pkg:  # `uproot[xrootd]>=5` has extras
                        pkg, extras = pkg[:-1].split("[", 1)
                        extra_list = ", ".join(f'"{e.strip()}"' for e in extras.split(","))
                        lines.append(f'{pkg} = {{ version = "{ver}", extras = [{extra_list}] }}')
                    else:
                        lines.append(f'{pkg} = "{ver}"')
            return "\n".join(lines) + "\n"

        python_req = ">=3.12"
        non_python: list[str] = []
        for dep in self.spec.dependencies:
            pkg, ver = _split_requirement(dep)
            if pkg.lower() == "python":
                if ver != "*":
                    python_req = ver
            else:
                non_python.append(dep)
        if non_python:
            raise WorkspaceEnvironmentError(
                f"environment.manager='uv' does not support conda/system dependencies "
                f"{non_python}; move Python packages to `pypi_dependencies` or set "
                "`environment.manager: pixi`."
            )

        deps = [*self.spec.pypi_dependencies]
        lines = [
            "[project]",
            f'name = "{name.lower().replace(" ", "-")}-env"',
            'version = "0.0.0"',
            f'requires-python = "{python_req}"',
            f"dependencies = [{_quote(deps)}]",
            "",
            "[tool.uv]",
            "package = false",
        ]
        return "\n".join(lines) + "\n"

    def check_tool(self) -> None:
        """Raise `WorkspaceEnvironmentError` if the configured manager is not installed."""
        binary = self.backend.binary
        if shutil.which(binary) is None:
            raise WorkspaceEnvironmentError(
                f"environment.manager='{self.resolved_manager}' but '{binary}' is not on PATH."
            )

    def bootstrap(self, *, timeout_seconds: int = 1800) -> str | None:
        """Create the manifest if absent, then install/lock. Returns the lock hash.

        An existing manifest is never overwritten, so a resumed analysis keeps any
        packages agents added earlier.
        """
        if not self.enabled:
            return None
        self.check_tool()
        binary = self.backend.binary
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            self.manifest_path.write_text(self.render_manifest(), encoding="utf-8")

        if self.resolved_manager == "pixi":
            cmd = [binary, "install", "--manifest-path", str(self.manifest_path)]
            cwd = self.workspace_dir
        else:
            cmd = [binary, "sync", "--project", str(self.workspace_dir)]
            cwd = self.workspace_dir
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise WorkspaceEnvironmentError(
                f"Environment install timed out after {timeout_seconds}s."
            ) from exc
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
            raise WorkspaceEnvironmentError(
                f"`{' '.join(cmd)}` failed ({proc.returncode}):\n{tail}"
            )
        return lock_hash_for(self.workspace_dir)


def run_prefix(workspace_dir: Path) -> list[str]:
    """Command prefix that executes a command inside the workspace environment.

    Returns `[]` when the workspace has no environment (commands then run as-is).
    The lock is enforced (`--locked`), so manifest edits must go through `hep-env`.
    """
    manager = detect_manager(workspace_dir)
    if manager == "pixi":
        return [
            "pixi",
            "run",
            "--manifest-path",
            str(workspace_dir / "pixi.toml"),
            "--locked",
            "--no-progress",
        ]
    if manager == "uv":
        return ["uv", "run", "--project", str(workspace_dir), "--locked"]
    return []


def add_command(workspace_dir: Path, packages: list[str], *, pypi: bool = False) -> list[str]:
    """Command that adds packages to the workspace environment and updates its lock."""
    manager = detect_manager(workspace_dir)
    if manager == "pixi":
        cmd = ["pixi", "add", "--manifest-path", str(workspace_dir / "pixi.toml")]
        if pypi:
            cmd.append("--pypi")
        return [*cmd, *packages]
    if manager == "uv":
        return ["uv", "add", "--project", str(workspace_dir), *packages]
    raise WorkspaceEnvironmentError(
        "This workspace has no environment (set `environment.manager`)."
    )
