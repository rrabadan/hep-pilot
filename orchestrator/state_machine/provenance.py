"""Git provenance manager and default workspace .gitignore."""

from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from orchestrator.environment import ENV_GIT_EXCLUDES, lock_hash_for
from orchestrator.schemas import (
    HarnessesConfig,
    ProvenanceEntry,
)
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
    ProvenanceLogger,
    hash_paths,
)

DEFAULT_WORKSPACE_GITIGNORE = "\n".join(
    [
        "# HEP binary datasets & serialization formats",
        "*.root",
        "*.parquet",
        "*.h5",
        "*.hdf5",
        "*.pkl",
        "*.pickle",
        "*.npz",
        "*.npy",
        "*.feather",
        "*.arrow",
        "*.hepmc",
        "*.lhe",
        "",
        "# Orchestrator transient/runtime state",
        "/.invalidated/",
        "/logs/",
        "phases/*/job_*.log",
        "phases/*/job_*.exit.tmp",
        ".gemini/settings.json",
        "",
        "# Materialized analysis environment (manifest + lock at the root are tracked)",
        "/.pixi/",
        "/.venv/",
        "",
        "# Python caches",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        "",
    ]
)


def resolve_orchestrator_version(repo_root: Path | None = None) -> str:
    """Return `<40-char-sha>` (with `-dirty` if modified), package version, or `'unknown'`."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head.returncode == 0 and head.stdout.strip():
            sha = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if status.returncode == 0 and status.stdout.strip():
                return f"{sha}-dirty"
            return sha
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        return importlib.metadata.version("hep-pilot")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def probe_cli_version(command: str, *, timeout_seconds: float = 5.0) -> str:
    """Return the first non-empty line of `<command> --version`, or `'unknown'`."""
    if not command or shutil.which(command) is None:
        return "unknown"
    try:
        proc = subprocess.run(
            [command, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    for stream in (proc.stdout, proc.stderr):
        for line in (stream or "").splitlines():
            cleaned = line.strip()
            if cleaned:
                return cleaned
    return "unknown"


def resolve_harness_versions(
    harnesses_config: HarnessesConfig, override_adapter: str | None = None
) -> dict[str, str]:
    """Probe `--version` once per unique non-mock CLI command configured across roles."""
    if override_adapter == "mock":
        return {}
    commands = sorted(
        {
            role_cfg.command
            for role_cfg in harnesses_config.roles.values()
            if (override_adapter or role_cfg.adapter) != "mock" and role_cfg.command
        }
    )
    return {cmd: probe_cli_version(cmd) for cmd in commands}


class GitProvenanceManager:
    """Manages per-analysis git repository commits and provenance.jsonl records."""

    def __init__(
        self,
        workspace_dir: Path,
        logger: ProvenanceLogger,
        *,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
        repo_root: Path | None = None,
        harness_versions: Mapping[str, str] | Callable[[], dict[str, str]] | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.logger = logger
        self.max_full_hash_bytes = max_full_hash_bytes
        self._repo_root = repo_root
        self._harness_versions_src = harness_versions
        self._orchestrator_version: str | None = None
        self._cached_data_key: tuple[str, ...] | None = None
        self._cached_data_hashes: dict[str, str] = {}

    def _get_orchestrator_version(self) -> str:
        if self._orchestrator_version is None:
            self._orchestrator_version = resolve_orchestrator_version(self._repo_root)
        return self._orchestrator_version

    def _get_harness_versions(self) -> dict[str, str]:
        if callable(self._harness_versions_src):
            return dict(self._harness_versions_src())
        if self._harness_versions_src is not None:
            return dict(self._harness_versions_src)
        return {}

    def has_head(self) -> bool:
        """True iff the workspace git repository already has an initial HEAD commit."""
        if not (self.workspace_dir / ".git").exists():
            return False
        head = subprocess.run(
            ["git", "-C", str(self.workspace_dir), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return head.returncode == 0

    def commit_init(
        self,
        *,
        artifact_paths: list[Path],
        data_paths: Sequence[str | Path] | None,
        command: str,
    ) -> str | None:
        """Create an idempotent baseline `init` commit when HEAD does not yet exist."""
        self.ensure_repo()
        if self.has_head():
            return None
        return self.commit_phase(
            node_id="init",
            message="init: workspace manifest and environment",
            artifact_paths=artifact_paths,
            data_paths=data_paths,
            command=command,
            status="initialized",
        )

    def invalidate_data_cache(self) -> None:
        """Clear cached dataset provenance fingerprints."""
        self._cached_data_key = None
        self._cached_data_hashes = {}

    def ensure_repo(self) -> None:
        if not (self.workspace_dir / ".git").exists():
            subprocess.run(
                ["git", "init", str(self.workspace_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
        gitignore = self.workspace_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(DEFAULT_WORKSPACE_GITIGNORE, encoding="utf-8")
        # Keep raw agent transcripts (may echo secrets) out of provenance commits.
        exclude = self.workspace_dir / ".git" / "info" / "exclude"
        try:
            exclude.parent.mkdir(parents=True, exist_ok=True)
            existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
            present = set(existing.splitlines())
            excludes = (
                "/logs/",
                "phases/*/job_*.log",
                "phases/*/job_*.exit.tmp",
                *ENV_GIT_EXCLUDES,
            )
            missing = [p for p in excludes if p not in present]
            if missing:
                with exclude.open("a", encoding="utf-8") as fh:
                    if existing and not existing.endswith("\n"):
                        fh.write("\n")
                    fh.write("\n".join(missing) + "\n")
        except OSError:
            pass

    def commit_phase(
        self,
        *,
        node_id: str,
        message: str,
        artifact_paths: list[Path],
        data_paths: Sequence[str | Path] | None,
        command: str,
        status: str,
        exclude_phase_ids: Sequence[str] = (),
    ) -> str:
        self.ensure_repo()
        add_cmd = ["git", "-C", str(self.workspace_dir), "add", "-A"]
        if exclude_phase_ids:
            add_cmd.extend(["--", ".", *(f":(exclude)phases/{pid}" for pid in exclude_phase_ids)])
        subprocess.run(add_cmd, capture_output=True, text=True, check=True)
        diff = subprocess.run(
            ["git", "-C", str(self.workspace_dir), "diff", "--cached", "--quiet"],
            capture_output=True,
            check=False,
        )
        if diff.returncode != 0:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.workspace_dir),
                    "-c",
                    "user.name=hep-pilot",
                    "-c",
                    "user.email=hep-pilot@local",
                    "commit",
                    "-m",
                    message,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        head = subprocess.run(
            ["git", "-C", str(self.workspace_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        commit_sha = head.stdout.strip() if head.returncode == 0 else "uncommitted"

        resolved_data = list(data_paths or [])
        # Cheap stat-only signature (no content reads) so changed/created data is re-hashed.
        cache_key = tuple(
            f"{k}={v}"
            for k, v in sorted(
                hash_paths(resolved_data, max_full_hash_bytes=0, record_missing=True).items()
            )
        )
        if self._cached_data_key != cache_key:
            self._cached_data_hashes = hash_paths(
                resolved_data,
                max_full_hash_bytes=self.max_full_hash_bytes,
                record_missing=True,
            )
            self._cached_data_key = cache_key

        entry = ProvenanceEntry(
            node_id=node_id,
            git_commit=commit_sha,
            data_hashes=dict(self._cached_data_hashes),
            artifact_hashes=hash_paths(
                artifact_paths,
                base_dir=self.workspace_dir,
                max_full_hash_bytes=self.max_full_hash_bytes,
            ),
            env_lock_hash=lock_hash_for(self.workspace_dir),
            orchestrator_version=self._get_orchestrator_version(),
            harness_versions=self._get_harness_versions(),
            command=command,
            status=status,
        )
        self.logger.log(entry)
        return commit_sha
