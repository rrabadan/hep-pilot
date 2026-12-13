"""Git provenance manager and default workspace .gitignore."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from orchestrator.environment import ENV_GIT_EXCLUDES, lock_hash_for
from orchestrator.schemas import (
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


class GitProvenanceManager:
    """Manages per-analysis git repository commits and provenance.jsonl records."""

    def __init__(
        self,
        workspace_dir: Path,
        logger: ProvenanceLogger,
        *,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.logger = logger
        self.max_full_hash_bytes = max_full_hash_bytes
        self._cached_data_key: tuple[str, ...] | None = None
        self._cached_data_hashes: dict[str, str] = {}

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
            command=command,
            status=status,
        )
        self.logger.log(entry)
        return commit_sha
