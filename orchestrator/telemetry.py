"""Scientific decision, provenance, transcript loggers, and dataset fingerprinting."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orchestrator.paths import is_remote_uri as is_remote_uri
from orchestrator.schemas import DecisionLogEntry, ProvenanceEntry, append_jsonl


class DecisionLogger:
    """Append-only writer for `workspace/DECISION_LOG.jsonl`."""

    def __init__(self, workspace_dir: Path) -> None:
        self.path = workspace_dir / "DECISION_LOG.jsonl"

    def log(self, entry: DecisionLogEntry) -> None:
        append_jsonl(entry, self.path)


class ProvenanceLogger:
    """Append-only writer for `workspace/provenance.jsonl`."""

    def __init__(self, workspace_dir: Path) -> None:
        self.path = workspace_dir / "provenance.jsonl"

    def log(self, entry: ProvenanceEntry) -> None:
        append_jsonl(entry, self.path)


def _sanitize_filename_token(value: str) -> str:
    """Normalize an identifier into a filesystem-safe filename token."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "unknown"


class TranscriptLogger:
    """Thread-safe per-turn agent transcript writer under `workspace/logs/`."""

    def __init__(self, workspace_dir: Path) -> None:
        self.logs_dir = workspace_dir / "logs"
        self._lock = threading.Lock()
        self._seq = 0

    def write_turn(
        self,
        *,
        node_id: str,
        role_name: str,
        adapter_name: str,
        model: str,
        harness_version: str = "",
        success: bool,
        summary: str,
        raw_output: str = "",
        raw_stderr: str = "",
        error: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        duration_seconds: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persist a structured transcript for one agent turn and return its log path."""
        safe_node = _sanitize_filename_token(node_id)
        safe_role = _sanitize_filename_token(role_name)
        meta_json = json.dumps(metadata or {}, sort_keys=True, default=str)

        with self._lock:
            now = datetime.now(UTC)
            stamp = now.strftime("%Y%m%dT%H%M%SZ")
            iso_ts = now.isoformat()
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            while True:
                self._seq += 1
                path = self.logs_dir / f"{stamp}_{self._seq:04d}_{safe_node}_{safe_role}.log"
                if not path.exists():
                    break

            sections = [
                "=== HEP-PILOT AGENT TRANSCRIPT ===",
                f"timestamp: {iso_ts}",
                f"node_id: {node_id}",
                f"role: {role_name}",
                f"adapter: {adapter_name}",
                f"model: {model}",
                f"harness_version: {harness_version or 'unknown'}",
                f"success: {str(success).lower()}",
                f"duration_seconds: {duration_seconds:.3f}",
                f"input_tokens: {input_tokens}",
                f"output_tokens: {output_tokens}",
                f"cost_usd: {cost_usd:.6f}",
                f"error: {error or ''}",
                f"metadata: {meta_json}",
                "",
                "--- SUMMARY ---",
                summary.rstrip("\n") if summary else "(none)",
                "",
                "--- STDOUT ---",
                raw_output.rstrip("\n") if raw_output else "(empty)",
                "",
                "--- STDERR ---",
                raw_stderr.rstrip("\n") if raw_stderr else "(empty)",
                "",
            ]
            path.write_text("\n".join(sections), encoding="utf-8")
            return path


DEFAULT_MAX_FULL_HASH_BYTES: int = 64 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_file(path: Path, *, max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES) -> str:
    """Return SHA-256 for small files or fast `stat` fingerprint above `max_full_hash_bytes`."""
    try:
        st = path.stat()
        if st.st_size <= max_full_hash_bytes:
            return sha256_file(path)
    except OSError:
        return "unreadable"
    return f"stat:size={st.st_size}:mtime_ns={st.st_mtime_ns}"


def _fingerprint_file_set(entries: list[tuple[str, os.stat_result]], prefix: str) -> str:
    """Summarize a sorted collection of `(relative_path, stat_result)` entries deterministically."""
    h = hashlib.sha256()
    total_bytes = 0
    for rel, st in sorted(entries, key=lambda item: item[0]):
        total_bytes += st.st_size
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return f"{prefix}:files={len(entries)}:total_bytes={total_bytes}:manifest={h.hexdigest()[:16]}"


def hash_paths(
    paths: Sequence[str | Path],
    base_dir: Path | None = None,
    *,
    max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
    record_missing: bool = False,
) -> dict[str, str]:
    """Compute fingerprints for files, directories, glob patterns, and remote URIs."""
    hashes: dict[str, str] = {}
    for raw in paths:
        if isinstance(raw, str) and is_remote_uri(raw):
            key = raw.strip()
            scheme = key.split("://", 1)[0].lower()
            hashes[key] = f"uri:{scheme}"
            continue

        if isinstance(raw, str) and glob.has_magic(raw):
            matched: list[tuple[str, os.stat_result]] = []
            for m in sorted(glob.glob(raw, recursive=True)):
                mp = Path(m)
                if mp.is_file():
                    try:
                        matched.append((m, mp.stat()))
                    except OSError:
                        continue
            hashes[raw] = _fingerprint_file_set(matched, "glob") if matched else "glob:empty"
            continue

        p = Path(raw)
        key = str(p.relative_to(base_dir)) if base_dir and p.is_relative_to(base_dir) else str(p)
        if p.is_file():
            hashes[key] = fingerprint_file(p, max_full_hash_bytes=max_full_hash_bytes)
        elif p.is_dir():
            entries: list[tuple[str, os.stat_result]] = []
            for root, dirs, files in os.walk(p):
                dirs.sort()
                files.sort()
                root_path = Path(root)
                for fname in files:
                    fpath = root_path / fname
                    if not fpath.is_file():
                        continue
                    try:
                        st = fpath.stat()
                    except OSError:
                        continue
                    entries.append((fpath.relative_to(p).as_posix(), st))
            hashes[key] = _fingerprint_file_set(entries, "dir")
        elif record_missing:
            hashes[key] = "missing"
    return hashes
