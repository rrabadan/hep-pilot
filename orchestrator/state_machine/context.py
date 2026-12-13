"""RunContext: the shared state and services of one orchestrator run.

Collaborators (role runner, Planning, node runner, ...) receive this object and read what they
need from it, so their dependencies are declared in one place instead of implied through `self`.
"""

from __future__ import annotations

import glob
import hashlib
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter import MockHandler
from orchestrator.mcp_client import McpToolClient
from orchestrator.paths import (
    BLINDED_PATH_PLACEHOLDER,
    is_remote_uri,
    local_dataset_bounds,
    normalize_remote_uri,
    remote_uri_prefixes,
    resolve_local_target,
)
from orchestrator.schemas import (
    DagPlan,
    HarnessesConfig,
    McpServersConfig,
    ThresholdsConfig,
)
from orchestrator.state_machine.provenance import (
    GitProvenanceManager,
    probe_cli_version,
    resolve_harness_versions,
)
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
    DecisionLogger,
    ProvenanceLogger,
    TranscriptLogger,
)


def truncate_inline(text: str, limit: int = 160) -> str:
    """First non-empty line of `text`, whitespace-collapsed and cut to `limit` characters."""
    first = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped:
            first = " ".join(stripped.split())
            break
    if not first:
        return ""
    if len(first) <= limit:
        return first
    return first[: limit - 3] + "..."


def dedupe_existing_paths(paths: list[Path]) -> list[Path]:
    """Existing paths only, first occurrence kept, order preserved."""
    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        if path.exists() and path not in seen:
            seen.add(path)
            result.append(path)
    return result


class RunContext:
    """Configuration, loggers and mutable run state (cost, data targets) shared by a run."""

    def __init__(
        self,
        *,
        repo_root: Path,
        workspace_dir: Path,
        harnesses_config: HarnessesConfig,
        thresholds_config: ThresholdsConfig,
        mcp_config: McpServersConfig,
        mode: str = "autonomous",
        override_adapter: str | None = None,
        mock_handlers: dict[str, MockHandler] | None = None,
        mcp_client: McpToolClient | None = None,
        benchmark_defect: bool = False,
        command_str: str = "hep-pilot run",
        progress_callback: Callable[[str], None] | None = None,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
    ) -> None:
        self.repo_root = repo_root
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.harnesses_config = harnesses_config
        self.thresholds_config = thresholds_config
        self.mcp_config = mcp_config
        self.mode = mode
        self.override_adapter = override_adapter
        self.mock_handlers = mock_handlers or {}
        self.mcp_client = mcp_client
        self.benchmark_defect = benchmark_defect
        self.command_str = command_str

        self._harness_versions: dict[str, str] | None = None
        self.decision_logger = DecisionLogger(self.workspace_dir)
        self.provenance = GitProvenanceManager(
            self.workspace_dir,
            ProvenanceLogger(self.workspace_dir),
            max_full_hash_bytes=max_full_hash_bytes,
            repo_root=self.repo_root,
            harness_versions=self.harness_versions,
        )
        self.transcript_logger = TranscriptLogger(self.workspace_dir)

        self.data_paths: list[str | Path] = []
        self.blinded_data_paths: list[str | Path] = []
        self.blinded_views: list[str | Path] = []
        self.approved_gates: set[str] = set()
        self._progress_callback = progress_callback
        self._progress_lock = threading.Lock()
        self._cost_lock = threading.Lock()
        self._total_cost_usd = 0.0

    # -- version metadata -------------------------------------------------------------------
    def harness_versions(self) -> dict[str, str]:
        """Cached map of `{cli_command: version_string}` for active non-mock harnesses."""
        if self._harness_versions is None:
            self._harness_versions = resolve_harness_versions(
                self.harnesses_config, self.override_adapter
            )
        return dict(self._harness_versions)

    def harness_version_for(self, adapter_name: str, command: str) -> str:
        """Return cached version string for a turn's adapter/command."""
        if adapter_name == "mock":
            return "mock"
        versions = self.harness_versions()
        if command not in versions:
            if self._harness_versions is None:
                self._harness_versions = {}
            self._harness_versions[command] = probe_cli_version(command)
            return self._harness_versions[command]
        return versions[command]

    # -- progress ---------------------------------------------------------------------------
    def emit_progress(self, message: str) -> None:
        if self._progress_callback is None:
            return
        stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
        line = f"[{stamp}] {message}"
        with self._progress_lock:
            try:
                self._progress_callback(line)
            except Exception:
                # Progress output is optional (e.g. BrokenPipeError on closed stderr).
                self._progress_callback = None

    # -- cost budget ------------------------------------------------------------------------
    @property
    def total_cost(self) -> float:
        with self._cost_lock:
            return self._total_cost_usd

    def add_cost(self, usd: float) -> float:
        """Add one turn's cost and return the running total."""
        with self._cost_lock:
            self._total_cost_usd += usd
            return self._total_cost_usd

    def check_budget(self) -> None:
        limit = self.thresholds_config.guardrails.max_total_cost_usd
        total = self.total_cost
        if total > limit:
            raise RuntimeError(f"Guardrail exceeded: total cost ${total:.4f} > limit ${limit:.4f}")

    # -- data targets & blinding (hashed into provenance) -------------------------------------
    @property
    def blinding_active(self) -> bool:
        """True iff at least one blinded dataset target is registered."""
        return bool(self.blinded_data_paths)

    def provenance_data_paths(self, *, include_blinded: bool = False) -> list[str | Path]:
        """Return registered dataset targets, optionally including blinded paths."""
        if include_blinded:
            return [*self.data_paths, *self.blinded_data_paths]
        return list(self.data_paths)

    def data_dirs(self, *, include_blinded: bool = False) -> list[Path]:
        """Local folders holding the registered data targets (for agents' readable dirs)."""
        dirs: list[Path] = []
        for target in self.provenance_data_paths(include_blinded=include_blinded):
            bounds = local_dataset_bounds(target, self.repo_root)
            if bounds is not None and bounds[1].is_dir() and bounds[1] not in dirs:
                dirs.append(bounds[1])
        return dirs

    def register_data_target(
        self, raw: str, *, blinded: bool = False, blinded_view: bool = False
    ) -> None:
        cleaned = raw.strip()
        if not cleaned or cleaned == BLINDED_PATH_PLACEHOLDER:
            return
        if is_remote_uri(cleaned):
            target: str | Path = cleaned
        elif glob.has_magic(cleaned):
            target = cleaned if Path(cleaned).is_absolute() else str(self.repo_root / cleaned)
        else:
            p = Path(cleaned)
            target = p if p.is_absolute() else (self.repo_root / p)

        if blinded:
            if target not in self.blinded_data_paths:
                self.blinded_data_paths.append(target)
                self.provenance.invalidate_data_cache()
            return

        if target not in self.data_paths:
            self.data_paths.append(target)
            self.provenance.invalidate_data_cache()
        if blinded_view and target not in self.blinded_views:
            self.blinded_views.append(target)

    def is_blinded_path(self, raw: str) -> bool:
        """True if `raw` matches the blinded placeholder or any registered blinded target."""
        cleaned = raw.strip()
        if not cleaned:
            return False
        if cleaned == BLINDED_PATH_PLACEHOLDER:
            return True
        if is_remote_uri(cleaned):
            cand_prefixes = set(remote_uri_prefixes(cleaned))
            for b in self.blinded_data_paths:
                if is_remote_uri(b):
                    norm_b = normalize_remote_uri(str(b))
                    if norm_b and norm_b in cand_prefixes:
                        return True
            return False
        cand = resolve_local_target(cleaned, self.repo_root)
        if cand is None:
            return False
        for b in self.blinded_data_paths:
            b_path = resolve_local_target(b, self.repo_root)
            if b_path is None:
                continue
            if cand == b_path or cand.is_relative_to(b_path) or b_path.is_relative_to(cand):
                return True
        return False

    def blinded_digests(self) -> list[str]:
        """Return deduplicated SHA-256 hex digests of resolved local paths & remote URIs."""
        digests: list[str] = []
        for b in self.blinded_data_paths:
            if is_remote_uri(b):
                target_str = normalize_remote_uri(str(b))
            else:
                resolved = resolve_local_target(b, self.repo_root)
                target_str = str(resolved) if resolved is not None else None
            if not target_str:
                continue
            digest = hashlib.sha256(target_str.encode("utf-8")).hexdigest()
            if digest not in digests:
                digests.append(digest)
        return digests

    def is_unblinded(self, plan: DagPlan) -> bool:
        """True iff any node with `requires_unblinded_data` has started (`phases/<id>/` exists)."""
        return any(
            (self.workspace_dir / "phases" / n.id).exists()
            for n in plan.nodes
            if n.requires_unblinded_data
        )
