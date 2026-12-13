"""Async long-job backends (`JobBackend`, `LocalJobBackend`) and `JobHandler`."""

from __future__ import annotations

import glob
import json
import math
import os
import signal
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from orchestrator.decision_gate import _parse_iso_epoch
from orchestrator.schemas import JobHandle, load_job_handle
from orchestrator.state_machine.context import RunContext

_TERMINAL_JOB_VERDICTS = frozenset({"job_succeeded", "job_failed", "job_timed_out"})


@dataclass(frozen=True)
class JobPollResult:
    """Result of polling an async job once."""

    state: Literal["running", "succeeded", "failed"]
    summary: str = ""
    exit_code: int | None = None


class JobBackend(Protocol):
    """Interface for deterministic async-job backends (`local`, and later `htcondor`/`slurm`)."""

    def poll(self, handle: JobHandle, workspace: Path) -> JobPollResult:
        """Return current job state without invoking any LLM."""
        ...

    def fetch_logs(self, handle: JobHandle, workspace: Path, max_chars: int = 4000) -> str:
        """Return bounded log tail for collect or retry diagnostics."""
        ...

    def cancel(self, handle: JobHandle, workspace: Path) -> None:
        """Best-effort cancellation on regression, timeout, or guardrail failure."""
        ...


def _resolve_workspace_path(workspace: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (workspace / p).resolve()


def _pid_is_alive(pid: int) -> bool:
    """True iff `pid` exists and is not a reaped-awaiting Linux zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if sys.platform.startswith("linux"):
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen != -1:
                state_char = text[rparen + 2 : rparen + 3]
                if state_char == "Z":
                    return False
        except OSError:
            return False
    return True


def _expand_log_globs(workspace: Path, patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in patterns:
        pat = raw.strip()
        if not pat:
            continue
        full_pat = pat if Path(pat).is_absolute() else str(workspace / pat)
        for match in sorted(glob.glob(full_pat, recursive=True)):
            p = Path(match).resolve()
            if p.is_file() and p not in seen:
                seen.add(p)
                files.append(p)
    return files


class LocalJobBackend:
    """Detached local process backend launched via `hep-run --detach`."""

    def poll(self, handle: JobHandle, workspace: Path) -> JobPollResult:
        exit_path = _resolve_workspace_path(workspace, handle.event_log)
        if exit_path.is_file():
            return self._read_exit_file(exit_path, handle.event_log)

        try:
            pid = int(handle.job_id)
        except ValueError:
            return JobPollResult(
                state="failed", summary=f"Invalid local job_id {handle.job_id!r}"
            )
        if pid <= 0:
            return JobPollResult(
                state="failed", summary=f"Invalid local job_id {handle.job_id!r}"
            )

        if _pid_is_alive(pid):
            return JobPollResult(state="running", summary=f"Local pid {pid} still running")
        if exit_path.is_file():
            return self._read_exit_file(exit_path, handle.event_log)
        return JobPollResult(
            state="failed",
            summary=f"Local pid {pid} exited without writing exit file {handle.event_log}",
        )

    def _read_exit_file(self, exit_path: Path, display_path: str) -> JobPollResult:
        try:
            code = int(exit_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError) as exc:
            return JobPollResult(
                state="failed",
                summary=f"Malformed exit code file {display_path}: {exc}",
            )
        if code == 0:
            return JobPollResult(
                state="succeeded",
                summary="Detached job completed with exit_code=0",
                exit_code=0,
            )
        return JobPollResult(
            state="failed",
            summary=f"Detached job failed with exit_code={code}",
            exit_code=code,
        )

    def fetch_logs(self, handle: JobHandle, workspace: Path, max_chars: int = 4000) -> str:
        files = _expand_log_globs(workspace, [handle.stderr_glob, handle.stdout_glob])
        if not files:
            return "(no job logs found)"
        chunks: list[str] = []
        remaining = max_chars
        for path in files:
            if remaining <= 0:
                break
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            try:
                label = str(path.relative_to(workspace.resolve()))
            except ValueError:
                label = str(path)
            if len(text) > remaining:
                text = "...(truncated)\n" + text[-remaining:]
            chunks.append(f"--- {label} ---\n{text.rstrip()}")
            remaining -= len(text)
        return "\n".join(chunks) if chunks else "(job logs empty)"

    def cancel(self, handle: JobHandle, workspace: Path) -> None:
        exit_path = _resolve_workspace_path(workspace, handle.event_log)
        if exit_path.is_file():
            return
        try:
            pid = int(handle.job_id)
        except ValueError:
            return
        if pid <= 0 or pid == os.getpgrp():
            return
        try:
            if os.getpgid(pid) != pid:
                return
        except OSError:
            return
        for sig, wait_secs in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 0.2)):
            try:
                os.killpg(pid, sig)
            except OSError:
                return
            deadline = time.monotonic() + wait_secs
            while time.monotonic() < deadline:
                if exit_path.is_file() or not _pid_is_alive(pid):
                    return
                time.sleep(0.05)


class JobHandler:
    """Validates `JOB_HANDLE.yaml` provenance, tracks consumed jobs, and polls backends."""

    def __init__(
        self,
        ctx: RunContext,
        backends: dict[str, JobBackend] | None = None,
    ) -> None:
        self.ctx = ctx
        self._backends: dict[str, JobBackend] = backends or {"local": LocalJobBackend()}

    def _scan_decision_log(self, node_id: str) -> tuple[set[str], int]:
        """Return `(consumed_job_ids, jobs_used_since_last_reset)` from `DECISION_LOG.jsonl`."""
        log_path = self.ctx.workspace_dir / "DECISION_LOG.jsonl"
        if not log_path.is_file():
            return set(), 0
        consumed: set[str] = set()
        jobs_in_cycle = 0
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rec_node = rec.get("node_id")
            verdict = str(rec.get("tier2_verdict") or "")
            if rec_node == node_id and verdict in _TERMINAL_JOB_VERDICTS:
                raw_cites = rec.get("citations") or []
                if isinstance(raw_cites, list):
                    for cid in raw_cites:
                        if cid:
                            consumed.add(str(cid))
                jobs_in_cycle += 1
            elif (
                (rec_node == node_id and verdict == "approved")
                or verdict.startswith(f"regressed->{node_id} ")
                or verdict.startswith(f"in_place->{node_id} ")
            ):
                jobs_in_cycle = 0
        return consumed, jobs_in_cycle

    def is_consumed(self, node_id: str, job_id: str) -> bool:
        consumed, _ = self._scan_decision_log(node_id)
        return job_id in consumed

    def jobs_used(self, node_id: str) -> int:
        _, count = self._scan_decision_log(node_id)
        return count

    def verify_handle_provenance(
        self,
        node_id: str,
        handle: JobHandle,
        *,
        attempt_started_at: float | None = None,
    ) -> bool:
        """True iff `handle` matches a `run_detached` record in `phases/<node>/commands.jsonl`."""
        log_path = self.ctx.workspace_dir / "phases" / node_id / "commands.jsonl"
        if not log_path.is_file():
            return False
        cutoff = math.floor(attempt_started_at) if attempt_started_at is not None else None
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or rec.get("kind") != "run_detached":
                continue
            if bool(rec.get("blinding_violation", False)):
                continue
            if str(rec.get("backend", "local")) != handle.backend:
                continue
            if str(rec.get("job_id", "")) != handle.job_id:
                continue
            if cutoff is not None:
                ts = _parse_iso_epoch(rec.get("timestamp"))
                if ts is None or ts < cutoff:
                    continue
            return True
        return False

    def find_pending_handle(
        self, node_id: str, *, attempt_started_at: float
    ) -> JobHandle | None:
        """Return a fresh, unconsumed, provenance-verified `JobHandle`, or None."""
        handle_path = self.ctx.workspace_dir / "phases" / node_id / "JOB_HANDLE.yaml"
        if not handle_path.is_file():
            return None
        try:
            if handle_path.stat().st_mtime < attempt_started_at:
                return None
            handle = load_job_handle(handle_path)
        except Exception as exc:
            self.ctx.emit_progress(f"[{node_id}] ignoring invalid JOB_HANDLE.yaml: {exc}")
            return None
        if self.is_consumed(node_id, handle.job_id):
            return None
        if not self.verify_handle_provenance(
            node_id, handle, attempt_started_at=attempt_started_at
        ):
            self.ctx.emit_progress(
                f"[{node_id}] rejecting unverified JOB_HANDLE.yaml (no matching "
                f"commands.jsonl record for backend={handle.backend!r}, job_id={handle.job_id!r})"
            )
            return None
        if handle.backend not in self._backends:
            self.ctx.emit_progress(
                f"[{node_id}] rejecting JOB_HANDLE.yaml with unknown backend {handle.backend!r}"
            )
            return None
        return handle

    def poll_node(self, node_id: str) -> tuple[JobHandle | None, JobPollResult, bool]:
        """Poll an `AWAITING_JOB` node. Returns `(handle, result, timed_out)`."""
        handle_path = self.ctx.workspace_dir / "phases" / node_id / "JOB_HANDLE.yaml"
        if not handle_path.is_file():
            return None, JobPollResult("failed", "Missing JOB_HANDLE.yaml"), False
        try:
            handle = load_job_handle(handle_path)
        except Exception as exc:
            return None, JobPollResult("failed", f"Invalid JOB_HANDLE.yaml: {exc}"), False
        if not self.verify_handle_provenance(node_id, handle):
            return (
                None,
                JobPollResult(
                    "failed",
                    f"Unverified JOB_HANDLE.yaml for job_id={handle.job_id!r}",
                ),
                False,
            )
        backend = self._backends.get(handle.backend)
        if backend is None:
            return (
                None,
                JobPollResult("failed", f"Unknown job backend {handle.backend!r}"),
                False,
            )

        res = backend.poll(handle, self.ctx.workspace_dir)
        if res.state == "running":
            submitted = _parse_iso_epoch(handle.submitted_at)
            if submitted is None:
                try:
                    submitted = handle_path.stat().st_mtime
                except OSError:
                    submitted = time.time()
            if (time.time() - submitted) >= handle.max_wait_hours * 3600.0:
                backend.cancel(handle, self.ctx.workspace_dir)
                return (
                    handle,
                    JobPollResult(
                        state="failed",
                        summary=f"Job {handle.job_id} timed out after {handle.max_wait_hours:g}h",
                    ),
                    True,
                )
        return handle, res, False

    def record_completion(
        self,
        node_id: str,
        handle: JobHandle,
        *,
        exit_code: int | None,
        timed_out: bool,
    ) -> None:
        """Append `run_detached_done` to `phases/<node>/commands.jsonl` for Tier-1 accounting."""
        log_path = self.ctx.workspace_dir / "phases" / node_id / "commands.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": "run_detached_done",
            "node_id": node_id,
            "backend": handle.backend,
            "job_id": handle.job_id,
            "exit_code": exit_code,
            "timed_out": timed_out,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def fetch_logs(self, handle: JobHandle, max_chars: int = 4000) -> str:
        backend = self._backends.get(handle.backend)
        if backend is None:
            return "(unknown backend)"
        return backend.fetch_logs(handle, self.ctx.workspace_dir, max_chars=max_chars)

    def cancel_node(self, node_id: str) -> None:
        """Cancel a running job iff `JOB_HANDLE.yaml` passes `commands.jsonl` provenance check."""
        handle_path = self.ctx.workspace_dir / "phases" / node_id / "JOB_HANDLE.yaml"
        if not handle_path.is_file():
            return
        try:
            handle = load_job_handle(handle_path)
        except Exception:
            return
        if not self.verify_handle_provenance(node_id, handle):
            self.ctx.emit_progress(
                f"[{node_id}] refusing cancel() for unverified JOB_HANDLE.yaml "
                f"(job_id={handle.job_id!r})"
            )
            return
        backend = self._backends.get(handle.backend)
        if backend is not None:
            backend.cancel(handle, self.ctx.workspace_dir)
