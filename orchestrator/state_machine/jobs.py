"""Async long-job backends (`JobBackend`, `LocalJobBackend`) and `JobHandler`."""

from __future__ import annotations

import glob
import json
import math
import os
import signal
import subprocess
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

    def poll(self, handle: JobHandle, workspace: Path, node_id: str) -> JobPollResult:
        """Return current job state without invoking any LLM."""
        ...

    def fetch_logs(
        self, handle: JobHandle, workspace: Path, node_id: str, max_chars: int = 4000
    ) -> str:
        """Return bounded log tail for collect or retry diagnostics."""
        ...

    def cancel(self, handle: JobHandle, workspace: Path, node_id: str) -> bool:
        """Best-effort cancellation; return False if safety check refused signaling."""
        ...


def _phase_dir(workspace: Path, node_id: str) -> Path:
    return (workspace / "phases" / node_id).resolve()


def _resolve_phase_path(workspace: Path, node_id: str, raw: str) -> Path | None:
    """Resolve `raw` inside `workspace/phases/<node_id>/`, rejecting escapes or abs paths."""
    cleaned = raw.strip()
    if not cleaned or Path(cleaned).is_absolute():
        return None
    pdir = _phase_dir(workspace, node_id)
    resolved = (workspace / cleaned).resolve()
    if resolved == pdir or not resolved.is_relative_to(pdir):
        return None
    return resolved


def _is_valid_phase_glob(node_id: str, pattern: str) -> bool:
    """True iff `pattern` is empty or a safe relative glob inside `phases/<node_id>/`."""
    pat = pattern.strip()
    if not pat:
        return True
    p = Path(pat)
    if p.is_absolute() or ".." in p.parts:
        return False
    return pat.startswith(f"phases/{node_id}/")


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


def _is_hep_run_wrapper(pid: int, exit_path: Path) -> bool:
    """True iff `pid` is the `hep-run --detach` POSIX wrapper holding `exit_path`."""
    expected_exit = str(exit_path)
    if sys.platform.startswith("linux"):
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
        args = [seg.decode("utf-8", errors="replace") for seg in raw.split(b"\x00") if seg]
        return bool(args) and Path(args[0]).name == "sh" and expected_exit in args

    proc = subprocess.run(
        ["ps", "-o", "args=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    out = proc.stdout.strip()
    parts = out.split()
    return bool(parts) and Path(parts[0]).name == "sh" and expected_exit in out


def _expand_log_globs(workspace: Path, node_id: str, patterns: list[str]) -> list[Path]:
    pdir = _phase_dir(workspace, node_id)
    files: list[Path] = []
    seen: set[Path] = set()
    for raw in patterns:
        pat = raw.strip()
        if not pat:
            continue
        p_pat = Path(pat)
        if p_pat.is_absolute() or ".." in p_pat.parts:
            continue
        for match in sorted(glob.glob(str(workspace / pat), recursive=True)):
            p = Path(match).resolve()
            if p.is_file() and p.is_relative_to(pdir) and p not in seen:
                seen.add(p)
                files.append(p)
    return files


class LocalJobBackend:
    """Detached local process backend launched via `hep-run --detach`."""

    def poll(self, handle: JobHandle, workspace: Path, node_id: str) -> JobPollResult:
        exit_path = _resolve_phase_path(workspace, node_id, handle.event_log)
        if exit_path is None:
            return JobPollResult(
                state="failed",
                summary=f"Invalid event_log outside phases/{node_id}: {handle.event_log!r}",
            )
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

    def fetch_logs(
        self, handle: JobHandle, workspace: Path, node_id: str, max_chars: int = 4000
    ) -> str:
        files = _expand_log_globs(workspace, node_id, [handle.stderr_glob, handle.stdout_glob])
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

    def cancel(self, handle: JobHandle, workspace: Path, node_id: str) -> bool:
        exit_path = _resolve_phase_path(workspace, node_id, handle.event_log)
        if exit_path is None:
            return False
        if exit_path.is_file():
            return True
        try:
            pid = int(handle.job_id)
        except ValueError:
            return False
        if pid <= 0 or pid == os.getpgrp():
            return False
        try:
            if os.getpgid(pid) != pid:
                return False
        except OSError:
            return False
        if not _is_hep_run_wrapper(pid, exit_path):
            return False
        for sig, wait_secs in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 0.2)):
            try:
                os.killpg(pid, sig)
            except OSError:
                return True
            deadline = time.monotonic() + wait_secs
            while time.monotonic() < deadline:
                if exit_path.is_file() or not _pid_is_alive(pid):
                    return True
                time.sleep(0.05)
        return not _pid_is_alive(pid)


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
    ) -> dict[str, object] | None:
        """Return matching `run_detached` record from `phases/<node>/commands.jsonl`, or None."""
        log_path = self.ctx.workspace_dir / "phases" / node_id / "commands.jsonl"
        if not log_path.is_file():
            return None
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
            return rec
        return None

    def _trusted_handle(
        self,
        node_id: str,
        yaml_handle: JobHandle,
        rec: dict[str, object],
    ) -> JobHandle | None:
        """Build authoritative `JobHandle` taking paths only from the `commands.jsonl` record."""
        backend = str(rec.get("backend") or "local").strip()
        job_id = str(rec.get("job_id") or "").strip()
        event_log = str(rec.get("event_log") or "").strip()
        stdout_glob = str(rec.get("stdout_glob") or "").strip()
        stderr_glob = str(rec.get("stderr_glob") or "").strip()
        if not job_id or _resolve_phase_path(self.ctx.workspace_dir, node_id, event_log) is None:
            return None
        if not (_is_valid_phase_glob(node_id, stdout_glob) and _is_valid_phase_glob(
            node_id, stderr_glob
        )):
            return None
        return JobHandle(
            backend=backend,
            job_id=job_id,
            event_log=event_log,
            stdout_glob=stdout_glob,
            stderr_glob=stderr_glob,
            poll_interval_seconds=yaml_handle.poll_interval_seconds,
            max_wait_hours=yaml_handle.max_wait_hours,
            collect=yaml_handle.collect,
            submitted_at=yaml_handle.submitted_at,
        )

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
            yaml_handle = load_job_handle(handle_path)
        except Exception as exc:
            self.ctx.emit_progress(f"[{node_id}] ignoring invalid JOB_HANDLE.yaml: {exc}")
            return None
        if self.is_consumed(node_id, yaml_handle.job_id):
            return None
        rec = self.verify_handle_provenance(
            node_id, yaml_handle, attempt_started_at=attempt_started_at
        )
        handle = self._trusted_handle(node_id, yaml_handle, rec) if rec is not None else None
        if handle is None:
            self.ctx.emit_progress(
                f"[{node_id}] rejecting unverified JOB_HANDLE.yaml (no matching "
                f"commands.jsonl record for backend={yaml_handle.backend!r}, "
                f"job_id={yaml_handle.job_id!r})"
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
            yaml_handle = load_job_handle(handle_path)
        except Exception as exc:
            return None, JobPollResult("failed", f"Invalid JOB_HANDLE.yaml: {exc}"), False
        rec = self.verify_handle_provenance(node_id, yaml_handle)
        handle = self._trusted_handle(node_id, yaml_handle, rec) if rec is not None else None
        if handle is None:
            return (
                None,
                JobPollResult(
                    "failed",
                    f"Unverified JOB_HANDLE.yaml for job_id={yaml_handle.job_id!r}",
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

        res = backend.poll(handle, self.ctx.workspace_dir, node_id)
        if res.state == "running":
            submitted = _parse_iso_epoch(handle.submitted_at)
            if submitted is None:
                try:
                    submitted = handle_path.stat().st_mtime
                except OSError:
                    submitted = time.time()
            if (time.time() - submitted) >= handle.max_wait_hours * 3600.0:
                if not backend.cancel(handle, self.ctx.workspace_dir, node_id):
                    self.ctx.emit_progress(
                        f"[{node_id}] refused cancel() on timeout for pid={handle.job_id!r} "
                        "(not a verified hep-run wrapper)"
                    )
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

    def fetch_logs(self, node_id: str, handle: JobHandle, max_chars: int = 4000) -> str:
        backend = self._backends.get(handle.backend)
        if backend is None:
            return "(unknown backend)"
        return backend.fetch_logs(handle, self.ctx.workspace_dir, node_id, max_chars=max_chars)

    def cancel_node(self, node_id: str) -> None:
        """Cancel a running job iff `JOB_HANDLE.yaml` passes provenance and wrapper checks."""
        handle_path = self.ctx.workspace_dir / "phases" / node_id / "JOB_HANDLE.yaml"
        if not handle_path.is_file():
            return
        try:
            yaml_handle = load_job_handle(handle_path)
        except Exception:
            return
        rec = self.verify_handle_provenance(node_id, yaml_handle)
        handle = self._trusted_handle(node_id, yaml_handle, rec) if rec is not None else None
        if handle is None:
            self.ctx.emit_progress(
                f"[{node_id}] refusing cancel() for unverified JOB_HANDLE.yaml "
                f"(job_id={yaml_handle.job_id!r})"
            )
            return
        backend = self._backends.get(handle.backend)
        if backend is not None and not backend.cancel(handle, self.ctx.workspace_dir, node_id):
            self.ctx.emit_progress(
                f"[{node_id}] refusing cancel() for pid={handle.job_id!r} "
                "(not a verified hep-run wrapper)"
            )
