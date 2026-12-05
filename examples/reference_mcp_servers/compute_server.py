"""Compute MCP server for ntuple inspection, smoke tests, and local/batch job execution."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server import MCPServer


@dataclass
class _JobRecord:
    job_id: str
    command: list[str]
    workdir: Path
    log_path: Path
    process: subprocess.Popen[str]


class ComputeBackend:
    """Local execution & ntuple inspection backend supporting `--read-only` mode."""

    def __init__(
        self,
        data_root: Path,
        *,
        read_only: bool = False,
        logs_dir: Path | None = None,
    ) -> None:
        self.data_root = data_root.resolve()
        self.read_only = read_only
        self.logs_dir = (logs_dir or (self.data_root / ".compute_logs")).resolve()
        self._jobs: dict[str, _JobRecord] = {}

    def _require_writable(self, tool_name: str) -> None:
        if self.read_only:
            raise PermissionError(
                f"Tool '{tool_name}' is disabled in --read-only compute-mcp mode."
            )

    def inspect_ntuple(self, file_path: str) -> dict[str, Any]:
        target = Path(file_path)
        if not target.is_absolute():
            target = (self.data_root / file_path).resolve()
        else:
            target = target.resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Dataset file not found: {target}")

        suffix = target.suffix.lower()
        if suffix == ".json":
            payload = json.loads(target.read_text(encoding="utf-8"))
            events = payload.get("events", payload if isinstance(payload, list) else [])
            branches = (
                {k: type(v).__name__ for k, v in events[0].items()} if events else {}
            )
            return {
                "path": str(target),
                "format": "json",
                "tree": payload.get("tree", "Events") if isinstance(payload, dict) else "Events",
                "event_count": len(events),
                "branches": branches,
                "metadata": payload.get("metadata", {}) if isinstance(payload, dict) else {},
            }

        if suffix == ".csv":
            with target.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
            branches = {col: "str" for col in (reader.fieldnames or [])}
            return {
                "path": str(target),
                "format": "csv",
                "tree": "csv",
                "event_count": len(rows),
                "branches": branches,
            }

        if suffix == ".root":
            try:
                import uproot  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("uproot is required to inspect .root files") from exc
            with uproot.open(target) as rf:
                keys = list(rf.keys())
                first_tree = next((k for k in keys if hasattr(rf[k], "num_entries")), None)
                if first_tree is None:
                    return {"path": str(target), "format": "root", "keys": keys}
                tree = rf[first_tree]
                branches = {name: str(b.typename) for name, b in tree.items()}
                return {
                    "path": str(target),
                    "format": "root",
                    "tree": first_tree,
                    "event_count": int(tree.num_entries),
                    "branches": branches,
                }

        raise ValueError(f"Unsupported dataset format '{suffix}' for {target}")

    def run_smoke_test(
        self,
        command: list[str],
        workdir: str,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        self._require_writable("run_smoke_test")
        wd = Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            command,
            cwd=str(wd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    def submit_job(self, command: list[str], workdir: str) -> dict[str, Any]:
        self._require_writable("submit_job")
        wd = Path(workdir).resolve()
        wd.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:12]
        log_path = self.logs_dir / f"{job_id}.log"
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            command,
            cwd=str(wd),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # Popen inherits the FD; closing parent handle prevents FD leaks
        log_fh.close()
        self._jobs[job_id] = _JobRecord(
            job_id=job_id,
            command=command,
            workdir=wd,
            log_path=log_path,
            process=proc,
        )
        return {"job_id": job_id, "status": "running", "log_path": str(log_path)}

    def poll_job(self, job_id: str) -> dict[str, Any]:
        self._require_writable("poll_job")
        rec = self._get_job(job_id)
        rc = rec.process.poll()
        if rc is None:
            return {"job_id": job_id, "status": "running", "returncode": None}
        return {
            "job_id": job_id,
            "status": "succeeded" if rc == 0 else "failed",
            "returncode": rc,
        }

    def fetch_logs(self, job_id: str) -> dict[str, Any]:
        self._require_writable("fetch_logs")
        rec = self._get_job(job_id)
        rec.process.poll()
        content = rec.log_path.read_text(encoding="utf-8") if rec.log_path.exists() else ""
        return {"job_id": job_id, "log_path": str(rec.log_path), "content": content}

    def _get_job(self, job_id: str) -> _JobRecord:
        if job_id not in self._jobs:
            raise KeyError(f"Unknown job_id '{job_id}'")
        return self._jobs[job_id]


def create_compute_server(data_root: Path, *, read_only: bool = False) -> MCPServer:
    """Construct the `compute-mcp` MCPServer instance."""
    backend = ComputeBackend(data_root, read_only=read_only)
    server = MCPServer("compute-mcp")

    @server.tool()
    def inspect_ntuple(file_path: str) -> dict[str, Any]:
        """Inspect ntuple/dataset schema, branch types, and event counts."""
        return backend.inspect_ntuple(file_path)

    @server.tool()
    def run_smoke_test(
        command: list[str],
        workdir: str,
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        """Execute a short local smoke-test command synchronously."""
        return backend.run_smoke_test(command, workdir, timeout_seconds=timeout_seconds)

    @server.tool()
    def submit_job(command: list[str], workdir: str) -> dict[str, Any]:
        """Submit an asynchronous compute job and return a job_id."""
        return backend.submit_job(command, workdir)

    @server.tool()
    def poll_job(job_id: str) -> dict[str, Any]:
        """Check status of a submitted compute job."""
        return backend.poll_job(job_id)

    @server.tool()
    def fetch_logs(job_id: str) -> dict[str, Any]:
        """Retrieve combined stdout/stderr logs for a submitted job."""
        return backend.fetch_logs(job_id)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run compute-mcp stdio server")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("examples/z_mumu_benchmark/data"),
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Disable execution tools (run_smoke_test, submit_job, poll_job, fetch_logs).",
    )
    args = parser.parse_args(argv)
    server = create_compute_server(args.data_root, read_only=args.read_only)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
