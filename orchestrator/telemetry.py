"""OpenTelemetry GenAI instrumentation and scientific decision/provenance loggers."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from orchestrator.schemas import DecisionLogEntry, ProvenanceEntry, append_jsonl


class JsonlSpanExporter(SpanExporter):
    """Lightweight OTel SpanExporter writing spans as JSON lines."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8") as fh:
            for span in spans:
                ctx = span.get_span_context()
                record = {
                    "name": span.name,
                    "trace_id": format(ctx.trace_id, "032x") if ctx else None,
                    "span_id": format(ctx.span_id, "016x") if ctx else None,
                    "parent_span_id": (
                        format(span.parent.span_id, "016x") if span.parent else None
                    ),
                    "start_time_ns": span.start_time,
                    "end_time_ns": span.end_time,
                    "status": span.status.status_code.name,
                    "attributes": dict(span.attributes or {}),
                }
                fh.write(json.dumps(record, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TelemetryManager:
    """Isolated per-run OpenTelemetry GenAI tracer and meter manager."""

    def __init__(self, workspace_dir: Path, service_name: str = "hep-pilot") -> None:
        self.workspace_dir = workspace_dir
        self.spans_path = workspace_dir / "telemetry_spans.jsonl"

        resource = Resource.create({"service.name": service_name})
        self._tracer_provider = TracerProvider(resource=resource)
        self._tracer_provider.add_span_processor(
            SimpleSpanProcessor(JsonlSpanExporter(self.spans_path))
        )

        otlp_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        metric_readers = []
        if otlp_endpoint:
            traces_url = f"{otlp_endpoint.rstrip('/')}/v1/traces"
            metrics_url = f"{otlp_endpoint.rstrip('/')}/v1/metrics"
            self._tracer_provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=traces_url))
            )
            metric_readers.append(
                PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=metrics_url))
            )

        self._meter_provider = MeterProvider(resource=resource, metric_readers=metric_readers)
        self.tracer: trace.Tracer = self._tracer_provider.get_tracer("hep.orchestrator", "0.1.0")
        self.meter: metrics.Meter = self._meter_provider.get_meter("hep.orchestrator", "0.1.0")

        self.operation_duration = self.meter.create_histogram(
            name="gen_ai.client.operation.duration",
            description="GenAI operation duration in seconds",
            unit="s",
        )
        self.token_usage = self.meter.create_histogram(
            name="gen_ai.client.token.usage",
            description="Number of input and output tokens used",
            unit="{token}",
        )

    @contextmanager
    def span_invoke_agent(
        self,
        *,
        agent_role: str,
        model: str,
        node_id: str,
    ) -> Iterator[trace.Span]:
        """Context manager emitting an OTel GenAI `invoke_agent` span."""
        span_name = f"invoke_agent {agent_role}"
        with self.tracer.start_as_current_span(span_name) as span:
            span.set_attribute("gen_ai.operation.name", "invoke_agent")
            span.set_attribute("gen_ai.agent.name", agent_role)
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("hep.node_id", node_id)
            yield span

    @contextmanager
    def span_chat(
        self,
        *,
        model: str,
        node_id: str,
        operation: str = "chat",
    ) -> Iterator[trace.Span]:
        """Context manager emitting an OTel GenAI `chat` span (e.g., Tier-1 gate)."""
        span_name = f"{operation} {model}"
        with self.tracer.start_as_current_span(span_name) as span:
            span.set_attribute("gen_ai.operation.name", operation)
            span.set_attribute("gen_ai.request.model", model)
            span.set_attribute("hep.node_id", node_id)
            yield span

    @contextmanager
    def span_execute_tool(
        self,
        *,
        server_name: str,
        tool_name: str,
        node_id: str = "unknown",
    ) -> Iterator[trace.Span]:
        """Context manager emitting an OTel GenAI `execute_tool` span."""
        span_name = f"execute_tool {tool_name}"
        with self.tracer.start_as_current_span(span_name) as span:
            span.set_attribute("gen_ai.operation.name", "execute_tool")
            span.set_attribute("gen_ai.tool.name", tool_name)
            span.set_attribute("hep.mcp.server", server_name)
            span.set_attribute("hep.node_id", node_id)
            yield span

    def record_usage(
        self,
        span: trace.Span,
        *,
        model: str,
        operation: str,
        input_tokens: int,
        output_tokens: int,
        duration_seconds: float,
        extra_attributes: dict[str, Any] | None = None,
    ) -> None:
        """Attach token/duration attributes to a span and emit OTel GenAI metrics."""
        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        if extra_attributes:
            for k, v in extra_attributes.items():
                span.set_attribute(k, v)

        base_attrs = {
            "gen_ai.operation.name": operation,
            "gen_ai.request.model": model,
        }
        self.operation_duration.record(duration_seconds, base_attrs)
        self.token_usage.record(input_tokens, {**base_attrs, "gen_ai.token.type": "input"})
        self.token_usage.record(output_tokens, {**base_attrs, "gen_ai.token.type": "output"})

    def shutdown(self) -> None:
        """Flush and close OTel providers."""
        self._tracer_provider.shutdown()
        self._meter_provider.shutdown()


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
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def is_remote_uri(target: str | Path) -> bool:
    """Return True if `target` is a string with a URI scheme (e.g., `root://`, `s3://`)."""
    return isinstance(target, str) and bool(_URI_SCHEME_RE.match(target.strip()))


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_file(
    path: Path, *, max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES
) -> str:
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
