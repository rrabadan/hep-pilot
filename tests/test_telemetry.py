import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from orchestrator.schemas import DecisionLogEntry, ProvenanceEntry
from orchestrator.telemetry import (
    DecisionLogger,
    ProvenanceLogger,
    TelemetryManager,
    TranscriptLogger,
)


def test_otel_genai_spans_and_jsonl_loggers(tmp_path: Path) -> None:
    tm = TelemetryManager(tmp_path)
    with tm.span_invoke_agent(
        agent_role="implementer", model="claude-sonnet-4", node_id="n1"
    ) as s1:
        tm.record_usage(
            s1,
            model="claude-sonnet-4",
            operation="invoke_agent",
            input_tokens=500,
            output_tokens=200,
            duration_seconds=0.4,
        )
    with tm.span_chat(model="gemini-2.5-flash", node_id="n1") as s2:
        tm.record_usage(
            s2,
            model="gemini-2.5-flash",
            operation="chat",
            input_tokens=150,
            output_tokens=30,
            duration_seconds=0.1,
        )
    with tm.span_execute_tool(server_name="knowledgebase", tool_name="query_section", node_id="n1"):
        pass
    tm.shutdown()

    spans = [json.loads(line) for line in tm.spans_path.read_text().splitlines()]
    names = [s["name"] for s in spans]
    assert "invoke_agent implementer" in names
    assert "chat gemini-2.5-flash" in names
    assert "execute_tool query_section" in names
    invoke_span = next(s for s in spans if s["name"] == "invoke_agent implementer")
    assert invoke_span["attributes"]["gen_ai.usage.input_tokens"] == 500
    assert invoke_span["attributes"]["gen_ai.usage.output_tokens"] == 200

    dlog = DecisionLogger(tmp_path)
    plog = ProvenanceLogger(tmp_path)
    dlog.log(DecisionLogEntry(node_id="n1", agent_role="implementer", proposal="test"))
    plog.log(
        ProvenanceEntry(
            node_id="n1",
            git_commit="0123456",
            command="hep-pilot run",
            status="approved",
        )
    )
    assert (tmp_path / "DECISION_LOG.jsonl").exists()
    assert (tmp_path / "provenance.jsonl").exists()


def test_transcript_logger_writes_structured_unique_logs(tmp_path: Path) -> None:
    logger = TranscriptLogger(tmp_path)

    single = logger.write_turn(
        node_id="phase 0/sub task",
        role_name="sub_literature_scout",
        adapter_name="claude_code",
        model="claude-sonnet-4",
        success=False,
        summary="Failed with timeout",
        raw_output="partial stdout\nline 2",
        raw_stderr="stderr diagnostics",
        error="TimeoutExpired",
        input_tokens=120,
        output_tokens=30,
        cost_usd=0.0042,
        duration_seconds=2.5,
        metadata={"timed_out": True},
    )
    assert single.parent == tmp_path / "logs"
    assert single.is_file()
    assert " " not in single.name
    assert "/" not in single.name
    content = single.read_text(encoding="utf-8")
    assert "=== HEP-PILOT AGENT TRANSCRIPT ===" in content
    assert "node_id: phase 0/sub task" in content
    assert "role: sub_literature_scout" in content
    assert "success: false" in content
    assert "error: TimeoutExpired" in content
    assert '"timed_out": true' in content
    assert "--- SUMMARY ---\nFailed with timeout" in content
    assert "--- STDOUT ---\npartial stdout\nline 2" in content
    assert "--- STDERR ---\nstderr diagnostics" in content

    def _write_idx(i: int) -> Path:
        return logger.write_turn(
            node_id=f"n_{i}",
            role_name="implementer",
            adapter_name="mock",
            model="mock-model",
            success=True,
            summary=f"turn {i}",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(_write_idx, range(8)))

    assert len(set(paths)) == 8
    assert all(p.is_file() for p in paths)
