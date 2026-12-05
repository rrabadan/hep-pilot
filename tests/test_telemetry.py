import json
from pathlib import Path

from orchestrator.schemas import DecisionLogEntry, ProvenanceEntry
from orchestrator.telemetry import DecisionLogger, ProvenanceLogger, TelemetryManager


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
            command="hep-orchestrator run",
            status="approved",
        )
    )
    assert (tmp_path / "DECISION_LOG.jsonl").exists()
    assert (tmp_path / "provenance.jsonl").exists()
