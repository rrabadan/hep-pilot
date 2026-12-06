import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from orchestrator.schemas import DecisionLogEntry, ProvenanceEntry
from orchestrator.telemetry import (
    DecisionLogger,
    ProvenanceLogger,
    TelemetryManager,
    TranscriptLogger,
    hash_paths,
    sha256_file,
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


def test_hash_paths_size_threshold_dir_glob_and_remote_uris(
    monkeypatch, tmp_path: Path
) -> None:
    small = tmp_path / "small.json"
    small.write_text('{"ok": true}', encoding="utf-8")

    large = tmp_path / "large.bin"
    large.write_bytes(b"x" * 256)

    data_dir = tmp_path / "ntuples"
    (data_dir / "sub").mkdir(parents=True)
    f1 = data_dir / "a.txt"
    f2 = data_dir / "sub" / "b.txt"
    f1.write_text("alpha", encoding="utf-8")
    f2.write_text("beta", encoding="utf-8")

    missing = tmp_path / "does_not_exist.root"

    hashed_calls: list[Path] = []
    real_sha256 = sha256_file

    def spy_sha256(path: Path) -> str:
        hashed_calls.append(path)
        return real_sha256(path)

    monkeypatch.setattr("orchestrator.telemetry.sha256_file", spy_sha256)

    uri_root = "root://eospublic.cern.ch//eos/opendata/cms/z_mumu.root"
    uri_s3 = "s3://hep-bucket/run3/events.parquet"
    glob_match = str(data_dir / "**" / "*.txt")
    glob_empty = str(tmp_path / "*.missing_ext")

    res = hash_paths(
        [small, large, data_dir, glob_match, glob_empty, uri_root, uri_s3, missing],
        base_dir=tmp_path,
        max_full_hash_bytes=100,
    )
    assert hashed_calls == [small]
    assert len(res["small.json"]) == 64
    assert res["large.bin"].startswith("stat:size=256:mtime_ns=")
    assert res["ntuples"].startswith("dir:files=2:total_bytes=9:manifest=")
    assert res[glob_match].startswith("glob:files=2:total_bytes=9:manifest=")
    assert res[glob_empty] == "glob:empty"
    assert res[uri_root] == "uri:root"
    assert res[uri_s3] == "uri:s3"
    assert "does_not_exist.root" not in res

    # Directory fingerprint changes when a contained file changes
    f2.write_text("beta-updated", encoding="utf-8")
    res2 = hash_paths([data_dir, missing], base_dir=tmp_path, record_missing=True)
    assert res2["ntuples"] != res["ntuples"]
    assert res2["does_not_exist.root"] == "missing"
