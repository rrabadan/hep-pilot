import base64
import importlib.metadata
import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from orchestrator.cli import main as cli_main
from orchestrator.harness_adapter import AgentResult, WorkspaceContext
from orchestrator.harness_adapter.base import build_hep_env
from orchestrator.hep_run import run_main
from orchestrator.schemas import (
    BLINDED_PATH_PLACEHOLDER,
    AnalysisInput,
    DagNode,
    DagPlan,
    DatasetInput,
    GuardrailsConfig,
    HarnessesConfig,
    McpServerConfig,
    McpServersConfig,
    NodeStatus,
    ReferenceDocument,
    ReferenceSpec,
    ResearchRequestsError,
    RoleHarnessConfig,
    ThresholdsConfig,
    Tier1Config,
    load_analysis_input,
    load_dag_plan,
    load_indexed_references,
    parse_regression_tickets,
    save_dag_plan,
)
from orchestrator.state_machine import (
    ROLE_CAPABILITIES,
    GitProvenanceManager,
    OrchestratorEngine,
    PlanningBlockedError,
)
from orchestrator.state_machine import regression as reg_mod
from orchestrator.state_machine.amendment import count_spec_amendments, validate_spec_amendment
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.prepare import write_library_catalog
from orchestrator.state_machine.provenance import (
    resolve_harness_versions,
    resolve_orchestrator_version,
)
from orchestrator.state_machine.research import _blocked_outputs, _finished_turns
from orchestrator.telemetry import ProvenanceLogger, sha256_file
from tests.conftest import (
    REPO_ROOT,
    log_passing_run,
    make_engine,
    make_impl,
    make_plan,
    mock_harnesses,
    write_review,
    write_ticket,
)


def _minimal_planning_handlers(
    ws: Path, nodes: list[DagNode], *, name: str = "test_analysis", with_brief: bool = False
):
    def arch_h(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n"
                "data_profile_request:\n  data_paths: [data.root]\n", encoding="utf-8",
            )
            return AgentResult(success=True, summary="p1", input_tokens=50, output_tokens=20)
        if with_brief:
            (ws / "research_briefs").mkdir(parents=True, exist_ok=True)
            (ws / "research_briefs" / "lit_1.md").write_text("# Lit\n", encoding="utf-8")
        (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
        save_dag_plan(DagPlan(analysis_name=name, goal=ctx.goal, nodes=nodes), ws / "DAG_PLAN.yaml")
        return AgentResult(success=True, summary="p2", input_tokens=60, output_tokens=30)

    def dp_h(role_prompt, ctx, skills, mcps):
        (ws / "DATA_PROFILE.md").write_text("# Data\n", encoding="utf-8")
        return AgentResult(success=True, summary="dp", input_tokens=40, output_tokens=10)

    return arch_h, dp_h


def test_gated_pause_and_resume_approve_gate(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    plan = make_engine(ws, mode="gated").run(goal="Measure Z -> mu+ mu-")
    assert plan is not None and not plan.is_complete()
    assert plan.get_node("event_selection").status == NodeStatus.APPROVED
    assert plan.get_node("stat_fit").status == NodeStatus.APPROVED
    assert plan.get_node("final_plots").status == NodeStatus.HALTED_HUMAN_GATE

    plan2 = make_engine(ws, mode="gated").run(
        goal="Measure Z -> mu+ mu-", resume=True, approved_gates={"final_plots"},
    )
    assert plan2 is not None and plan2.is_complete()
    assert plan2.get_node("final_plots").status == NodeStatus.APPROVED


def test_retry_and_cost_budget_guardrails(tmp_path: Path) -> None:
    ws_retry = tmp_path / "ws_retry"
    eng_retry = make_engine(
        ws_retry,
        thresholds=ThresholdsConfig(
            guardrails=GuardrailsConfig(max_retries_per_node=1, max_regressions_per_node=2)
        ),
        handlers={"implementer": lambda *a: AgentResult(
            success=False, summary="boom", error="synthetic failure"
        )},
    )
    with pytest.raises(RuntimeError, match="max_retries_per_node"):
        eng_retry.run(goal="Fail test")
    sel = load_dag_plan(ws_retry / "DAG_PLAN.yaml").get_node("event_selection")
    assert sel.status == NodeStatus.FAILED

    ws_cost = tmp_path / "ws_cost"

    def expensive(role_prompt, ctx, skills, mcps):
        out = ws_cost / "RESEARCH_REQUESTS.yaml"
        out.write_text("goal: x\nliterature_queries: []\ncode_archaeology_queries: []\n")
        return AgentResult(success=True, summary="expensive", cost_usd=50.0, output_files=[out])

    eng_cost = make_engine(
        ws_cost, thresholds=ThresholdsConfig(guardrails=GuardrailsConfig(max_total_cost_usd=10.0)),
        handlers={"lead_architect": expensive},
    )
    with pytest.raises(RuntimeError, match="max_total_cost_usd|total cost"):
        eng_cost.run(goal="Budget test")


@pytest.mark.parametrize("transport", ["stdio", "streamable_http"])
def test_planning_prepare_invokes_agnostic_ingest_tool(tmp_path: Path, transport: str) -> None:
    local_pdf = tmp_path / "CMS-AN-TEST.pdf"
    pdf_bytes = b"%PDF-1.4\n%%EOF\n"
    local_pdf.write_bytes(pdf_bytes)
    manifest = AnalysisInput(
        analysis_name="ingest_test", goal="Test agnostic Planning ingestion",
        references=ReferenceSpec(
            core=[ReferenceDocument(source=str(local_pdf), notes="Core AN")],
            broad=[ReferenceDocument(source="inspire:2643451", tags=["pdg"])],
        ),
        datasets=[DatasetInput(path="data.root")],
    )

    class FakeMcpClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, dict]] = []

        def call_tool(self, server_name: str, tool_name: str, arguments: dict, *, node_id: str):
            self.calls.append((server_name, tool_name, arguments))
            return {"results": [
                {"source": str(local_pdf), "doc_id": "CMS-AN-TEST.pdf", "status": "indexed"},
                {"source": "inspire:2643451", "doc_id": "2643451.pdf", "status": "indexed"},
            ]}

    srv_name = "knowledgebase" if transport == "stdio" else "remote-kb"
    srv = (
        McpServerConfig(
            category="knowledgebase", access="read_write", transport="stdio",
            command="uv", ingest_tool="ingest_documents",
        ) if transport == "stdio" else McpServerConfig(
            category="knowledgebase", access="read_write", transport="streamable_http",
            url="https://kb.example.org/mcp", ingest_tool="ingest_documents",
        )
    )
    client = FakeMcpClient()
    ws = tmp_path / f"ws_{transport}"
    make_engine(ws, mcp_config=McpServersConfig(mcpServers={srv_name: srv}), mcp_client=client).run(
        goal=manifest.goal, analysis_input=manifest,
    )
    assert len(client.calls) == 1
    srv_called, tool, args = client.calls[0]
    assert (srv_called, tool) == (srv_name, "ingest_documents")
    if transport == "stdio":
        assert args["documents"][0]["source"] == str(local_pdf.resolve())
        assert "content_base64" not in args["documents"][0]
        assert args["documents"][0]["tags"] == ["core"]
        assert args["documents"][1]["source"] == "inspire:2643451"
        assert args["documents"][1]["tags"] == ["broad", "pdg"]
        idx = load_indexed_references(ws / "INDEXED_REFERENCES.yaml")
        assert idx.server == "knowledgebase"
        assert [r.doc_id for r in idx.references] == ["CMS-AN-TEST.pdf", "2643451.pdf"]
    else:
        assert args["documents"][0]["filename"] == "CMS-AN-TEST.pdf"
        assert base64.b64decode(args["documents"][0]["content_base64"]) == pdf_bytes


def test_tier2_rejected_verdict_triggers_retry_and_passes_feedback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    arch_h, dp_h = _minimal_planning_handlers(
        ws, [DagNode(id="event_selection", name="Sel", description="sel", deliverables=["out.txt"])]
    )
    impl_calls: list[dict[str, object]] = []
    rev_attempts = 0
    base_impl = make_impl(ws, {"event_selection": "out.txt"})

    def custom_impl(role_prompt, ctx, skills, mcps):
        impl_calls.append({
            "retry_feedback": ctx.retry_feedback, "relevant_files": list(ctx.relevant_files),
        })
        return base_impl(role_prompt, ctx, skills, mcps)

    def custom_rev(role_prompt, ctx, skills, mcps):
        nonlocal rev_attempts
        rev_attempts += 1
        verdict = "REJECTED" if rev_attempts == 1 else "APPROVED"
        extra = "- Finding: Bad cut threshold" if rev_attempts == 1 else "- Checks: OK"
        write_review(ws, ctx.node_id, verdict, extra=extra)
        return AgentResult(success=True, summary=verdict)

    plan = make_engine(
        ws,
        thresholds=ThresholdsConfig(
            tier1=Tier1Config(),
            guardrails=GuardrailsConfig(max_retries_per_node=2),
        ),
        handlers={
            "lead_architect": arch_h, "sub_data_profiler": dp_h,
            "implementer": custom_impl, "adversarial_reviewer": custom_rev,
        },
    ).run(goal="Tier-2 verdict retry test")
    assert plan is not None and plan.is_complete()
    assert plan.get_node("event_selection").retries == 1 and len(impl_calls) == 2
    assert impl_calls[0]["retry_feedback"] is None
    fb2 = str(impl_calls[1]["retry_feedback"])
    assert "Attempt 2:" in fb2 and "REJECTED" in fb2 and "REVIEW_event_selection.md" in fb2
    assert (ws / "phases" / "event_selection" / "REVIEW_event_selection.md") in impl_calls[1][
        "relevant_files"
    ]  # type: ignore[operator]
    archived_rev = ws / "phases" / "event_selection" / "REVIEW_event_selection.attempt1.md"
    assert archived_rev.is_file() and "REJECTED" in archived_rev.read_text(encoding="utf-8")


def test_cross_phase_context_and_research_brief_handoffs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    captured: dict[str, object] = {}
    manifest = AnalysisInput(
        analysis_name="handoff_test", goal="Verify cross-phase context handoffs",
        references=ReferenceSpec(
            core=[ReferenceDocument(source="preindexed_core", doc_id="core1")]
        ),
        datasets=[DatasetInput(path="data.root")],
    )
    nodes = [
        DagNode(id="step_a", name="Step A", description="first", deliverables=["a_out.json"]),
        DagNode(
            id="step_b", name="Step B", description="second",
            depends_on=["step_a"], deliverables=["b_out.json"],
        ),
    ]
    base_arch, dp_h = _minimal_planning_handlers(ws, nodes, name="handoff_test", with_brief=True)

    def arch_h(role_prompt, ctx, skills, mcps):
        if ctx.pass_name != "plan":
            captured["synthesize_relevant"] = [p.name for p in ctx.relevant_files]
        return base_arch(role_prompt, ctx, skills, mcps)

    def custom_impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        fname = "a_out.json" if ctx.node_id == "step_a" else "b_out.json"
        (pdir / fname).write_text("{}", encoding="utf-8")
        log_passing_run(pdir)
        if ctx.node_id == "step_b":
            captured["step_b_impl_relevant"] = list(ctx.relevant_files)
            return AgentResult(success=True, summary="done step_b", citations=["core1 §1"])
        return AgentResult(success=True, summary="done step_a", citations=["core1 §1"])

    def custom_rev(role_prompt, ctx, skills, mcps):
        if ctx.node_id == "step_b":
            captured["step_b_rev_relevant"] = list(ctx.relevant_files)
            captured["step_b_rev_prompt"] = ctx.task_prompt
            captured["step_b_rev_meta"] = dict(ctx.metadata)
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="ok")

    plan = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={
            "lead_architect": arch_h, "sub_data_profiler": dp_h,
            "implementer": custom_impl, "adversarial_reviewer": custom_rev,
        },
    ).run(goal=manifest.goal, analysis_input=manifest)
    assert plan is not None and plan.is_complete()

    for name in ("ANALYSIS_INPUT.yaml", "INDEXED_REFERENCES.yaml", "RESEARCH_REQUESTS.yaml",
                 "DATA_PROFILE.md"):
        assert name in captured["synthesize_relevant"]  # type: ignore[operator]
    b_impl_rel = captured["step_b_impl_relevant"]
    for p in (
        ws / "phases" / "step_a" / "a_out.json", ws / "phases" / "step_a" / "REVIEW_step_a.md",
        ws / "ANALYSIS_INPUT.yaml", ws / "INDEXED_REFERENCES.yaml",
    ):
        assert p in b_impl_rel  # type: ignore[operator]
    b_rev_rel = captured["step_b_rev_relevant"]
    for p in (
        ws / "METHODOLOGY_SPEC.md", ws / "DATA_PROFILE.md", ws / "INDEXED_REFERENCES.yaml",
        ws / "research_briefs" / "lit_1.md", ws / "phases" / "step_b" / "commands.jsonl",
        ws / "phases" / "step_a" / "a_out.json",
    ):
        assert p in b_rev_rel  # type: ignore[operator]
    assert "Tier-1 confidence: 1.00" in str(captured["step_b_rev_prompt"])
    assert captured["step_b_rev_meta"]["tier1_confidence"] == pytest.approx(1.0)  # type: ignore[index]


def test_transcripts_and_live_progress_logging(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    progress_lines: list[str] = []
    impl_calls = {"n": 0}
    arch_h, dp_h = _minimal_planning_handlers(
        ws, [DagNode(id="fit_step", name="Fit Step", description="fit", deliverables=["out.json"])],
        name="progress_test",
    )

    def custom_impl(role_prompt, ctx, skills, mcps):
        impl_calls["n"] += 1
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        if impl_calls["n"] == 1:
            return AgentResult(
                success=False, summary="crashed", raw_output="partial impl stdout",
                raw_stderr="RuntimeError: bad cut", error="bad cut stderr",
                input_tokens=80, output_tokens=15, cost_usd=0.001,
            )
        (pdir / "out.json").write_text("{}", encoding="utf-8")
        log_passing_run(pdir)
        return AgentResult(
            success=True, summary="fit ok", citations=["core1 §1"], raw_output="final stdout",
            input_tokens=90, output_tokens=25, cost_usd=0.002,
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="approved", input_tokens=70, output_tokens=20)

    plan = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        progress=progress_lines.append,
        handlers={
            "lead_architect": arch_h, "sub_data_profiler": dp_h,
            "implementer": custom_impl, "adversarial_reviewer": custom_rev,
        },
    ).run(goal="Test progress and transcripts")
    assert plan is not None and plan.is_complete()

    log_texts = [p.read_text(encoding="utf-8") for p in sorted((ws / "logs").glob("*.log"))]
    assert len(log_texts) == 6
    failed_logs = [t for t in log_texts if "success: false" in t]
    assert len(failed_logs) == 1 and "RuntimeError: bad cut" in failed_logs[0]
    assert "partial impl stdout" in failed_logs[0]
    assert any("success: true" in t and "final stdout" in t for t in log_texts)

    joined = "\n".join(progress_lines)
    assert all(line.startswith("[") and "Z]" in line[:12] for line in progress_lines)
    for token in (
        "Planning: starting", "Planning gather step:", "Planning complete:",
        "[fit_step] -> implementer", "FAILED", "[log: logs/", "[fit_step] retry 1/",
        "[fit_step] Tier-1 gate:", "[fit_step] APPROVED", "Run finished: complete=True",
    ):
        assert token in joined


def test_workspace_gitignore_excludes_large_binaries_and_invalidated(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "run.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "phases" / "step1").mkdir(parents=True)
    (ws / "phases" / "step1" / "cutflow.json").write_text('{"n": 10}\n', encoding="utf-8")
    ignored = [
        ws / "phases" / "step1" / n
        for n in (
            "skim.root", "events.parquet", "cache.h5", "model.pkl",
            "arrays.npz", "weights.npy", "__pycache__/run.cpython-313.pyc",
        )
    ] + [
        ws / ".invalidated" / "20260101_TICKET1" / "step1" / "old.json",
        ws / ".gemini" / "settings.json", ws / "logs" / "0001.log",
    ]
    for path in ignored:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("binary-or-transient", encoding="utf-8")

    mgr = GitProvenanceManager(ws, ProvenanceLogger(ws))
    assert mgr.commit_phase(
        node_id="step1", message="phase(step1): approved",
        artifact_paths=[ws / "phases" / "step1" / "cutflow.json"], data_paths=[],
        command="hep-pilot run", status="approved",
    ) != "uncommitted"
    ls_out = subprocess.run(
        ["git", "-C", str(ws), "ls-files"], capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    tracked = set(ls_out)
    assert {".gitignore", "run.py", "phases/step1/cutflow.json"} <= tracked
    for p in ignored:
        assert str(p.relative_to(ws)) not in tracked

    ws_custom = tmp_path / "ws_custom"
    ws_custom.mkdir()
    (ws_custom / ".gitignore").write_text("# custom rules\n*.custom\n", encoding="utf-8")
    GitProvenanceManager(ws_custom, ProvenanceLogger(ws_custom)).ensure_repo()
    assert (ws_custom / ".gitignore").read_text(encoding="utf-8") == "# custom rules\n*.custom\n"


def test_dataset_provenance_hashing_cached_and_library_catalog(monkeypatch, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    local_data = tmp_path / "events.json"
    local_data.write_text('{"events": [1, 2, 3]}', encoding="utf-8")
    remote_uri = "root://eospublic.cern.ch//eos/opendata/cms/z_mumu.root"

    sha_calls: list[Path] = []
    real_sha = sha256_file
    monkeypatch.setattr(
        "orchestrator.telemetry.sha256_file", lambda p: sha_calls.append(p) or real_sha(p)
    )

    kb = McpServerConfig(
        category="knowledgebase", transport="streamable_http",
        url="http://127.0.0.1:1/mcp", read_only_tools=["list_documents"],
    )

    class FakeClient:
        def call_tool(self, server, tool, args=None, *, node_id="x"):
            return json.dumps({"count": 1, "documents": [{
                "name": "pdg.pdf", "title": "PDG Review", "description": "Particle properties",
                "pages": 12, "metadata": {"kind": "paper", "year": 2024},
            }]})

    eng = OrchestratorEngine(
        repo_root=REPO_ROOT, workspace_dir=ws, harnesses_config=mock_harnesses(),
        thresholds_config=ThresholdsConfig(), mcp_config=McpServersConfig(mcpServers={"kb": kb}),
        mcp_client=FakeClient(), override_adapter="claude_code",  # type: ignore[arg-type]
    )
    eng.ctx.register_data_target(str(local_data))
    eng.ctx.register_data_target(remote_uri)
    eng.ctx.register_data_target("data/*.root")
    assert remote_uri in eng.ctx.data_paths
    assert str(REPO_ROOT / "data/*.root") in eng.ctx.data_paths
    assert local_data in eng.ctx.data_paths

    mgr = GitProvenanceManager(ws, ProvenanceLogger(ws))
    for i in range(2):
        (ws / f"out_{i}.txt").write_text(f"ok {i}", encoding="utf-8")
        mgr.commit_phase(
            node_id=f"n{i}", message=f"phase {i}", artifact_paths=[],
            data_paths=[local_data, remote_uri], command="hep-pilot run", status="approved",
        )
    assert sha_calls == [local_data]
    prov_entries = [
        json.loads(ln) for ln in (ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(prov_entries) == 2
    assert all(
        len(e["data_hashes"][str(local_data)]) == 64 and e["data_hashes"][remote_uri] == "uri:root"
        for e in prov_entries
    )

    cat_path, _ = write_library_catalog(eng.ctx)
    assert "`pdg.pdf` — PDG Review (paper, 2024, 12 pp)" in cat_path.read_text(encoding="utf-8")


def test_role_skills_and_planning_profiler_skip_and_gather_resume(tmp_path: Path) -> None:
    for role, caps in ROLE_CAPABILITIES.items():
        assert "final-report" in caps["skills"], role
        for name in caps["skills"]:
            assert (REPO_ROOT / "skills" / name / "SKILL.md").is_file(), (role, name)
    assert "research-planning" in ROLE_CAPABILITIES["lead_architect"]["skills"]

    ws = tmp_path / "ws"
    profiler_calls: list[str] = []

    def arch_h(role_prompt, ctx, skills, mcps):
        (ws / "RESEARCH_REQUESTS.yaml").write_text(
            "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n"
            "data_profile_request:\n  notes: no dataset yet\n", encoding="utf-8",
        )
        return AgentResult(success=True, summary="p1")

    res = make_engine(ws, handlers={
        "lead_architect": arch_h,
        "sub_data_profiler": lambda rp, c, s, m: profiler_calls.append(c.node_id)
        or AgentResult(success=True, summary="x"),
    }).run(goal="g", stop_after="gather")
    assert res is None and profiler_calls == [] and not list((ws / "logs").glob("*data_profile*"))
    profile = (ws / "DATA_PROFILE.md").read_text(encoding="utf-8")
    assert profile.startswith("Status: BLOCKED —") and "no dataset yet" in profile

    ws2 = tmp_path / "ws2"
    rc = RunContext(
        repo_root=tmp_path, workspace_dir=ws2, harnesses_config=mock_harnesses(),
        thresholds_config=ThresholdsConfig(), mcp_config=McpServersConfig(),
    )
    (ws2 / "DECISION_LOG.jsonl").write_text(
        "\n".join([
            json.dumps({"node_id": "planning_lit_old", "agent_role": "sub_literature_scout"}),
            json.dumps({"node_id": "planning_plan", "agent_role": "lead_architect"}),
            json.dumps({"node_id": "planning_lit_fit", "agent_role": "sub_literature_scout"}),
        ]) + "\n", encoding="utf-8",
    )
    assert _finished_turns(rc) == {"planning_lit_fit"}
    briefs = ws2 / "research_briefs"
    briefs.mkdir(parents=True)
    for name in ("lit_fit.md", "lit_planning_lit_fit.md", "lit_fit_model.md"):
        (briefs / name).write_text("Status: BLOCKED — missing\n", encoding="utf-8")
    tctx = WorkspaceContext(
        goal="g", workspace_dir=ws2, repo_root=tmp_path,
        role_name="sub_literature_scout", node_id="planning_lit_fit", metadata={"query_id": "fit"},
    )
    assert [p.name for p in _blocked_outputs(rc, tctx)] == [
        "lit_fit.md", "lit_planning_lit_fit.md",
    ]


def test_p0_self_inplace_ticket_stays_open_on_approval(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    make_plan(ws, [DagNode(id="c", name="C", description="c", deliverables=["c.json"])])
    runs = {"c": 0}
    base_impl = make_impl(ws)

    def impl(role_prompt, ctx, skills, mcps):
        runs[ctx.node_id] += 1
        return base_impl(role_prompt, ctx, skills, mcps)

    def rev(role_prompt, ctx, skills, mcps):
        write_ticket(
            ws, ticket_id="TKT-1", source_node="c", target_node="c",
            severity="low", invalidates_outputs=False,
        )
        write_review(ws, "c", "APPROVED")
        return AgentResult(success=True, summary="approved")

    plan = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True)
    assert plan is not None and plan.is_complete() and runs["c"] == 1
    assert parse_regression_tickets(ws / "REGRESSION_TICKETS.md")[0].status == "open"


def test_p0_full_invalidation_preserves_scripts_resets_gate_and_rejects_noop(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(reg_mod, "SNAPSHOT_MAX_FILE_BYTES", 100)
    ws = tmp_path / "ws"
    make_plan(ws, [
        DagNode(
            id="a", name="A", description="a", deliverables=["a.json"],
            human_gate=True, gate_reason="Approve A",
        ),
        DagNode(id="b", name="B", description="b", depends_on=["a"], deliverables=["b.json"]),
        DagNode(id="c", name="C", description="c", depends_on=["b"], deliverables=["c.json"]),
    ])
    (ws / "phases" / "c").mkdir(parents=True)
    a_calls, seen_a_tickets = {"n": 0}, []
    regressed, allow_fix = {"done": False}, {"ok": False}

    def impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        if ctx.node_id == "a":
            a_calls["n"] += 1
            seen_a_tickets.extend(t.ticket_id for t in ctx.open_tickets)
            if a_calls["n"] == 1:
                (pdir / "script.py").write_text("# working\n", encoding="utf-8")
                (pdir / "a.json").write_text('{"x": 1}', encoding="utf-8")
                (pdir / "big.bin").write_bytes(b"x" * 150)
                log_passing_run(pdir)
            elif allow_fix["ok"]:
                (pdir / "a.json").write_text('{"x": 2}', encoding="utf-8")
                log_passing_run(pdir)
            return AgentResult(success=True, summary="ran a", citations=["core §1"])
        (pdir / f"{ctx.node_id}.json").write_text('{"y": 2}', encoding="utf-8")
        log_passing_run(pdir)
        return AgentResult(success=True, summary=f"ran {ctx.node_id}", citations=["core §1"])

    def rev(role_prompt, ctx, skills, mcps):
        if not regressed["done"] and ctx.node_id == "b":
            regressed["done"] = True
            write_ticket(
                ws, ticket_id="TKT-FULL", source_node="b", target_node="a",
                invalidates_outputs=True, summary="fix a",
            )
            write_review(ws, "b", "REGRESSED")
            return AgentResult(success=True, summary="regressed")
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="approved")

    thresh = ThresholdsConfig(
        tier1=Tier1Config(),
        guardrails=GuardrailsConfig(max_retries_per_node=2),
    )
    handlers = {"implementer": impl, "adversarial_reviewer": rev}
    eng = make_engine(ws, mode="gated", thresholds=thresh, handlers=handlers)
    plan = eng.run(goal="g", resume=True, approved_gates={"a"})
    assert plan is not None and not plan.is_complete()
    assert plan.get_node("a").status == NodeStatus.HALTED_HUMAN_GATE
    assert (ws / "phases" / "a" / "script.py").is_file()
    assert not (ws / "phases" / "a" / "REVIEW_a.md").exists()
    snap_root = next((ws / ".invalidated").glob("*_TKT-FULL"))
    assert (snap_root / "a" / "a.json").is_file() and not (snap_root / "a" / "big.bin").exists()
    assert (snap_root / "b" / "b.json").is_file()
    snap_names = [p.name for p in reg_mod.snapshot_text_files(snap_root / "a")]
    assert "a.json" in snap_names and "script.py" not in snap_names
    assert reg_mod.latest_phase_snapshot(ws, "c") is None

    old = time.time() - 15.0
    os.utime(ws / "phases" / "a" / "a.json", (old, old))
    plan2 = make_engine(ws, mode="gated", thresholds=thresh, handlers=handlers).run(
        goal="g", resume=True, approved_gates={"a"},
    )
    assert plan2 is not None and plan2.get_node("a").status == NodeStatus.HALTED_HUMAN_GATE
    assert "Stale deliverables" in (plan2.get_node("a").last_error or "")

    allow_fix["ok"] = True
    plan3 = make_engine(ws, mode="gated", thresholds=thresh, handlers=handlers).run(
        goal="g", resume=True, approved_gates={"a", "b", "c"},
    )
    assert plan3 is not None and plan3.is_complete()
    assert plan3.get_node("a").regression_count == 1 and "TKT-FULL" in seen_a_tickets
    assert len((ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()) >= 3

    (ws / ".invalidated" / "99991231T235958Z_planning_rerun").mkdir()
    assert reg_mod.latest_phase_snapshot(ws, "a") is None
    newer = ws / ".invalidated" / "99991231T235959Z_TKT-NEW" / "a"
    newer.mkdir(parents=True)
    assert reg_mod.latest_phase_snapshot(ws, "a") == newer


@pytest.mark.parametrize(
    ("has_eff", "source_verdict", "impact_line", "expect_eff_runs"),
    [
        (True, "approved", "NONE", 1),
        (True, "approved", "CHANGED", 2),
        (True, "approved", None, 2),
        (False, "regressed", None, 0),
    ],
)
def test_p0_inplace_rerun_comparison_and_downstream_impact(
    tmp_path: Path, has_eff: bool, source_verdict: str,
    impact_line: str | None, expect_eff_runs: int,
) -> None:
    ws = tmp_path / "ws"
    nodes = [DagNode(id="mva", name="MVA", description="mva", deliverables=["mva.md", "wp.yaml"])]
    if has_eff:
        nodes.append(DagNode(
            id="eff", name="Eff", description="eff", depends_on=["mva"], deliverables=["e.json"],
        ))
    nodes.append(DagNode(
        id="mass_model", name="Mass", description="mass",
        depends_on=["mva"], deliverables=["fit.json"],
    ))
    make_plan(ws, nodes)

    runs = {"mva": 0, "eff": 0, "mass_model": 0}
    regressed = {"done": False}
    mva_rev_files: list[Path] = []
    mva_rev_prompts: list[str] = []

    def impl(role_prompt, ctx, skills, mcps):
        runs[ctx.node_id] += 1
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        if ctx.node_id == "mva":
            if runs["mva"] == 1:
                (pdir / "mva.md").write_text("v1\n", encoding="utf-8")
                (pdir / "wp.yaml").write_text("cut: 0.8\n", encoding="utf-8")
            else:
                (pdir / "mva.md").write_text("v2\n", encoding="utf-8")
        else:
            rel = "e.json" if ctx.node_id == "eff" else "fit.json"
            (pdir / rel).write_text("{}", encoding="utf-8")
        log_passing_run(pdir)
        return AgentResult(success=True, summary="ok", citations=["core §1"])

    def rev(role_prompt, ctx, skills, mcps):
        if ctx.node_id == "mass_model" and not regressed["done"]:
            regressed["done"] = True
            old = time.time() - 20.0
            os.utime(ws / "phases" / "mva" / "wp.yaml", (old, old))
            write_ticket(
                ws, ticket_id="TKT-DOC", source_node="mass_model", target_node="mva",
                severity="low", invalidates_outputs=False, summary="Doc",
            )
            write_review(ws, "mass_model", source_verdict.upper())
            return AgentResult(success=True, summary=f"{source_verdict} with in-place ticket")
        if ctx.node_id == "mva":
            mva_rev_files.extend(ctx.relevant_files)
            mva_rev_prompts.append(ctx.task_prompt)
        write_review(ws, ctx.node_id, "APPROVED", downstream_impact=impact_line)
        return AgentResult(success=True, summary="approved")

    plan = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True)
    assert plan is not None and plan.is_complete()
    assert runs["mva"] == 2 and runs["eff"] == expect_eff_runs
    assert any(p.name == "mva.md" and ".invalidated" in p.parts for p in mva_rev_files)
    if not has_eff:
        assert runs["mass_model"] == 2 and plan.get_node("mass_model").retries == 0
        assert len(mva_rev_prompts) == 2 and "Downstream impact:" not in mva_rev_prompts[-1]


def test_p1a_blinding_redaction_access_and_resume(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    vis_dir, blind_dir, view_dir = tmp_path / "vis", tmp_path / "blind", tmp_path / "view"
    for d in (vis_dir, blind_dir, view_dir):
        d.mkdir()
    mc_file = vis_dir / "mc.root"
    sig_file = blind_dir / "sig_data.root"
    view_file = view_dir / "sideband.root"
    for f in (mc_file, sig_file, view_file):
        f.write_bytes(b"root")

    manifest = AnalysisInput(
        analysis_name="blind_test", goal="Blinded test",
        datasets=[
            DatasetInput(path=str(mc_file), blinded=False),
            DatasetInput(path=str(sig_file), blinded=True, blinded_view=str(view_file)),
        ],
    )
    prof_paths: list[str] = []
    prof_dirs: list[Path] = []
    seen_dirs: dict[str, list[Path]] = {"sel": [], "unblind": [], "result": []}
    seen_prompts: dict[str, str] = {}
    downstream_digests = ["sentinel"]

    def plan_h(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                f"goal: {ctx.goal}\nliterature_queries: []\ncode_archaeology_queries: []\n"
                f"data_profile_request:\n  data_paths: ['{mc_file}', '{sig_file}']\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="plan")
        make_plan(ws, [
            DagNode(id="sel", name="Sel", description="S", deliverables=["sel.json"]),
            DagNode(
                id="unblind", name="Unblind", description="U", depends_on=["sel"],
                deliverables=["fit.json"], human_gate=True, gate_reason="Approve unblinding",
                requires_unblinded_data=True,
            ),
            DagNode(
                id="result", name="Result", description="R",
                depends_on=["unblind"], deliverables=["res.json"],
            ),
        ], analysis_name="blind_test")
        return AgentResult(success=True, summary="synth")

    def prof_h(role_prompt, ctx, skills, mcps):
        prof_paths.extend(ctx.metadata.get("data_paths", []))
        prof_dirs.extend(ctx.metadata.get("data_dirs", []))
        (ws / "DATA_PROFILE.md").write_text("# Profile\nVisible only\n", encoding="utf-8")
        return AgentResult(success=True, summary="profiled")

    base_impl = make_impl(ws, {"sel": "sel.json", "unblind": "fit.json", "result": "res.json"})

    def impl_h(role_prompt, ctx, skills, mcps):
        nonlocal downstream_digests
        seen_dirs[ctx.node_id].extend(ctx.metadata.get("data_dirs", []))
        seen_prompts[ctx.node_id] = ctx.task_prompt
        if ctx.node_id == "result":
            downstream_digests = list(ctx.metadata.get("blinded_digests", []))
        return base_impl(role_prompt, ctx, skills, mcps)

    def rev_h(role_prompt, ctx, skills, mcps):
        b_chk = "PASS" if ctx.node_id == "sel" else None
        write_review(ws, ctx.node_id, "APPROVED", blinding_check=b_chk)
        return AgentResult(success=True, summary="approved")

    eng = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={
            "lead_architect": plan_h, "sub_data_profiler": prof_h,
            "implementer": impl_h, "adversarial_reviewer": rev_h,
        },
    )
    eng.run(goal="g", analysis_input=manifest, planning_only=True)

    snap = load_analysis_input(ws / "ANALYSIS_INPUT.yaml")
    assert snap.datasets[1].path == BLINDED_PATH_PLACEHOLDER
    assert snap.datasets[1].blinded_view == str(view_file)
    assert str(sig_file) not in prof_paths and str(view_file) in prof_paths
    assert blind_dir not in prof_dirs and view_dir in prof_dirs

    cli_res = CliRunner().invoke(
        cli_main, ["run", "--workspace", str(ws), "--adapter", "mock", "--resume"]
    )
    assert cli_res.exit_code != 0 and "--input" in cli_res.output

    plan = eng.run(goal="g", analysis_input=manifest, resume=True)
    assert plan is not None and not plan.is_complete()
    assert blind_dir not in seen_dirs["sel"] and view_dir in seen_dirs["sel"]
    assert str(sig_file) not in seen_prompts["sel"]
    prov_lines = [
        json.loads(ln) for ln in (ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(
        str(sig_file) not in e["data_hashes"] and str(mc_file) in e["data_hashes"]
        for e in prov_lines
    )

    plan2 = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan2 is not None and plan2.is_complete()
    assert blind_dir in seen_dirs["unblind"] and str(sig_file) in seen_prompts["unblind"]
    assert blind_dir in seen_dirs["result"] and downstream_digests == []
    last_prov = json.loads((ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert str(sig_file) in last_prov["data_hashes"]


@pytest.mark.parametrize("trigger", ["hep_run_violation", "reviewer_violation"])
def test_p1a_blinding_guards(tmp_path: Path, trigger: str) -> None:
    ws, blind_dir = tmp_path / "ws", tmp_path / "blind"
    blind_dir.mkdir()
    sig_file = blind_dir / "sig.root"
    sig_file.write_bytes(b"secret")

    if trigger == "hep_run_violation":
        ws_test = tmp_path / "guard_ws"
        (ws_test / "phases" / "a").mkdir(parents=True)
        rc = RunContext(
            repo_root=REPO_ROOT, workspace_dir=ws_test, harnesses_config=mock_harnesses(),
            thresholds_config=ThresholdsConfig(), mcp_config=McpServersConfig(),
        )
        rc.register_data_target(str(sig_file), blinded=True)
        hep_env = build_hep_env(WorkspaceContext(
            goal="g", workspace_dir=ws_test, repo_root=REPO_ROOT,
            role_name="implementer", node_id="a",
            metadata={"blinded_digests": rc.blinded_digests()},
        ), {})
        assert rc.blinded_digests() and str(sig_file) not in hep_env["HEP_BLINDED_DIGESTS"]
        assert "sig.root" not in hep_env["HEP_BLINDED_DIGESTS"]
        rel_sig = os.path.relpath(sig_file, start=ws_test / "phases" / "a")
        assert CliRunner().invoke(run_main, ["cat", rel_sig], env=hep_env).exit_code == 2
        cmd_lines = (ws_test / "phases" / "a" / "commands.jsonl").read_text(encoding="utf-8")
        cmd_rec = json.loads(cmd_lines.splitlines()[-1])
        assert cmd_rec["blinding_violation"] is True

    make_plan(
        ws, [DagNode(id="a", name="A", description="A", deliverables=["out.json"])],
        analysis_name="t",
    )
    manifest = AnalysisInput(goal="g", datasets=[DatasetInput(path=str(sig_file), blinded=True)])
    rev_calls = 0
    base_impl = make_impl(ws, {"a": "out.json"})

    def impl_h(role_prompt, ctx, skills, mcps):
        res = base_impl(role_prompt, ctx, skills, mcps)
        if trigger == "hep_run_violation":
            CliRunner().invoke(run_main, ["cat", str(sig_file)], env=build_hep_env(ctx, {}))
        return res

    def rev_h(role_prompt, ctx, skills, mcps):
        nonlocal rev_calls
        rev_calls += 1
        write_review(ws, "a", "REJECTED", blinding_check="VIOLATION")
        return AgentResult(success=True, summary="rev")

    plan = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={"implementer": impl_h, "adversarial_reviewer": rev_h},
    ).run(goal="g", analysis_input=manifest, resume=True)
    assert plan is not None and plan.get_node("a").status == NodeStatus.HALTED_HUMAN_GATE
    assert not (ws / "provenance.jsonl").exists()
    assert rev_calls == (0 if trigger == "hep_run_violation" else 1)
    last_log = json.loads((ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last_log["tier2_verdict"] == "blinding_violation"


def test_p1a_unblinding_gate_freeze_retry_and_scoped_tickets(tmp_path: Path) -> None:
    ws, blind_dir = tmp_path / "ws", tmp_path / "blind"
    blind_dir.mkdir()
    sig_file = blind_dir / "sig.root"
    sig_file.write_bytes(b"s")
    manifest = AnalysisInput(goal="g", datasets=[DatasetInput(path=str(sig_file), blinded=True)])
    plan_obj = make_plan(ws, [
        DagNode(id="sel", name="Selection", description="S", deliverables=["sel.json"]),
        DagNode(
            id="sensitivity", name="Expected Sensitivity", description="Asimov",
            depends_on=["sel"], deliverables=["expected_limit.json"],
        ),
        DagNode(
            id="unblind", name="Unblind Fit", description="Fit", depends_on=["sensitivity"],
            deliverables=["result.json"], human_gate=True,
            gate_reason="Approve expected sensitivity before unblinding",
            requires_unblinded_data=True,
        ),
    ], analysis_name="t")
    write_ticket(
        ws, ticket_id="TKT-NOTE-001", source_node="sensitivity", target_node="sel",
        severity="low", invalidates_outputs=False, summary="Doc",
    )
    write_ticket(
        ws, ticket_id="TKT-OLD-SELF", source_node="unblind", target_node="unblind",
        severity="low", invalidates_outputs=False, summary="Old",
    )
    for nid, deliv in [("sel", "sel.json"), ("sensitivity", "expected_limit.json")]:
        pdir = ws / "phases" / nid
        pdir.mkdir(parents=True)
        (pdir / deliv).write_text("{}", encoding="utf-8")
        write_review(ws, nid, "APPROVED", blinding_check="PASS")
        plan_obj.get_node(nid).status = NodeStatus.APPROVED
    save_dag_plan(plan_obj, ws / "DAG_PLAN.yaml")

    impl_h = make_impl(
        ws, {"sel": "sel.json", "sensitivity": "expected_limit.json", "unblind": "result.json"}
    )
    rev_unblind = 0

    def rev_h(role_prompt, ctx, skills, mcps):
        nonlocal rev_unblind
        if ctx.node_id == "unblind":
            rev_unblind += 1
            if rev_unblind == 1:
                write_ticket(
                    ws, ticket_id="TKT-INV-002", source_node="unblind", target_node="sensitivity",
                    invalidates_outputs=True, summary="Norm",
                )
                write_review(ws, "unblind", "REGRESSED")
                return AgentResult(success=True, summary="regressed")
        write_review(ws, ctx.node_id, "APPROVED", blinding_check="PASS")
        return AgentResult(success=True, summary="approved")

    progress: list[str] = []
    eng = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={"implementer": impl_h, "adversarial_reviewer": rev_h}, progress=progress.append,
    )
    plan = eng.run(goal="g", analysis_input=manifest, resume=True)
    assert plan is not None and plan.get_node("unblind").status == NodeStatus.HALTED_HUMAN_GATE
    halt_msg = next(ln for ln in progress if "halted at unblinding human_gate" in ln)
    for token in (
        "Approve expected sensitivity before unblinding",
        "phases/sel/REVIEW_sel.md", "phases/sensitivity/REVIEW_sensitivity.md", "TKT-NOTE-001",
        "phases/sensitivity/expected_limit.json",
        "hep-pilot run --resume --approve-gate unblind --input <ANALYSIS_INPUT.yaml>",
    ):
        assert token in halt_msg

    plan_frz = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan_frz is not None
    assert plan_frz.get_node("unblind").status == NodeStatus.HALTED_HUMAN_GATE
    assert (ws / "phases" / "unblind" / "REVIEW_unblind.md").is_file()
    last_log = json.loads((ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last_log["tier2_verdict"] == "post_unblinding_change_requested"
    plan2 = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan2 is not None and plan2.get_node("sensitivity").status == NodeStatus.APPROVED
    assert plan2.get_node("sensitivity").regression_count == 1
    assert plan2.get_node("unblind").regression_count == 0
    assert not list((ws / ".invalidated").glob("*_TKT-OLD-SELF"))
    assert plan2.get_node("unblind").status == NodeStatus.HALTED_HUMAN_GATE
    plan3 = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan3 is not None and plan3.is_complete()

    # Retry at gate with stale REVIEW_<id>.md runs next attempt (Fix #1)
    ws_retry = tmp_path / "ws_retry_gate"
    make_plan(ws_retry, [DagNode(
        id="g", name="Gate", description="G", deliverables=["g.json"],
        human_gate=True, gate_reason="Approve gate", retries=1, last_error="rejected once",
    )])
    write_review(ws_retry, "g", "REJECTED")
    calls = {"n": 0}
    base_g = make_impl(ws_retry, {"g": "g.json"})

    def impl_g(role_prompt, ctx, skills, mcps):
        calls["n"] += 1
        return base_g(role_prompt, ctx, skills, mcps)

    eng_g = make_engine(
        ws_retry, mode="gated",
        thresholds=ThresholdsConfig(
            tier1=Tier1Config(),
            guardrails=GuardrailsConfig(max_retries_per_node=2),
        ),
        handlers={
            "implementer": impl_g,
            "adversarial_reviewer": lambda *a: write_review(ws_retry, "g", "APPROVED")
            and AgentResult(success=True, summary="ok"),
        },
    )
    halted_g = eng_g.run(goal="g", resume=True)
    assert halted_g is not None and halted_g.get_node("g").status == NodeStatus.HALTED_HUMAN_GATE
    assert calls["n"] == 0
    resumed = eng_g.run(goal="g", resume=True, approved_gates={"g"})
    assert resumed is not None and resumed.is_complete()
    assert calls["n"] == 1 and resumed.get_node("g").retries == 1


@pytest.mark.parametrize(
    "case",
    [
        "happy_path", "rollback_not_appended", "with_invalidating_ticket",
        "rollback_with_invalidating_ticket", "gated_halt_and_approve",
    ],
)
def test_p1a_spec_amendments_and_rollbacks(tmp_path: Path, case: str) -> None:
    ws = tmp_path / "ws"
    initial_spec = "# Spec\nInitial assumptions.\n"
    make_plan(ws, [
        DagNode(id="a", name="A", description="A", deliverables=["a.json"]),
        DagNode(id="b", name="B", description="B", depends_on=["a"], deliverables=["b.json"]),
    ], analysis_name="amend_test", spec_text=initial_spec)
    seen_specs_for_b: list[str] = []
    amend_calls, rev_b_calls = 0, 0
    base_impl = make_impl(ws)

    def arch_h(role_prompt, ctx, skills, mcps):
        nonlocal amend_calls
        amend_calls += 1
        assert ctx.pass_name == "amend"
        if case in ("rollback_not_appended", "rollback_with_invalidating_ticket"):
            return AgentResult(success=True, summary="no change")
        (ws / "METHODOLOGY_SPEC.md").write_text(
            initial_spec + "\n## Amendment 1 (b) — Deduplication\nRemove duplicates.\n",
            encoding="utf-8",
        )
        if case in ("happy_path", "gated_halt_and_approve"):
            dag = load_dag_plan(ws / "DAG_PLAN.yaml")
            dag.get_node("a").status = NodeStatus.FAILED
            dag.nodes.append(DagNode(
                id="dedup", name="Dedup", description="D", depends_on=["b"],
                deliverables=["dedup.json"], status=NodeStatus.APPROVED,
            ))
            save_dag_plan(dag, ws / "DAG_PLAN.yaml")
        return AgentResult(success=True, summary="amended", citations=["DATA_PROFILE"])

    def impl_h(role_prompt, ctx, skills, mcps):
        if ctx.node_id == "b":
            spec_f = [f for f in ctx.relevant_files if f.name == "METHODOLOGY_SPEC.md"][0]
            seen_specs_for_b.append(spec_f.read_text(encoding="utf-8"))
        return base_impl(role_prompt, ctx, skills, mcps)

    def rev_h(role_prompt, ctx, skills, mcps):
        nonlocal rev_b_calls
        if ctx.node_id == "b":
            rev_b_calls += 1
            if rev_b_calls == 1:
                if case in ("with_invalidating_ticket", "rollback_with_invalidating_ticket"):
                    write_ticket(
                        ws, ticket_id="TKT-DEDUP-001", source_node="b", target_node="a",
                        invalidates_outputs=True, summary="Dup",
                    )
                write_review(ws, "b", "NEEDS_AMENDMENT")
                return AgentResult(success=True, summary="needs amendment", citations=["ref §2"])
        write_review(ws, ctx.node_id, "APPROVED")
        return AgentResult(success=True, summary="approved")

    eng = make_engine(
        ws, mode="gated" if case == "gated_halt_and_approve" else "autonomous",
        thresholds=ThresholdsConfig(
            tier1=Tier1Config(),
            guardrails=GuardrailsConfig(max_retries_per_node=1, max_spec_amendments=3),
        ),
        handlers={"lead_architect": arch_h, "implementer": impl_h, "adversarial_reviewer": rev_h},
    )

    plan = eng.run(goal="g", resume=True)
    assert plan is not None
    if case == "gated_halt_and_approve":
        assert plan.get_node("b").status == NodeStatus.HALTED_HUMAN_GATE and amend_calls == 0
        plan = eng.run(goal="g", resume=True, approved_gates={"b"})
        assert plan is not None and plan.is_complete() and amend_calls == 1 and rev_b_calls == 2
        return
    assert plan.is_complete()
    if case == "rollback_with_invalidating_ticket":
        assert (ws / "METHODOLOGY_SPEC.md").read_text(encoding="utf-8") == initial_spec
        assert plan.get_node("a").regression_count == 1
        assert list((ws / ".invalidated").glob("*_TKT-DEDUP-001"))
        assert plan.get_node("b").retries == 0
    elif case.startswith("rollback_"):
        assert (ws / "METHODOLOGY_SPEC.md").read_text(encoding="utf-8") == initial_spec
        assert plan.get_node("b").retries == 1
    else:
        assert "## Amendment 1 (b)" in seen_specs_for_b[-1]
        assert list((ws / ".invalidated").glob("*_amendment_b"))
        assert plan.get_node("b").retries == 0
        if case == "happy_path":
            assert "dedup" in [n.id for n in plan.nodes]
            assert plan.get_node("a").status == NodeStatus.APPROVED
        if case == "with_invalidating_ticket":
            assert plan.get_node("a").regression_count == 1
            assert list((ws / ".invalidated").glob("*_TKT-DEDUP-001"))


def test_p1a_amendment_validation_guards(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    assert count_spec_amendments(ws / "missing.md") == 0
    spec_path, dag_path = ws / "METHODOLOGY_SPEC.md", ws / "DAG_PLAN.yaml"
    ok_res = AgentResult(success=True, summary="ok")
    old_spec = "# Spec\n"
    n_a = DagNode(
        id="a", name="A", description="A", deliverables=["a.json"], status=NodeStatus.APPROVED
    )
    n_b = DagNode(id="b", name="B", description="B", depends_on=["a"], deliverables=["b.json"])
    old_by_id = {n.id: n.model_copy(deep=True) for n in (n_a, n_b)}

    def _save(nodes):
        save_dag_plan(DagPlan(analysis_name="t", goal="g", nodes=nodes), dag_path)

    for err_match, setup in [
        ("amend pass failed", lambda: None),
        ("not strictly appended", lambda: spec_path.write_text("# Replaced\n", encoding="utf-8")),
        ("DAG_PLAN.yaml invalid", lambda: dag_path.write_text(":::bad:::\n", encoding="utf-8")),
        ("removed from DAG_PLAN", lambda: _save([n_a])),
        ("Approved node 'a'", lambda: _save([
            DagNode(
                id="a", name="A", description="A", deliverables=["chg.json"],
                status=NodeStatus.APPROVED,
            ),
            n_b,
        ])),
        ("altered human_gate", lambda: _save([
            n_a,
            DagNode(
                id="b", name="B", description="B", depends_on=["a"], deliverables=["b.json"],
                human_gate=True, gate_reason="Approve B",
            ),
        ])),
    ]:
        make_plan(ws, [n_a.model_copy(deep=True), n_b.model_copy(deep=True)], spec_text=old_spec)
        if err_match != "not strictly appended":
            spec_path.write_text(old_spec + "## Amendment 1 (b)\n", encoding="utf-8")
        setup()
        plan_out, err = validate_spec_amendment(
            old_spec=old_spec, spec_path=spec_path, dag_path=dag_path, old_nodes_by_id=old_by_id,
            amend_res=(
                AgentResult(success=False, summary="fail", error="fail")
                if err_match == "amend pass failed" else ok_res
            ),
        )
        assert plan_out is None and err is not None and err_match in err

    spec_path.write_text("# Spec\n## Amendment 1 (a)\n## Amendment 2 (b)\n", encoding="utf-8")
    assert count_spec_amendments(spec_path) == 2

    prof_path = ws / "DATA_PROFILE.md"
    old_prof = "# Profile\nOriginal.\n"
    spec_path.write_text(old_spec + "## Amendment 1 (b)\n", encoding="utf-8")
    _save([n_a, n_b])
    for prof_txt, ok in [
        (old_prof, True),
        (old_prof + "## Data Note\nExtra.\n", True),
        ("# Overwrote\n", False),
    ]:
        prof_path.write_text(prof_txt, encoding="utf-8")
        p_out, err = validate_spec_amendment(
            old_spec=old_spec, spec_path=spec_path, dag_path=dag_path, old_nodes_by_id=old_by_id,
            amend_res=ok_res, old_profile=old_prof, profile_path=prof_path,
        )
        assert (p_out is not None and err is None) if ok else (
            p_out is None and err is not None and "DATA_PROFILE.md was not strictly appended" in err
        )


def test_p1a_post_unblinding_amendment_freeze_and_approve(tmp_path: Path) -> None:
    ws, blind_dir = tmp_path / "ws", tmp_path / "blind"
    blind_dir.mkdir()
    sig_file = blind_dir / "sig.root"
    sig_file.write_bytes(b"s")
    manifest = AnalysisInput(goal="g", datasets=[DatasetInput(path=str(sig_file), blinded=True)])
    initial_spec = "# Spec\nInitial.\n"
    plan_obj = make_plan(ws, [
        DagNode(id="sel", name="Sel", description="S", deliverables=["sel.json"]),
        DagNode(
            id="unblind", name="Unblind", description="U", depends_on=["sel"],
            deliverables=["fit.json"], human_gate=True, gate_reason="Approve unblinding",
            requires_unblinded_data=True,
        ),
    ], analysis_name="freeze_test", spec_text=initial_spec)
    sel_dir = ws / "phases" / "sel"
    sel_dir.mkdir(parents=True)
    (sel_dir / "sel.json").write_text("{}", encoding="utf-8")
    write_review(ws, "sel", "APPROVED", blinding_check="PASS")
    plan_obj.get_node("sel").status = NodeStatus.APPROVED
    save_dag_plan(plan_obj, ws / "DAG_PLAN.yaml")

    rev_unblind = 0
    impl_h = make_impl(ws, {"sel": "sel.json", "unblind": "fit.json"})

    def arch_h(role_prompt, ctx, skills, mcps):
        (ws / "METHODOLOGY_SPEC.md").write_text(
            initial_spec + "\n## Amendment 1 (unblind) — Extra bkg\nAdd bkg.\n", encoding="utf-8",
        )
        return AgentResult(success=True, summary="amended")

    def rev_h(role_prompt, ctx, skills, mcps):
        nonlocal rev_unblind
        if ctx.node_id == "unblind":
            rev_unblind += 1
            if rev_unblind == 1:
                write_review(ws, "unblind", "NEEDS_AMENDMENT")
                return AgentResult(success=True, summary="amend")
        write_review(ws, "unblind", "APPROVED", blinding_check="PASS")
        return AgentResult(success=True, summary="approved")

    eng = make_engine(
        ws, thresholds=ThresholdsConfig(tier1=Tier1Config()),
        handlers={"lead_architect": arch_h, "implementer": impl_h, "adversarial_reviewer": rev_h},
    )
    plan = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan is not None and plan.get_node("unblind").status == NodeStatus.HALTED_HUMAN_GATE
    assert (ws / "phases" / "unblind" / "REVIEW_unblind.md").is_file()
    last_log = json.loads((ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last_log["tier2_verdict"] == "post_unblinding_change_requested"

    plan2 = eng.run(goal="g", analysis_input=manifest, resume=True, approved_gates={"unblind"})
    assert plan2 is not None and plan2.is_complete() and rev_unblind == 2
    assert "## Amendment 1 (unblind)" in (ws / "METHODOLOGY_SPEC.md").read_text(encoding="utf-8")


def test_early_git_init_and_idempotent_init_commit(tmp_path: Path) -> None:
    ws, vis_dir, blind_dir = tmp_path / "ws", tmp_path / "vis", tmp_path / "blind"
    vis_dir.mkdir()
    blind_dir.mkdir()
    mc_file = vis_dir / "mc.root"
    sig_file = blind_dir / "sig_secret.root"
    mc_file.write_bytes(b"mc")
    sig_file.write_bytes(b"sig")
    manifest = AnalysisInput(
        analysis_name="repro_test",
        goal="Measure g",
        datasets=[
            DatasetInput(path=str(mc_file), blinded=False),
            DatasetInput(path=str(sig_file), blinded=True),
        ],
    )
    arch_h, dp_h = _minimal_planning_handlers(
        ws, [DagNode(id="sel", name="Sel", description="S", deliverables=["sel.json"])]
    )
    eng = make_engine(ws, handlers={"lead_architect": arch_h, "sub_data_profiler": dp_h})
    assert eng.run(goal="Measure g", analysis_input=manifest, stop_after="plan") is None

    assert (ws / ".git").is_dir()
    log_subjects = subprocess.run(
        ["git", "-C", str(ws), "log", "--format=%s"], capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert log_subjects == [
        "planning: write RESEARCH_REQUESTS.yaml",
        "init: workspace manifest and environment",
    ]
    assert subprocess.run(
        ["git", "-C", str(ws), "ls-files", "--error-unmatch", "RESEARCH_REQUESTS.yaml"],
        capture_output=True,
        check=False,
    ).returncode == 0
    git_patch = subprocess.run(
        ["git", "-C", str(ws), "log", "-p"], capture_output=True, text=True, check=True,
    ).stdout
    assert "sig_secret.root" not in git_patch

    prov = [
        json.loads(ln)
        for ln in (ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [p["node_id"] for p in prov] == ["init", "planning_plan"]
    assert [p["status"] for p in prov] == ["initialized", "planned"]
    assert prov[0]["orchestrator_version"] and prov[0]["harness_versions"] == {}

    plan = eng.run(goal="Measure g", analysis_input=manifest, resume=True, planning_only=True)
    assert plan is not None
    log_after = subprocess.run(
        ["git", "-C", str(ws), "log", "--format=%s"], capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    assert log_after.count("init: workspace manifest and environment") == 1
    assert log_after.count("planning: write RESEARCH_REQUESTS.yaml") == 1
    assert any(s.startswith("planning: synthesize") for s in log_after)
    assert any(
        "harness_version: mock" in p.read_text(encoding="utf-8")
        for p in (ws / "logs").glob("*.log")
    )


def test_orchestrator_and_harness_versions_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (
        ["git", "init", "-q", str(repo)],
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "--allow-empty", "-q", "-m", "init"],
    ):
        subprocess.run(cmd, check=True, capture_output=True)
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.py"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "-q", "-m", "add tracked"],
        check=True,
        capture_output=True,
    )
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert len(sha) == 40
    assert resolve_orchestrator_version(repo) == sha

    (repo / "tracked.py").write_text("x = 2\n", encoding="utf-8")
    assert resolve_orchestrator_version(repo) == f"{sha}-dirty"

    no_git = tmp_path / "no_git"
    no_git.mkdir()

    def _missing_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(importlib.metadata, "version", _missing_pkg)
    assert resolve_orchestrator_version(no_git) == "unknown"
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.9.1")
    assert resolve_orchestrator_version(no_git) == "0.9.1"

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_cli = bin_dir / "my-claude"
    fake_cli.write_text("#!/usr/bin/env bash\necho 'claude 2.3.4 (test)'\n", encoding="utf-8")
    fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    hcfg = HarnessesConfig(
        roles={
            "lead_architect": RoleHarnessConfig(adapter="claude_code", command="my-claude"),
            "implementer": RoleHarnessConfig(adapter="generic_cli", command="missing-cli-bin"),
        }
    )
    assert resolve_harness_versions(hcfg, override_adapter="mock") == {}
    assert resolve_harness_versions(hcfg) == {
        "missing-cli-bin": "unknown",
        "my-claude": "claude 2.3.4 (test)",
    }

    ws = tmp_path / "ws"
    rc = RunContext(
        repo_root=repo,
        workspace_dir=ws,
        harnesses_config=hcfg,
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
    )
    (ws / "out.json").write_text("{}", encoding="utf-8")
    rc.provenance.commit_phase(
        node_id="n1",
        message="phase n1",
        artifact_paths=[ws / "out.json"],
        data_paths=[],
        command="hep-pilot run",
        status="approved",
    )
    entry = json.loads((ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert entry["orchestrator_version"] == f"{sha}-dirty"
    assert entry["harness_versions"] == {
        "missing-cli-bin": "unknown",
        "my-claude": "claude 2.3.4 (test)",
    }
    log_p = rc.transcript_logger.write_turn(
        node_id="n1",
        role_name="lead_architect",
        adapter_name="claude_code",
        model="sonnet",
        harness_version=rc.harness_version_for("claude_code", "my-claude"),
        success=True,
        summary="ok",
    )
    assert "harness_version: claude 2.3.4 (test)" in log_p.read_text(encoding="utf-8")


def test_plan_step_fails_on_invalid_or_missing_research_requests(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    payload: list[str | None] = [None]

    def arch_h(role_prompt, ctx, skills, mcps):
        req_path = ws / "RESEARCH_REQUESTS.yaml"
        if payload[0] is None:
            if req_path.exists():
                req_path.unlink()
        else:
            req_path.write_text(payload[0], encoding="utf-8")
        return AgentResult(success=True, summary="plan")

    eng = make_engine(ws, handlers={"lead_architect": arch_h})

    # 1. Missing RESEARCH_REQUESTS.yaml fails with ResearchRequestsError (not FileNotFoundError)
    with pytest.raises(ResearchRequestsError, match="not found"):
        eng.run(goal="g", stop_after="plan")

    # 2. Invalid schema (duplicate query ids) fails right after plan step without committing
    payload[0] = (
        "goal: g\nliterature_queries:\n"
        "  - {id: dup, topic: t1, query: a}\n"
        "  - {id: dup, topic: t2, query: b}\n"
    )
    with pytest.raises(ResearchRequestsError, match="Duplicate id"):
        eng.run(goal="g", stop_after="plan")
    assert subprocess.run(
        ["git", "-C", str(ws), "log", "--format=%s"], capture_output=True, text=True, check=True,
    ).stdout.splitlines() == ["init: workspace manifest and environment"]

    # 3. Repairable unquoted `: ` is persisted cleanly on disk and committed
    payload[0] = (
        "goal: g\nmissing_sources:\n  - description: PDG values\n"
        "    hint: PDG Review [expert-prior: verify]\n"
    )
    assert eng.run(goal="g", restart_planning=True, stop_after="plan") is None
    raw_parsed = yaml.safe_load((ws / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8"))
    assert raw_parsed["missing_sources"][0]["hint"] == "PDG Review [expert-prior: verify]"
    assert subprocess.run(
        ["git", "-C", str(ws), "log", "--format=%s"], capture_output=True, text=True, check=True,
    ).stdout.splitlines()[0] == "planning: write RESEARCH_REQUESTS.yaml"


def test_gather_missing_outputs_blocks_and_skips_marker(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    manifest = AnalysisInput(
        analysis_name="t",
        goal="Measure g",
        datasets=[DatasetInput(path="data.root", blinded=False)],
    )
    prompts: dict[str, tuple[str, dict[str, object]]] = {}
    synth_briefs: list[str] = []
    write_expected = [False]

    def arch_h(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "synthesize":
            synth_briefs[:] = [
                p.name for p in ctx.relevant_files if p.parent.name == "research_briefs"
            ]
            (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
            save_dag_plan(
                DagPlan(
                    analysis_name="t",
                    goal=ctx.goal,
                    nodes=[DagNode(id="sel", name="Sel", description="S", deliverables=["s.json"])],
                ),
                ws / "DAG_PLAN.yaml",
            )
            return AgentResult(success=True, summary="synth")
        (ws / "RESEARCH_REQUESTS.yaml").write_text(
            "goal: Measure g\nliterature_queries:\n"
            "  - {id: L1, topic: Sel, query: Q}\n"
            "code_archaeology_queries: []\n"
            "data_profile_request:\n  data_paths: [data.root]\n",
            encoding="utf-8",
        )
        return AgentResult(success=True, summary="plan")

    def scout_h(role_prompt, ctx, skills, mcps):
        prompts["scout"] = (ctx.task_prompt, dict(ctx.metadata))
        if write_expected[0]:
            out = ws / "research_briefs" / "lit_L1.md"
        else:
            out = ws / "workspace" / "research_briefs" / "lit_L1.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("# Brief\n", encoding="utf-8")
        return AgentResult(success=True, summary="lit")

    def dp_h(role_prompt, ctx, skills, mcps):
        prompts["profiler"] = (ctx.task_prompt, dict(ctx.metadata))
        if write_expected[0]:
            (ws / "DATA_PROFILE.md").write_text("# Profile\n", encoding="utf-8")
        return AgentResult(success=True, summary="Should I proceed?")

    eng = make_engine(
        ws,
        handlers={
            "lead_architect": arch_h,
            "sub_literature_scout": scout_h,
            "sub_data_profiler": dp_h,
        },
    )
    with pytest.raises(PlanningBlockedError) as exc_info:
        eng.run(goal="Measure g", analysis_input=manifest, stop_after="gather")
    joined = "\n".join(exc_info.value.blockers)
    assert "research_briefs/lit_L1.md" in joined and "DATA_PROFILE.md" in joined
    assert not (ws / "research_briefs" / ".gather_complete").exists()
    assert prompts["scout"][1]["output_path"] == "research_briefs/lit_L1.md"
    assert "research_briefs/lit_L1.md" in prompts["scout"][0]
    assert prompts["profiler"][1]["output_path"] == "DATA_PROFILE.md"
    assert "DATA_PROFILE.md" in prompts["profiler"][0]

    # Resume once the sub-agents write the expected workspace-relative files.
    write_expected[0] = True
    assert (
        eng.run(goal="Measure g", analysis_input=manifest, resume=True, stop_after="gather")
        is None
    )
    assert (ws / "research_briefs" / ".gather_complete").is_file()

    # Duplicate/stray brief must not be passed to synthesis
    (ws / "research_briefs" / "lit_planning_lit_L1.md").write_text("# Dup\n", encoding="utf-8")
    assert eng.run(goal="Measure g", analysis_input=manifest, resume=True, planning_only=True)
    assert synth_briefs == ["lit_L1.md"]


def test_partial_freshness_and_approve_gate_resets_retries_and_commands(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    make_plan(
        ws, [DagNode(id="mva", name="MVA", description="m", deliverables=["mva.json", "models"])]
    )
    phase = ws / "phases" / "mva"
    (phase / "models").mkdir(parents=True)
    (phase / "models" / "f0.cbm").write_text("m0", encoding="utf-8")
    old = time.time() - 30.0
    os.utime(phase / "models" / "f0.cbm", (old, old))
    os.utime(phase / "models", (old, old))
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    plan.get_node("mva").retries = 2
    save_dag_plan(plan, ws / "DAG_PLAN.yaml")
    (phase / "commands.jsonl").write_text(
        json.dumps({"timestamp": "2026-12-13T00:00:00+00:00", "kind": "run", "exit_code": 1})
        + "\n", encoding="utf-8",
    )
    attempt, base_impl = [0], make_impl(ws, {"mva": "mva.json"})

    def impl_h(*args):
        attempt[0] += 1
        if attempt[0] == 1:
            return AgentResult(success=False, summary="boom", error="boom")
        return base_impl(*args)

    eng = make_engine(ws, mode="gated", handlers={
        "implementer": impl_h,
        "adversarial_reviewer": lambda *a: write_review(ws, "mva", "APPROVED")
        and AgentResult(success=True, summary="approved"),
    })
    halted = eng.run(goal="g", resume=True)
    assert halted is not None and halted.get_node("mva").status == NodeStatus.HALTED_HUMAN_GATE
    assert halted.get_node("mva").retries == 2
    resumed = eng.run(goal="g", resume=True, approved_gates={"mva"})
    assert resumed is not None and resumed.is_complete() and resumed.get_node("mva").retries == 0
    assert any(
        json.loads(ln).get("kind") == "attempt_reset"
        for ln in (phase / "commands.jsonl").read_text(encoding="utf-8").splitlines()
    )


@pytest.mark.parametrize(
    ("fail_role", "expected_status", "expected_impl_calls"),
    [("adversarial_reviewer", NodeStatus.TIER2_REVIEW, 1), ("implementer", NodeStatus.RUNNING, 2)],
)
def test_rate_limit_leaves_inflight_status_and_resumes(
    tmp_path: Path, fail_role: str, expected_status: NodeStatus, expected_impl_calls: int
) -> None:
    ws = tmp_path / "ws"
    make_plan(ws, [DagNode(id="n", name="N", description="n", deliverables=["n.json"])])
    calls = {"implementer": 0, "adversarial_reviewer": 0}
    base_impl = make_impl(ws, {"n": "n.json"})

    def make_role(role: str):
        def _handler(*args):
            calls[role] += 1
            if calls[role] == 1 and role == fail_role:
                return AgentResult(
                    success=False, summary="limit", error="You've hit your 5-hour limit",
                    metadata={"rate_limited": True},
                )
            if role == "implementer":
                return base_impl(*args)
            write_review(ws, "n", "APPROVED")
            return AgentResult(success=True, summary="approved")
        return _handler

    eng = make_engine(ws, mode="autonomous", handlers={
        "implementer": make_role("implementer"),
        "adversarial_reviewer": make_role("adversarial_reviewer"),
    })
    paused = eng.run(goal="g", resume=True)
    assert paused is not None and paused.get_node("n").status == expected_status
    assert paused.get_node("n").retries == 0
    assert load_dag_plan(ws / "DAG_PLAN.yaml").get_node("n").status == expected_status

    resumed = eng.run(goal="g", resume=True)
    assert resumed is not None and resumed.is_complete()
    assert calls["implementer"] == expected_impl_calls
