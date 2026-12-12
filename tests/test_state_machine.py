import json
from pathlib import Path

import pytest

from orchestrator.harness_adapter import AgentResult
from orchestrator.schemas import (
    DagNode,
    DagPlan,
    DatasetInput,
    GuardrailsConfig,
    HarnessesConfig,
    McpServersConfig,
    NodeStatus,
    RegressionTicket,
    RoleHarnessConfig,
    ThresholdsConfig,
    Tier1Config,
    append_regression_ticket,
    load_dag_plan,
)
from orchestrator.state_machine import OrchestratorEngine
from orchestrator.state_machine.prepare import write_library_catalog


def _mock_harnesses() -> HarnessesConfig:
    roles = {
        r: RoleHarnessConfig(
            adapter="mock", model=f"mock-{r}", input_cost_per_1m=1.0, output_cost_per_1m=2.0
        )
        for r in [
            "lead_architect",
            "sub_literature_scout",
            "sub_code_archaeologist",
            "sub_data_profiler",
            "implementer",
            "adversarial_reviewer",
        ]
    }
    return HarnessesConfig(roles=roles)


def test_gated_pause_and_resume_approve_gate(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
        mode="gated",
        override_adapter="mock",
    )
    plan = engine.run(goal="Measure Z -> mu+ mu-")
    assert not plan.is_complete()
    assert plan.get_node("event_selection").status == NodeStatus.APPROVED
    assert plan.get_node("stat_fit").status == NodeStatus.APPROVED
    assert plan.get_node("final_plots").status == NodeStatus.HALTED_HUMAN_GATE

    # Resume and approve final_plots human gate
    engine2 = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
        mode="gated",
        override_adapter="mock",
    )
    plan2 = engine2.run(goal="Measure Z -> mu+ mu-", resume=True, approved_gates={"final_plots"})
    assert plan2.is_complete()
    assert plan2.get_node("final_plots").status == NodeStatus.APPROVED


def test_retry_guardrail_exceeded(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"

    def always_fail(role_prompt, ctx, skills, mcps):
        return AgentResult(success=False, summary="boom", error="synthetic failure")

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(
            guardrails=GuardrailsConfig(max_retries_per_node=1, max_regressions_per_node=2)
        ),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={"implementer": always_fail},
    )
    with pytest.raises(RuntimeError, match="max_retries_per_node"):
        engine.run(goal="Fail test")
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert plan.get_node("event_selection").status == NodeStatus.FAILED


def test_cost_budget_guardrail_exceeded(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"

    def expensive(role_prompt, ctx, skills, mcps):
        out = ws / "RESEARCH_REQUESTS.yaml"
        out.write_text("goal: x\nliterature_queries: []\ncode_archaeology_queries: []\n")
        return AgentResult(success=True, summary="expensive", cost_usd=50.0, output_files=[out])

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(guardrails=GuardrailsConfig(max_total_cost_usd=10.0)),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={"lead_architect": expensive},
    )
    with pytest.raises(RuntimeError, match="max_total_cost_usd|total cost"):
        engine.run(goal="Budget test")


def test_regression_invalidation_archives_downstream(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    seen_tickets: list[str] = []

    def custom_impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "out.txt").write_text(f"ran {ctx.node_id}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        if ctx.node_id == "event_selection":
            seen_tickets.extend(t.ticket_id for t in ctx.open_tickets)
            return AgentResult(
                success=True,
                summary="selected",
                citations=["core §2"],
                metadata={"tier1_confidence_override": 0.95},
            )
        # First run of stat_fit gets escalated to Tier-2
        conf = 0.70 if not seen_tickets else 0.96
        return AgentResult(
            success=True,
            summary="fitted",
            citations=["core §3"],
            metadata={"tier1_confidence_override": conf},
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text("REGRESSED", encoding="utf-8")
        append_regression_ticket(
            RegressionTicket(
                ticket_id="REG-UP-01",
                source_node="stat_fit",
                target_node="event_selection",
                summary="Fix upstream binning",
                requested_fix="Use 2 GeV bins",
            ),
            ws / "REGRESSION_TICKETS.md",
        )
        return AgentResult(success=True, summary="regressed", metadata={"verdict": "regressed"})

    def custom_arch(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="p1")
        (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
        plan = DagPlan(
            analysis_name="reg_test",
            goal="g",
            nodes=[
                DagNode(
                    id="event_selection", name="Sel", description="sel", deliverables=["out.txt"]
                ),
                DagNode(
                    id="stat_fit",
                    name="Fit",
                    description="fit",
                    depends_on=["event_selection"],
                    deliverables=["out.txt"],
                ),
            ],
        )
        from orchestrator.schemas import save_dag_plan

        save_dag_plan(plan, ws / "DAG_PLAN.yaml")
        return AgentResult(success=True, summary="p2")

    def custom_profiler(role_prompt, ctx, skills, mcps):
        (ws / "DATA_PROFILE.md").write_text("# Data\n", encoding="utf-8")
        return AgentResult(success=True, summary="dp")

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={
            "lead_architect": custom_arch,
            "sub_data_profiler": custom_profiler,
            "implementer": custom_impl,
            "adversarial_reviewer": custom_rev,
        },
    )
    plan = engine.run(goal="Regression routing test")
    assert plan.is_complete()
    assert plan.get_node("event_selection").regression_count == 1
    assert "REG-UP-01" in seen_tickets
    invalidated = list((ws / ".invalidated").glob("*REG-UP-01"))
    assert len(invalidated) == 1
    assert (invalidated[0] / "event_selection" / "out.txt").exists()
    assert (invalidated[0] / "stat_fit" / "out.txt").exists()

    prov_entries = [json.loads(line) for line in (ws / "provenance.jsonl").read_text().splitlines()]
    assert len(prov_entries) >= 3


def test_planning_prepare_invokes_agnostic_ingest_tool_stdio_and_http(tmp_path: Path) -> None:
    import base64

    from orchestrator.schemas import (
        AnalysisInput,
        McpServerConfig,
        ReferenceDocument,
        ReferenceSpec,
        load_indexed_references,
    )

    repo_root = Path(__file__).resolve().parent.parent
    local_pdf = tmp_path / "CMS-AN-TEST.pdf"
    pdf_bytes = b"%PDF-1.4\n%%EOF\n"
    local_pdf.write_bytes(pdf_bytes)

    manifest = AnalysisInput(
        analysis_name="ingest_test",
        goal="Test agnostic Planning ingestion",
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
            return {
                "results": [
                    {"source": str(local_pdf), "doc_id": "CMS-AN-TEST.pdf", "status": "indexed"},
                    {"source": "inspire:2643451", "doc_id": "2643451.pdf", "status": "indexed"},
                ]
            }

    # 1. Stdio transport passes local path directly
    stdio_cfg = McpServersConfig(
        mcpServers={
            "knowledgebase": McpServerConfig(
                category="knowledgebase",
                access="read_write",
                transport="stdio",
                command="uv",
                ingest_tool="ingest_documents",
            )
        }
    )
    fake_stdio = FakeMcpClient()
    ws_stdio = tmp_path / "ws_stdio"
    eng_stdio = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws_stdio,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=stdio_cfg,
        override_adapter="mock",
        mcp_client=fake_stdio,  # type: ignore[arg-type]
    )
    eng_stdio.run(goal=manifest.goal, analysis_input=manifest)
    assert len(fake_stdio.calls) == 1
    srv, tool, args = fake_stdio.calls[0]
    assert (srv, tool) == ("knowledgebase", "ingest_documents")
    assert args["documents"][0]["source"] == str(local_pdf.resolve())
    assert "content_base64" not in args["documents"][0]
    assert args["documents"][0]["tags"] == ["core"]
    assert args["documents"][1]["source"] == "inspire:2643451"
    assert args["documents"][1]["tags"] == ["broad", "pdg"]

    idx_refs = load_indexed_references(ws_stdio / "INDEXED_REFERENCES.yaml")
    assert idx_refs.server == "knowledgebase"
    assert [r.doc_id for r in idx_refs.references] == ["CMS-AN-TEST.pdf", "2643451.pdf"]

    # 2. Streamable HTTP transport auto-encodes local PDF as base64
    http_cfg = McpServersConfig(
        mcpServers={
            "remote-kb": McpServerConfig(
                category="knowledgebase",
                access="read_write",
                transport="streamable_http",
                url="https://kb.example.org/mcp",
                ingest_tool="ingest_documents",
            )
        }
    )
    fake_http = FakeMcpClient()
    ws_http = tmp_path / "ws_http"
    eng_http = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws_http,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=http_cfg,
        override_adapter="mock",
        mcp_client=fake_http,  # type: ignore[arg-type]
    )
    eng_http.run(goal=manifest.goal, analysis_input=manifest)
    http_doc0 = fake_http.calls[0][2]["documents"][0]
    assert http_doc0["filename"] == "CMS-AN-TEST.pdf"
    assert base64.b64decode(http_doc0["content_base64"]) == pdf_bytes


def _write_single_node_planning(
    ws: Path, *, nodes: list[DagNode], analysis_name: str = "test_analysis"
):
    from orchestrator.schemas import save_dag_plan

    def arch_handler(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="p1")
        (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
        save_dag_plan(
            DagPlan(analysis_name=analysis_name, goal=ctx.goal, nodes=nodes),
            ws / "DAG_PLAN.yaml",
        )
        return AgentResult(success=True, summary="p2")

    def dp_handler(role_prompt, ctx, skills, mcps):
        (ws / "DATA_PROFILE.md").write_text("# Data\n", encoding="utf-8")
        return AgentResult(success=True, summary="dp")

    return arch_handler, dp_handler


def test_tier2_rejected_verdict_from_review_file_triggers_retry_and_passes_feedback(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    arch_handler, dp_handler = _write_single_node_planning(
        ws,
        nodes=[
            DagNode(
                id="event_selection",
                name="Selection",
                description="select",
                deliverables=["out.txt"],
            )
        ],
    )

    impl_calls: list[dict[str, object]] = []
    rev_attempts = 0

    def custom_impl(role_prompt, ctx, skills, mcps):
        impl_calls.append(
            {
                "retry_feedback": ctx.retry_feedback,
                "relevant_files": list(ctx.relevant_files),
            }
        )
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "out.txt").write_text("result", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"impl attempt {len(impl_calls)}",
            citations=["core §2"],
            metadata={"tier1_confidence_override": 0.70},
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        nonlocal rev_attempts
        rev_attempts += 1
        pdir = ws / "phases" / ctx.node_id
        review_path = pdir / f"REVIEW_{ctx.node_id}.md"
        if rev_attempts == 1:
            review_path.write_text(
                "# Review\n\n- **Verdict**: REJECTED\n- Finding: Bad cut threshold\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="Rejected bad cut", metadata={})
        review_path.write_text(
            "# Review\n\n- **Verdict**: APPROVED\n- Checks: OK\n",
            encoding="utf-8",
        )
        return AgentResult(success=True, summary="Approved", metadata={})

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(
            tier1=Tier1Config(),
            guardrails=GuardrailsConfig(max_retries_per_node=2),
        ),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={
            "lead_architect": arch_handler,
            "sub_data_profiler": dp_handler,
            "implementer": custom_impl,
            "adversarial_reviewer": custom_rev,
        },
    )
    plan = engine.run(goal="Tier-2 verdict retry test")
    assert plan.is_complete()
    assert plan.get_node("event_selection").retries == 1
    assert len(impl_calls) == 2
    assert impl_calls[0]["retry_feedback"] is None
    fb2 = str(impl_calls[1]["retry_feedback"])
    assert "Attempt 2:" in fb2
    assert "REJECTED" in fb2
    assert "REVIEW_event_selection.md" in fb2
    assert (ws / "phases" / "event_selection" / "REVIEW_event_selection.md") in impl_calls[1][
        "relevant_files"
    ]


def test_tier2_missing_verdict_fails_closed(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    arch_handler, dp_handler = _write_single_node_planning(
        ws,
        nodes=[
            DagNode(
                id="event_selection",
                name="Selection",
                description="select",
                deliverables=["out.txt"],
            )
        ],
    )

    def custom_impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "out.txt").write_text("result", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(
            success=True,
            summary="impl",
            citations=["core §2"],
            metadata={"tier1_confidence_override": 0.70},
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# Review\n\nLooks interesting, no explicit verdict line.\n",
            encoding="utf-8",
        )
        return AgentResult(success=True, summary="Ambiguous review", metadata={})

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(
            tier1=Tier1Config(),
            guardrails=GuardrailsConfig(max_retries_per_node=1),
        ),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={
            "lead_architect": arch_handler,
            "sub_data_profiler": dp_handler,
            "implementer": custom_impl,
            "adversarial_reviewer": custom_rev,
        },
    )
    with pytest.raises(RuntimeError, match="max_retries_per_node"):
        engine.run(goal="Missing verdict test")
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert plan.get_node("event_selection").status == NodeStatus.FAILED
    assert "did not emit a valid Verdict" in (plan.get_node("event_selection").last_error or "")


def test_cross_phase_context_handoffs(tmp_path: Path) -> None:
    from orchestrator.schemas import AnalysisInput, ReferenceDocument, ReferenceSpec, save_dag_plan

    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    captured: dict[str, object] = {}

    manifest = AnalysisInput(
        analysis_name="handoff_test",
        goal="Verify cross-phase context handoffs",
        references=ReferenceSpec(
            core=[ReferenceDocument(source="preindexed_core", doc_id="core1")]
        ),
        datasets=[DatasetInput(path="data.root")],
    )

    def arch_handler(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n"
                "data_profile_request:\n  data_paths: [data.root]\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="p1")
        captured["synthesize_relevant"] = [p.name for p in ctx.relevant_files]
        (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
        save_dag_plan(
            DagPlan(
                analysis_name="handoff_test",
                goal=ctx.goal,
                nodes=[
                    DagNode(
                        id="step_a",
                        name="Step A",
                        description="first",
                        deliverables=["a_out.json"],
                    ),
                    DagNode(
                        id="step_b",
                        name="Step B",
                        description="second",
                        depends_on=["step_a"],
                        deliverables=["b_out.json"],
                    ),
                ],
            ),
            ws / "DAG_PLAN.yaml",
        )
        return AgentResult(success=True, summary="p2")

    def dp_handler(role_prompt, ctx, skills, mcps):
        (ws / "DATA_PROFILE.md").write_text("# Data\n", encoding="utf-8")
        return AgentResult(success=True, summary="dp")

    def custom_impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        out_name = "a_out.json" if ctx.node_id == "step_a" else "b_out.json"
        (pdir / out_name).write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        if ctx.node_id == "step_b":
            captured["step_b_impl_relevant"] = list(ctx.relevant_files)
            conf = 0.72  # Trigger Tier-2 reviewer on step_b
        else:
            conf = 0.95
        return AgentResult(
            success=True,
            summary=f"done {ctx.node_id}",
            citations=["core1 §1"],
            metadata={"tier1_confidence_override": conf},
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        captured["step_b_rev_relevant"] = list(ctx.relevant_files)
        captured["step_b_rev_prompt"] = ctx.task_prompt
        captured["step_b_rev_meta"] = dict(ctx.metadata)
        pdir = ws / "phases" / ctx.node_id
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# Review\n\n- **Verdict**: APPROVED\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="ok")

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={
            "lead_architect": arch_handler,
            "sub_data_profiler": dp_handler,
            "implementer": custom_impl,
            "adversarial_reviewer": custom_rev,
        },
    )
    plan = engine.run(goal=manifest.goal, analysis_input=manifest)
    assert plan.is_complete()

    synthesize_rel = captured["synthesize_relevant"]
    assert "ANALYSIS_INPUT.yaml" in synthesize_rel
    assert "INDEXED_REFERENCES.yaml" in synthesize_rel
    assert "RESEARCH_REQUESTS.yaml" in synthesize_rel
    assert "DATA_PROFILE.md" in synthesize_rel

    b_impl_rel = captured["step_b_impl_relevant"]
    assert (ws / "phases" / "step_a" / "a_out.json") in b_impl_rel
    assert (ws / "ANALYSIS_INPUT.yaml") in b_impl_rel
    assert (ws / "INDEXED_REFERENCES.yaml") in b_impl_rel

    b_rev_rel = captured["step_b_rev_relevant"]
    assert (ws / "METHODOLOGY_SPEC.md") in b_rev_rel
    assert (ws / "DATA_PROFILE.md") in b_rev_rel
    assert (ws / "INDEXED_REFERENCES.yaml") in b_rev_rel
    assert (ws / "phases" / "step_b" / "smoke_test.log") in b_rev_rel
    assert (ws / "phases" / "step_a" / "a_out.json") in b_rev_rel
    assert "Tier-1 confidence: 0.72" in str(captured["step_b_rev_prompt"])
    assert captured["step_b_rev_meta"]["tier1_confidence"] == pytest.approx(0.72)


def test_transcripts_and_live_progress_logging(tmp_path: Path) -> None:
    from orchestrator.schemas import save_dag_plan

    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    progress_lines: list[str] = []
    impl_calls = {"n": 0}

    def arch_handler(role_prompt, ctx, skills, mcps):
        if ctx.pass_name == "plan":
            (ws / "RESEARCH_REQUESTS.yaml").write_text(
                "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n"
                "data_profile_request:\n  data_paths: [data.root]\n",
                encoding="utf-8",
            )
            return AgentResult(success=True, summary="p1", input_tokens=50, output_tokens=20)
        (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
        save_dag_plan(
            DagPlan(
                analysis_name="progress_test",
                goal=ctx.goal,
                nodes=[
                    DagNode(
                        id="fit_step",
                        name="Fit Step",
                        description="run fit",
                        deliverables=["out.json"],
                    )
                ],
            ),
            ws / "DAG_PLAN.yaml",
        )
        return AgentResult(success=True, summary="p2", input_tokens=60, output_tokens=30)

    def dp_handler(role_prompt, ctx, skills, mcps):
        (ws / "DATA_PROFILE.md").write_text("# Data\n", encoding="utf-8")
        return AgentResult(success=True, summary="dp", input_tokens=40, output_tokens=10)

    def custom_impl(role_prompt, ctx, skills, mcps):
        impl_calls["n"] += 1
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        if impl_calls["n"] == 1:
            return AgentResult(
                success=False,
                summary="crashed on first try",
                raw_output="partial impl stdout",
                raw_stderr="RuntimeError: bad cut",
                error="bad cut stderr",
                input_tokens=80,
                output_tokens=15,
                cost_usd=0.001,
            )
        (pdir / "out.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(
            success=True,
            summary="fit ok",
            citations=["core1 §1"],
            raw_output="final stdout",
            raw_stderr="",
            input_tokens=90,
            output_tokens=25,
            cost_usd=0.002,
            metadata={"tier1_confidence_override": 0.72},
        )

    def custom_rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# Review\n\n- **Verdict**: APPROVED\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="approved", input_tokens=70, output_tokens=20)

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        progress_callback=progress_lines.append,
        mock_handlers={
            "lead_architect": arch_handler,
            "sub_data_profiler": dp_handler,
            "implementer": custom_impl,
            "adversarial_reviewer": custom_rev,
        },
    )
    plan = engine.run(goal="Test progress and transcripts")
    assert plan.is_complete()

    log_files = sorted((ws / "logs").glob("*.log"))
    # Planning: plan + data_profiler + synthesize (3), DAG: impl fail + impl ok + rev (3) = 6
    assert len(log_files) == 6
    log_texts = [p.read_text(encoding="utf-8") for p in log_files]
    failed_logs = [t for t in log_texts if "success: false" in t]
    assert len(failed_logs) == 1
    assert "RuntimeError: bad cut" in failed_logs[0]
    assert "partial impl stdout" in failed_logs[0]
    assert any("success: true" in t and "final stdout" in t for t in log_texts)

    span_entries = [
        json.loads(line) for line in (ws / "telemetry_spans.jsonl").read_text().splitlines()
    ]
    invoke_spans = [
        s for s in span_entries if s["attributes"].get("gen_ai.operation.name") == "invoke_agent"
    ]
    assert len(invoke_spans) == 6
    for sp in invoke_spans:
        rel_transcript = sp["attributes"].get("hep.agent.transcript")
        assert rel_transcript
        assert (ws / rel_transcript).is_file()

    joined = "\n".join(progress_lines)
    assert all(line.startswith("[") and "Z]" in line[:12] for line in progress_lines)
    assert "Planning: starting" in joined
    assert "Planning gather step:" in joined
    assert "Planning complete:" in joined
    assert "[fit_step] -> implementer" in joined
    assert "FAILED" in joined
    assert "[log: logs/" in joined
    assert "[fit_step] retry 1/" in joined
    assert "[fit_step] Tier-1 gate:" in joined
    assert "[fit_step] APPROVED" in joined
    assert "Run finished: complete=True" in joined


def test_workspace_gitignore_excludes_large_binaries_and_invalidated(tmp_path: Path) -> None:
    import subprocess

    from orchestrator.state_machine import GitProvenanceManager
    from orchestrator.telemetry import ProvenanceLogger

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "run.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "phases" / "step1").mkdir(parents=True)
    (ws / "phases" / "step1" / "cutflow.json").write_text('{"n": 10}\n', encoding="utf-8")

    # Binary/transient files that MUST be ignored by auto-generated .gitignore
    ignored_files = [
        ws / "phases" / "step1" / "skim.root",
        ws / "phases" / "step1" / "events.parquet",
        ws / "phases" / "step1" / "cache.h5",
        ws / "phases" / "step1" / "model.pkl",
        ws / "phases" / "step1" / "arrays.npz",
        ws / "phases" / "step1" / "weights.npy",
        ws / "phases" / "step1" / "__pycache__" / "run.cpython-313.pyc",
        ws / ".invalidated" / "20260101_TICKET1" / "step1" / "old.json",
        ws / ".gemini" / "settings.json",
        ws / "logs" / "0001.log",
    ]
    for path in ignored_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("binary-or-transient", encoding="utf-8")

    mgr = GitProvenanceManager(ws, ProvenanceLogger(ws))
    sha = mgr.commit_phase(
        node_id="step1",
        message="phase(step1): approved",
        artifact_paths=[ws / "phases" / "step1" / "cutflow.json"],
        data_paths=[],
        command="hep-pilot run",
        status="approved",
    )
    assert sha != "uncommitted"
    assert (ws / ".gitignore").is_file()

    ls = subprocess.run(
        ["git", "-C", str(ws), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = set(ls.stdout.splitlines())
    assert ".gitignore" in tracked
    assert "run.py" in tracked
    assert "phases/step1/cutflow.json" in tracked
    for bad in (
        "phases/step1/skim.root",
        "phases/step1/events.parquet",
        "phases/step1/cache.h5",
        "phases/step1/model.pkl",
        "phases/step1/arrays.npz",
        "phases/step1/weights.npy",
        "phases/step1/__pycache__/run.cpython-313.pyc",
        ".invalidated/20260101_TICKET1/step1/old.json",
        ".gemini/settings.json",
        "logs/0001.log",
    ):
        assert bad not in tracked

    # Pre-existing custom .gitignore is preserved untouched
    ws_custom = tmp_path / "ws_custom"
    ws_custom.mkdir()
    custom_gitignore = ws_custom / ".gitignore"
    custom_gitignore.write_text("# custom rules\n*.custom\n", encoding="utf-8")
    GitProvenanceManager(ws_custom, ProvenanceLogger(ws_custom)).ensure_repo()
    assert custom_gitignore.read_text(encoding="utf-8") == "# custom rules\n*.custom\n"


def test_dataset_provenance_hashing_cached_and_preserves_remote_uris(
    monkeypatch, tmp_path: Path
) -> None:
    from orchestrator.state_machine import GitProvenanceManager
    from orchestrator.telemetry import ProvenanceLogger, sha256_file

    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    ws.mkdir()
    local_data = tmp_path / "events.json"
    local_data.write_text('{"events": [1, 2, 3]}', encoding="utf-8")
    remote_uri = "root://eospublic.cern.ch//eos/opendata/cms/z_mumu.root"

    sha_calls: list[Path] = []
    real_sha = sha256_file

    def spy_sha(path: Path) -> str:
        sha_calls.append(path)
        return real_sha(path)

    monkeypatch.setattr("orchestrator.telemetry.sha256_file", spy_sha)

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
    )
    engine.ctx.register_data_target(str(local_data))
    engine.ctx.register_data_target(remote_uri)
    engine.ctx.register_data_target("data/*.root")

    assert remote_uri in engine.ctx.data_paths
    assert str(repo_root / "data/*.root") in engine.ctx.data_paths
    assert local_data in engine.ctx.data_paths

    mgr = GitProvenanceManager(ws, ProvenanceLogger(ws))
    for i in range(2):
        (ws / f"out_{i}.txt").write_text(f"ok {i}", encoding="utf-8")
        mgr.commit_phase(
            node_id=f"n{i}",
            message=f"phase {i}",
            artifact_paths=[],
            data_paths=[local_data, remote_uri],
            command="hep-pilot run",
            status="approved",
        )

    # Local dataset SHA-256 was computed once and reused across both commits
    assert sha_calls == [local_data]

    prov_lines = (ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()
    prov_entries = [json.loads(line) for line in prov_lines]
    assert len(prov_entries) == 2
    for entry in prov_entries:
        assert len(entry["data_hashes"][str(local_data)]) == 64
        assert entry["data_hashes"][remote_uri] == "uri:root"


def test_library_catalog_is_written(tmp_path: Path) -> None:
    import json

    from orchestrator.schemas import McpServerConfig
    from orchestrator.state_machine import OrchestratorEngine

    repo_root = Path(__file__).resolve().parent.parent
    kb = McpServerConfig(
        category="knowledgebase",
        transport="streamable_http",
        url="http://127.0.0.1:1/mcp",
        read_only_tools=["list_documents"],
    )

    class FakeClient:
        def call_tool(self, server, tool, args=None, *, node_id="x"):
            assert tool == "list_documents"
            return json.dumps(
                {
                    "count": 1,
                    "documents": [
                        {
                            "name": "pdg.pdf",
                            "title": "PDG Review",
                            "description": "Particle properties",
                            "pages": 12,
                            "metadata": {"kind": "paper", "year": 2024},
                        }
                    ],
                }
            )

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=tmp_path / "ws",
        harnesses_config=HarnessesConfig(roles={}),
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(mcpServers={"kb": kb}),
        mcp_client=FakeClient(),
        override_adapter="claude_code",
    )
    path, _ = write_library_catalog(engine.ctx)
    text = path.read_text(encoding="utf-8")
    assert "`pdg.pdf` — PDG Review (paper, 2024, 12 pp)" in text


def test_role_skills_exist_on_disk_and_architect_has_planning_skill() -> None:
    from pathlib import Path

    from orchestrator.state_machine import ROLE_CAPABILITIES

    root = Path(__file__).resolve().parents[1]
    for role, caps in ROLE_CAPABILITIES.items():
        assert "final-report" in caps["skills"], role
        for name in caps["skills"]:
            assert (root / "skills" / name / "SKILL.md").is_file(), (role, name)
    assert "research-planning" in ROLE_CAPABILITIES["lead_architect"]["skills"]


def test_data_profiler_is_skipped_when_no_data_paths_requested(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    profiler_calls: list[str] = []

    def arch_handler(role_prompt, ctx, skills, mcps):
        (ws / "RESEARCH_REQUESTS.yaml").write_text(
            "goal: g\nliterature_queries: []\ncode_archaeology_queries: []\n"
            "data_profile_request:\n  notes: no dataset yet\n",
            encoding="utf-8",
        )
        return AgentResult(success=True, summary="p1")

    def dp_handler(role_prompt, ctx, skills, mcps):
        profiler_calls.append(ctx.node_id)
        return AgentResult(success=True, summary="should not run")

    engine = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={"lead_architect": arch_handler, "sub_data_profiler": dp_handler},
    )
    assert engine.run(goal="g", stop_after="gather") is None
    assert profiler_calls == []
    profile = (ws / "DATA_PROFILE.md").read_text(encoding="utf-8")
    assert profile.startswith("Status: BLOCKED —")
    assert "no dataset yet" in profile
    assert not list((ws / "logs").glob("*data_profile*"))


def test_gather_resume_scopes_finished_turns_and_query_matching(tmp_path: Path) -> None:
    from orchestrator.harness_adapter import WorkspaceContext
    from orchestrator.state_machine.context import RunContext
    from orchestrator.state_machine.research import _blocked_outputs, _finished_turns

    ws = tmp_path / "ws"
    ctx = RunContext(
        repo_root=tmp_path,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
    )
    (ws / "DECISION_LOG.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"node_id": "planning_lit_old", "agent_role": "sub_literature_scout"}),
                json.dumps({"node_id": "planning_plan", "agent_role": "lead_architect"}),
                json.dumps({"node_id": "planning_lit_fit", "agent_role": "sub_literature_scout"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert _finished_turns(ctx) == {"planning_lit_fit"}

    briefs = ws / "research_briefs"
    briefs.mkdir(parents=True)
    for name in ("lit_fit.md", "lit_planning_lit_fit.md", "lit_fit_model.md"):
        (briefs / name).write_text("Status: BLOCKED — missing\n", encoding="utf-8")

    tctx = WorkspaceContext(
        goal="g",
        workspace_dir=ws,
        repo_root=tmp_path,
        role_name="sub_literature_scout",
        node_id="planning_lit_fit",
        metadata={"query_id": "fit"},
    )
    assert [p.name for p in _blocked_outputs(ctx, tctx)] == [
        "lit_fit.md",
        "lit_planning_lit_fit.md",
    ]


def _seed_dag(ws: Path, nodes: list[DagNode]) -> None:
    from orchestrator.schemas import save_dag_plan

    ws.mkdir(parents=True, exist_ok=True)
    (ws / "METHODOLOGY_SPEC.md").write_text("# Spec\n", encoding="utf-8")
    save_dag_plan(DagPlan(analysis_name="p0_test", goal="g", nodes=nodes), ws / "DAG_PLAN.yaml")


@pytest.mark.parametrize(
    ("case_name", "inv_flag", "verdict", "target", "expect_target_runs", "expect_desc_runs"),
    [
        ("invalidating_true", True, "regressed", "a", 2, 2),
        ("omitted_flag_fail_safe", None, "regressed", "a", 2, 2),
        ("false_approved_source", False, "approved", "a", 2, 1),
        ("false_regressed_source", False, "regressed", "a", 2, 1),
        ("self_ticket_stays_open", False, "approved", "c", 1, 1),
        ("rejected_without_ticket", None, "rejected", None, 1, 1),
    ],
)
def test_p0_ticket_and_verdict_routing(
    tmp_path: Path,
    case_name: str,
    inv_flag: bool | None,
    verdict: str,
    target: str | None,
    expect_target_runs: int,
    expect_desc_runs: int,
) -> None:
    from orchestrator.schemas import parse_regression_tickets

    # Verify invalidates_outputs parse/format round-trip
    rt_path = tmp_path / "rt.md"
    for tid, flag, expected_eff in [("T1", True, True), ("T2", False, False), ("T3", None, True)]:
        append_regression_ticket(
            RegressionTicket(
                ticket_id=tid,
                source_node="c",
                target_node="a",
                invalidates_outputs=flag,
                summary="s",
            ),
            rt_path,
        )
        parsed = {t.ticket_id: t for t in parse_regression_tickets(rt_path)}
        assert parsed[tid].invalidates_outputs is flag
        assert parsed[tid].effective_invalidates_outputs() is expected_eff

    ws = tmp_path / "ws"
    _seed_dag(
        ws,
        [
            DagNode(id="a", name="A", description="a", deliverables=["a.json"]),
            DagNode(id="b", name="B", description="b", depends_on=["a"], deliverables=["b.json"]),
            DagNode(id="c", name="C", description="c", depends_on=["a"], deliverables=["c.json"]),
        ],
    )
    runs = {"a": 0, "b": 0, "c": 0}
    filed = {"done": False}

    def impl(role_prompt, ctx, skills, mcps):
        runs[ctx.node_id] += 1
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{ctx.node_id}.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        conf = 0.72 if ctx.node_id == "c" else 0.95
        return AgentResult(
            success=True,
            summary="ok",
            citations=["core §1"],
            metadata={"tier1_confidence_override": conf},
        )

    def rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        if not filed["done"]:
            filed["done"] = True
            if target is not None:
                append_regression_ticket(
                    RegressionTicket(
                        ticket_id="TKT-1",
                        source_node=ctx.node_id,
                        target_node=target,
                        severity="low" if inv_flag is False else "high",
                        invalidates_outputs=inv_flag,
                        summary="fix",
                        requested_fix="fix",
                    ),
                    ws / "REGRESSION_TICKETS.md",
                )
            (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
                f"# Review\n\n- **Verdict**: {verdict.upper()}\n", encoding="utf-8"
            )
            return AgentResult(success=True, summary=verdict)
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# Review\n\n- **Verdict**: APPROVED\nDownstream impact: NONE\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="approved")

    plan = OrchestratorEngine(
        repo_root=Path(__file__).resolve().parent.parent,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        override_adapter="mock",
        mock_handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True)

    assert plan is not None and plan.is_complete()
    assert runs["a"] == expect_target_runs
    assert runs["b"] == expect_desc_runs
    if case_name == "false_regressed_source":
        assert runs["c"] == 2 and plan.get_node("c").retries == 0
    elif case_name == "false_approved_source":
        assert runs["c"] == 1
    elif case_name == "self_ticket_stays_open":
        assert runs["c"] == 1
        assert parse_regression_tickets(ws / "REGRESSION_TICKETS.md")[0].status == "open"
    elif case_name == "rejected_without_ticket":
        assert runs["c"] == 2 and plan.get_node("c").retries == 1


def test_p0_full_invalidation_preserves_scripts_resets_gate_and_rejects_noop(
    monkeypatch, tmp_path: Path
) -> None:
    import os
    import time

    from orchestrator.state_machine import regression as reg_mod

    monkeypatch.setattr(reg_mod, "SNAPSHOT_MAX_FILE_BYTES", 100)
    ws = tmp_path / "ws"
    _seed_dag(
        ws,
        [
            DagNode(
                id="a", name="A", description="a", deliverables=["a.json"], human_gate=True
            ),
            DagNode(
                id="b", name="B", description="b", depends_on=["a"], deliverables=["b.json"]
            ),
            DagNode(
                id="c", name="C", description="c", depends_on=["b"], deliverables=["c.json"]
            ),
        ],
    )
    (ws / "phases" / "c").mkdir(parents=True)
    a_calls = {"n": 0}
    regressed = {"done": False}

    def impl(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        if ctx.node_id == "a":
            a_calls["n"] += 1
            if a_calls["n"] == 1:
                (pdir / "script.py").write_text("# working\n", encoding="utf-8")
                (pdir / "a.json").write_text('{"x": 1}', encoding="utf-8")
                (pdir / "big.bin").write_bytes(b"x" * 150)
                (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
            # Second call (no-op): touches nothing!
            return AgentResult(success=True, summary="ran a", citations=["core §1"])
        (pdir / "b.json").write_text('{"y": 2}', encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(
            success=True,
            summary="ran b",
            citations=["core §1"],
            metadata={"tier1_confidence_override": 0.72},
        )

    def rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        if not regressed["done"] and ctx.node_id == "b":
            regressed["done"] = True
            append_regression_ticket(
                RegressionTicket(
                    ticket_id="TKT-FULL",
                    source_node="b",
                    target_node="a",
                    invalidates_outputs=True,
                    summary="fix a",
                ),
                ws / "REGRESSION_TICKETS.md",
            )
            (pdir / "REVIEW_b.md").write_text("# R\n\n- **Verdict**: REGRESSED\n", encoding="utf-8")
            return AgentResult(success=True, summary="regressed")
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# R\n\n- **Verdict**: APPROVED\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="approved")

    repo_root = Path(__file__).resolve().parent.parent
    # Run in gated mode with `a` approved: after `b` invalidates `a`, `a` must halt again!
    plan = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="gated",
        override_adapter="mock",
        mock_handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True, approved_gates={"a"})

    assert plan is not None and not plan.is_complete()
    assert plan.get_node("a").status == NodeStatus.HALTED_HUMAN_GATE
    assert (ws / "phases" / "a" / "script.py").is_file()
    assert not (ws / "phases" / "a" / "REVIEW_a.md").exists()
    assert not (ws / "phases" / "a" / "smoke_test.log").exists()
    snap = next((ws / ".invalidated").glob("*_TKT-FULL/a"))
    assert (snap / "a.json").is_file() and not (snap / "big.bin").exists()
    snap_names = [p.name for p in reg_mod.snapshot_text_files(snap)]
    assert "a.json" in snap_names and "script.py" not in snap_names
    assert reg_mod.latest_phase_snapshot(ws, "c") is None

    # Age `a.json` so a no-op re-run fails Tier-1 freshness check
    old = time.time() - 15.0
    os.utime(ws / "phases" / "a" / "a.json", (old, old))
    plan2 = OrchestratorEngine(
        repo_root=repo_root,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="gated",
        override_adapter="mock",
        mock_handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True, approved_gates={"a"})
    assert plan2.get_node("a").status == NodeStatus.HALTED_HUMAN_GATE
    assert "Stale deliverables" in (plan2.get_node("a").last_error or "")

    # Snapshots older than the newest *_planning_rerun directory are ignored
    (ws / ".invalidated" / "99991231T235958Z_planning_rerun").mkdir()
    assert reg_mod.latest_phase_snapshot(ws, "a") is None
    newer = ws / ".invalidated" / "99991231T235959Z_TKT-NEW" / "a"
    newer.mkdir(parents=True)
    assert reg_mod.latest_phase_snapshot(ws, "a") == newer


@pytest.mark.parametrize(
    ("has_eff", "source_verdict", "impact_line", "expect_eff_runs"),
    [
        (True, "approved", "Downstream impact: NONE", 1),
        (True, "approved", "Downstream impact: CHANGED", 2),
        (True, "approved", "", 2),
        (False, "regressed", "", 0),
    ],
)
def test_p0_inplace_rerun_comparison_and_downstream_impact(
    tmp_path: Path,
    has_eff: bool,
    source_verdict: str,
    impact_line: str,
    expect_eff_runs: int,
) -> None:
    import os
    import time

    ws = tmp_path / "ws"
    nodes = [DagNode(id="mva", name="MVA", description="mva", deliverables=["mva.md", "wp.yaml"])]
    if has_eff:
        nodes.append(
            DagNode(
                id="eff", name="Eff", description="eff", depends_on=["mva"], deliverables=["e.json"]
            )
        )
    nodes.append(
        DagNode(
            id="mass_model",
            name="Mass",
            description="mass",
            depends_on=["mva"],
            deliverables=["fit.json"],
        )
    )
    _seed_dag(ws, nodes)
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
                old = time.time() - 20.0
                os.utime(pdir / "wp.yaml", (old, old))  # aged before re-run!
                meta = {"tier1_confidence_override": 0.95}
            else:
                (pdir / "mva.md").write_text("v2\n", encoding="utf-8")  # wp.yaml untouched -> stale
                meta = {}  # real Tier-1 heuristic must waive freshness & force Tier-2 review
            (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
            return AgentResult(success=True, summary="ok", citations=["core §1"], metadata=meta)
        if ctx.node_id == "eff":
            (pdir / "e.json").write_text('{"r": 0.9}', encoding="utf-8")
            (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
            return AgentResult(
                success=True,
                summary="ok",
                citations=["core §1"],
                metadata={"tier1_confidence_override": 0.95},
            )
        (pdir / "fit.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        conf = 0.72 if not regressed["done"] else 0.95
        return AgentResult(
            success=True,
            summary="ok",
            citations=["core §1"],
            metadata={"tier1_confidence_override": conf},
        )

    def rev(role_prompt, ctx, skills, mcps):
        pdir = ws / "phases" / ctx.node_id
        if ctx.node_id == "mass_model" and not regressed["done"]:
            regressed["done"] = True
            append_regression_ticket(
                RegressionTicket(
                    ticket_id="TKT-DOC",
                    source_node="mass_model",
                    target_node="mva",
                    severity="low",
                    invalidates_outputs=False,
                    summary="Document window",
                ),
                ws / "REGRESSION_TICKETS.md",
            )
            (pdir / "REVIEW_mass_model.md").write_text(
                f"# R\n\n- **Verdict**: {source_verdict.upper()}\n", encoding="utf-8"
            )
            return AgentResult(success=True, summary=f"{source_verdict} with in-place ticket")
        if ctx.node_id == "mva":
            mva_rev_files.extend(ctx.relevant_files)
            mva_rev_prompts.append(ctx.task_prompt)
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            f"# R\n\n- **Verdict**: APPROVED\n{impact_line}\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="approved")

    plan = OrchestratorEngine(
        repo_root=Path(__file__).resolve().parent.parent,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        override_adapter="mock",
        mock_handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True)

    assert plan is not None and plan.is_complete()
    assert runs["mva"] == 2
    assert any(p.name == "mva.md" and ".invalidated" in p.parts for p in mva_rev_files)
    assert runs["eff"] == expect_eff_runs
    if not has_eff:
        assert runs["mass_model"] == 2 and plan.get_node("mass_model").retries == 0
        assert len(mva_rev_prompts) == 1
        assert "Downstream impact:" not in mva_rev_prompts[0]


def test_p0_handoffs_deliverable_dep_review_and_research_briefs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _seed_dag(
        ws,
        [
            DagNode(id="a", name="A", description="a", deliverables=["a.json"]),
            DagNode(id="b", name="B", description="b", depends_on=["a"], deliverables=["b.json"]),
        ],
    )
    (ws / "research_briefs").mkdir()
    (ws / "research_briefs" / "lit_1.md").write_text("# Lit\n", encoding="utf-8")
    seen_b_impl: list[Path] = []
    seen_b_rev: list[Path] = []

    def impl(role_prompt, ctx, skills, mcps):
        if ctx.node_id == "b":
            seen_b_impl.extend(ctx.relevant_files)
        pdir = ws / "phases" / ctx.node_id
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"{ctx.node_id}.json").write_text("{}", encoding="utf-8")
        (pdir / "smoke_test.log").write_text("ok", encoding="utf-8")
        return AgentResult(
            success=True,
            summary="ok",
            citations=["core §1"],
            metadata={"tier1_confidence_override": 0.72},
        )

    def rev(role_prompt, ctx, skills, mcps):
        if ctx.node_id == "b":
            seen_b_rev.extend(ctx.relevant_files)
        pdir = ws / "phases" / ctx.node_id
        (pdir / f"REVIEW_{ctx.node_id}.md").write_text(
            "# R\n\n- **Verdict**: APPROVED\n", encoding="utf-8"
        )
        return AgentResult(success=True, summary="approved")

    plan = OrchestratorEngine(
        repo_root=Path(__file__).resolve().parent.parent,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        override_adapter="mock",
        mock_handlers={"implementer": impl, "adversarial_reviewer": rev},
    ).run(goal="g", resume=True)

    assert plan is not None and plan.is_complete()
    assert (ws / "phases" / "a" / "REVIEW_a.md") in seen_b_impl
    assert (ws / "research_briefs" / "lit_1.md") in seen_b_rev
