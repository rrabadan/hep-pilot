from pathlib import Path

import pytest
import yaml

from orchestrator.schemas import (
    AnalysisInput,
    CodeArchaeologyQuery,
    DagNode,
    DagPlan,
    DataProfileRequest,
    DatasetInput,
    DecisionLogEntry,
    IndexedReference,
    IndexedReferences,
    IngestDocumentItem,
    IngestRequest,
    IngestResponse,
    LiteratureQuery,
    NodeStatus,
    ProvenanceEntry,
    ReferenceDocument,
    ReferenceRepo,
    ReferenceSpec,
    RegressionTicket,
    ResearchRequests,
    ResearchRequestsError,
    append_jsonl,
    append_regression_ticket,
    load_analysis_input,
    load_dag_plan,
    load_indexed_references,
    load_research_requests,
    mark_tickets_resolved,
    parse_blinding_check,
    parse_regression_tickets,
    parse_review_verdict,
    redact_analysis_input,
    save_analysis_input,
    save_dag_plan,
    save_indexed_references,
    save_research_requests,
)


def test_research_requests_roundtrip(tmp_path: Path) -> None:
    req = ResearchRequests(
        goal="Measure Z -> mu+ mu- cross section",
        literature_queries=[
            LiteratureQuery(
                id="q1",
                topic="Selection",
                query="muon cuts",
                pinned_refs=["core_cms_z_mumu_an"],
                required_outputs=["cutflow"],
            )
        ],
        code_archaeology_queries=[
            CodeArchaeologyQuery(id="c1", feature="SF", query="muon_id_sf", target_hints=["sf.h"])
        ],
        data_profile_request=DataProfileRequest(
            data_paths=["data/events.json"], expected_trees=["Events"]
        ),
    )
    out = tmp_path / "RESEARCH_REQUESTS.yaml"
    save_research_requests(req, out)
    loaded = load_research_requests(out)
    assert loaded == req


def test_dag_plan_validation_and_graph_queries(tmp_path: Path) -> None:
    plan = DagPlan(
        analysis_name="test",
        goal="goal",
        nodes=[
            DagNode(id="n1", name="N1", description="d1", depends_on=[]),
            DagNode(id="n2", name="N2", description="d2", depends_on=["n1"]),
            DagNode(id="n3", name="N3", description="d3", depends_on=["n2"]),
        ],
    )
    assert plan.topological_order() == ["n1", "n2", "n3"]
    assert plan.downstream_nodes("n1") == ["n2", "n3"]
    assert [n.id for n in plan.ready_nodes()] == ["n1"]

    out = tmp_path / "DAG_PLAN.yaml"
    save_dag_plan(plan, out)
    loaded = load_dag_plan(out)
    assert loaded.get_node("n2").status == NodeStatus.PENDING


def test_dag_plan_rejects_cycles_and_missing_deps() -> None:
    with pytest.raises(ValueError, match="Cycle detected"):
        DagPlan(
            analysis_name="cyc",
            goal="g",
            nodes=[
                DagNode(id="a", name="A", description="a", depends_on=["b"]),
                DagNode(id="b", name="B", description="b", depends_on=["a"]),
            ],
        )

    with pytest.raises(ValueError, match="unknown node"):
        DagPlan(
            analysis_name="missing",
            goal="g",
            nodes=[DagNode(id="a", name="A", description="a", depends_on=["nope"])],
        )


def test_regression_tickets_parse_append_and_resolve(tmp_path: Path) -> None:
    tickets_path = tmp_path / "REGRESSION_TICKETS.md"
    t1 = RegressionTicket(
        ticket_id="REG-001",
        status="open",
        source_node="stat_fit",
        target_node="event_selection",
        severity="critical",
        summary="Mass window truncated",
        evidence="n_sideband=0",
        requested_fix="Use [60, 120] GeV",
    )
    append_regression_ticket(t1, tickets_path)
    parsed = parse_regression_tickets(tickets_path)
    assert len(parsed) == 1
    assert parsed[0].ticket_id == "REG-001"
    assert parsed[0].status == "open"

    resolved = mark_tickets_resolved("event_selection", tickets_path)
    assert resolved == ["REG-001"]
    assert parse_regression_tickets(tickets_path)[0].status == "resolved"

    cases = [("T1", True, True), ("T2", False, False), ("T3", None, True)]
    for tid, flag, _ in cases:
        append_regression_ticket(
            RegressionTicket(
                ticket_id=tid,
                source_node="c",
                target_node="a",
                invalidates_outputs=flag,
                summary="s",
                requested_fix="f",
            ),
            tickets_path,
        )
    by_id = {t.ticket_id: t for t in parse_regression_tickets(tickets_path)}
    for tid, flag, expected_eff in cases:
        assert by_id[tid].invalidates_outputs is flag
        assert by_id[tid].effective_invalidates_outputs() is expected_eff


def test_jsonl_append_logs(tmp_path: Path) -> None:
    dlog = tmp_path / "DECISION_LOG.jsonl"
    plog = tmp_path / "provenance.jsonl"
    append_jsonl(
        DecisionLogEntry(
            node_id="n1",
            agent_role="implementer",
            proposal="Use 25 GeV muon pT cut",
            alternatives_rejected=["20 GeV"],
            citations=["core_cms_z_mumu_an §2 | Table 1"],
            tier1_confidence=0.95,
            tier2_verdict="auto_approved_tier1",
        ),
        dlog,
    )
    append_jsonl(
        ProvenanceEntry(
            node_id="n1",
            git_commit="abc123",
            data_hashes={"events.json": "deadbeef"},
            artifact_hashes={"cutflow.json": "cafebabe"},
            command="hep-pilot run",
            status="approved",
        ),
        plog,
    )
    assert len(dlog.read_text().splitlines()) == 1
    assert len(plog.read_text().splitlines()) == 1


def test_analysis_input_and_indexed_references_roundtrip(tmp_path: Path) -> None:
    manifest = AnalysisInput(
        analysis_name="zmm_run3",
        goal="Measure Z -> mu+ mu-",
        references=ReferenceSpec(
            core=[ReferenceDocument(source="notes/CMS-AN.pdf", tags=["zmm"])],
            broad=[ReferenceDocument(source="inspire:2643451", doc_id="pdg_2024")],
        ),
        reference_repos=[
            ReferenceRepo(
                url="https://gitlab.cern.ch/cms/zmm",
                provider="gitlab",
                ref="v1.2.0",
                focus=["selection/"],
            )
        ],
        datasets=[DatasetInput(path="/eos/cms/data.root", tree="Events")],
    )
    in_path = tmp_path / "ANALYSIS_INPUT.yaml"
    save_analysis_input(manifest, in_path)
    assert load_analysis_input(in_path) == manifest

    cq = CodeArchaeologyQuery(
        id="c1",
        feature="SF",
        query="muon sf",
        repo_url="https://gitlab.cern.ch/cms/zmm",
        provider="gitlab",
        ref="v1.2.0",
        focus=["selection/"],
    )
    assert cq.ref == "v1.2.0"

    idx = IndexedReferences(
        server="knowledgebase",
        references=[
            IndexedReference(
                source="notes/CMS-AN.pdf",
                tier="core",
                doc_id="CMS-AN.pdf",
                status="indexed",
                sha256="deadbeef",
            )
        ],
    )
    idx_path = tmp_path / "INDEXED_REFERENCES.yaml"
    save_indexed_references(idx, idx_path)
    assert load_indexed_references(idx_path) == idx


def test_ingest_wire_contract_serialization_and_parsing() -> None:
    req = IngestRequest(
        documents=[
            IngestDocumentItem(source="inspire:2643451", tags=["broad", "pdg"]),
            IngestDocumentItem(
                source="./papers/CMS-AN.pdf",
                filename="CMS-AN.pdf",
                content_base64="JVBERi0=",
                tags=["core"],
                kind="internal_note",
                force=True,
            ),
        ]
    )
    payload = req.model_dump(mode="json", exclude_none=True)
    assert payload == {
        "documents": [
            {"source": "inspire:2643451", "tags": ["broad", "pdg"], "force": False},
            {
                "source": "./papers/CMS-AN.pdf",
                "filename": "CMS-AN.pdf",
                "content_base64": "JVBERi0=",
                "tags": ["core"],
                "kind": "internal_note",
                "force": True,
            },
        ]
    }

    parsed = IngestResponse.model_validate(
        {
            "results": [
                {"doc_id": "2643451.pdf", "status": "already_indexed", "chunks": 18},
                {"status": "error", "error": "Invalid PDF"},
            ],
            "backend": "vector_rag",
        }
    )
    assert len(parsed.results) == 2
    assert parsed.results[0].doc_id == "2643451.pdf"
    assert parsed.results[0].status == "already_indexed"
    assert parsed.results[0].model_extra == {"chunks": 18}
    assert parsed.results[1].doc_id is None
    assert parsed.results[1].error == "Invalid PDF"
    assert parsed.model_extra == {"backend": "vector_rag"}


def test_parse_review_verdict_variants(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    assert parse_review_verdict(missing) is None

    review = tmp_path / "REVIEW_node.md"
    cases = [
        ("# Review\n\n- **Verdict**: APPROVED\n", "approved"),
        ("# Review\n\n- **Verdict:** REJECTED\n", "rejected"),
        ("# Review\n\n* **Verdict**: `REGRESSED`\n", "regressed"),
        ("# Review\n\nVerdict: **FAILED**\n", "failed"),
        ("## Verdict: RETRY\n- Details\n", "retry"),
        ("# Review\n\nNo decision line here.\n", None),
    ]
    for content, expected in cases:
        review.write_text(content, encoding="utf-8")
        assert parse_review_verdict(review) == expected


def test_load_research_requests_repairs_unquoted_colon_in_free_text(tmp_path) -> None:
    from orchestrator.schemas import load_research_requests

    f = tmp_path / "RESEARCH_REQUESTS.yaml"
    f.write_text(
        "goal: g\nmissing_sources:\n  - description: PDG values\n    reason: none listed\n"
        "    hint: PDG Review [expert-prior: verify]\n",
        encoding="utf-8",
    )
    req = load_research_requests(f)
    assert req.missing_sources[0].hint == "PDG Review [expert-prior: verify]"

    req_persisted = load_research_requests(f, persist_repair=True)
    assert req_persisted.missing_sources[0].hint == "PDG Review [expert-prior: verify]"
    assert yaml.safe_load(f.read_text(encoding="utf-8"))["missing_sources"][0]["hint"] == (
        "PDG Review [expert-prior: verify]"
    )


def test_load_research_requests_rejects_missing_bad_or_duplicate_ids(tmp_path: Path) -> None:
    with pytest.raises(ResearchRequestsError, match="not found"):
        load_research_requests(tmp_path / "missing.yaml")

    bad = tmp_path / "RESEARCH_REQUESTS.yaml"
    for content, match in (
        ("- just a list\n", "YAML mapping"),
        ("goal: '   '\n", "non-empty"),
        (
            "goal: g\nliterature_queries:\n"
            "  - {id: q1, topic: t1, query: x}\n"
            "  - {id: q1, topic: t2, query: y}\n",
            "Duplicate id",
        ),
        (
            "goal: g\ncode_archaeology_queries:\n"
            "  - {id: c1, feature: f1, query: x}\n"
            "  - {id: c1, feature: f2, query: y}\n",
            "Duplicate id",
        ),
    ):
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ResearchRequestsError, match=match):
            load_research_requests(bad)


def test_p1a_blinding_schema_validation(tmp_path: Path) -> None:
    # 1. requires_unblinded_data without own human_gate, missing gate_reason, or post-unblinding
    # analysis nodes are rejected
    with pytest.raises(ValueError, match="human_gate=True"):
        DagPlan(
            analysis_name="t",
            goal="g",
            nodes=[
                DagNode(
                    id="gate", name="G", description="G", human_gate=True, gate_reason="Approve"
                ),
                DagNode(
                    id="unblind",
                    name="U",
                    description="U",
                    depends_on=["gate"],
                    requires_unblinded_data=True,
                ),
            ],
        )
    for bad_reason in (None, "   "):
        with pytest.raises(ValueError, match="gate_reason"):
            DagPlan(
                analysis_name="t",
                goal="g",
                nodes=[
                    DagNode(
                        id="gate",
                        name="G",
                        description="G",
                        human_gate=True,
                        gate_reason=bad_reason,
                    )
                ],
            )
    for bad_nodes in (
        [
            DagNode(
                id="unblind",
                name="U",
                description="U",
                human_gate=True,
                gate_reason="Unblind",
                requires_unblinded_data=True,
            ),
            DagNode(id="systematics", name="S", description="S", depends_on=["unblind"]),
            DagNode(id="result", name="R", description="R", depends_on=["systematics"]),
        ],
        [
            DagNode(
                id="unblind",
                name="U",
                description="U",
                human_gate=True,
                gate_reason="Unblind",
                requires_unblinded_data=True,
            ),
            DagNode(id="result", name="R", description="R", depends_on=["unblind"]),
            DagNode(id="extra", name="E", description="E", depends_on=["result"]),
        ],
    ):
        with pytest.raises(ValueError, match="terminal 'result'"):
            DagPlan(analysis_name="t", goal="g", nodes=bad_nodes)

    # 2. blinded_view without blinded=True is rejected; relative blinded paths are rejected
    with pytest.raises(ValueError, match="blinded=True"):
        DatasetInput(path="/tmp/mc.root", blinded=False, blinded_view="/tmp/sb.root")
    with pytest.raises(ValueError, match="absolute"):
        DatasetInput(path="data/sig.root", blinded=True)
    with pytest.raises(ValueError, match="absolute"):
        DatasetInput(path="/tmp/sig.root", blinded=True, blinded_view="data/sb.root")
    assert DatasetInput(path="<blinded>", blinded=True).path == "<blinded>"
    assert DatasetInput(path="root://eos.cern.ch//store/sig.root", blinded=True).blinded is True

    # 3. Blinded dataset sharing a directory with visible dataset or blinded_view is rejected
    shared = tmp_path / "shared"
    shared.mkdir()
    with pytest.raises(ValueError, match="separate directory"):
        AnalysisInput(
            goal="g",
            datasets=[
                DatasetInput(path=str(shared / "mc.root"), blinded=False),
                DatasetInput(path=str(shared / "sig.root"), blinded=True),
            ],
        )
    with pytest.raises(ValueError, match="separate directory"):
        AnalysisInput(
            goal="g",
            datasets=[
                DatasetInput(
                    path=str(shared / "sig.root"),
                    blinded=True,
                    blinded_view=str(shared / "sb.root"),
                )
            ],
        )
    # Blinded file nested under a visible directory is also rejected
    nested = shared / "sub"
    nested.mkdir()
    with pytest.raises(ValueError, match="separate directory"):
        AnalysisInput(
            goal="g",
            datasets=[
                DatasetInput(path=str(shared), blinded=False),
                DatasetInput(path=str(nested / "sig.root"), blinded=True),
            ],
        )

    # 4. Separate directories & placeholder "<blinded>" succeed; no blinded dataset unchanged
    vis_dir = tmp_path / "vis"
    blind_dir = tmp_path / "blind"
    view_dir = tmp_path / "view"
    for d in (vis_dir, blind_dir, view_dir):
        d.mkdir()
    ok = AnalysisInput(
        goal="g",
        datasets=[
            DatasetInput(path=str(vis_dir / "mc.root"), blinded=False),
            DatasetInput(
                path=str(blind_dir / "sig.root"),
                blinded=True,
                blinded_view=str(view_dir / "sb.root"),
            ),
        ],
    )
    assert len(ok.datasets) == 2
    plain = AnalysisInput(goal="g", datasets=[DatasetInput(path=str(vis_dir / "mc.root"))])
    assert plain.datasets[0].blinded is False

    # 4b. Derived unblinded state propagates to descendants without requiring extra human_gate
    derived_dag = DagPlan(
        analysis_name="d",
        goal="g",
        nodes=[
            DagNode(id="sel", name="Sel", description="S"),
            DagNode(id="systematics", name="Syst", description="Sy", depends_on=["sel"]),
            DagNode(
                id="unblind",
                name="Unblind",
                description="U",
                depends_on=["systematics"],
                human_gate=True,
                gate_reason="Approve pre-unblinding systematics before unblinding",
                requires_unblinded_data=True,
            ),
            DagNode(id="result", name="Result", description="R", depends_on=["unblind"]),
        ],
    )
    assert derived_dag.is_unblinded_node("sel") is False
    assert derived_dag.is_unblinded_node("unblind") is True
    assert derived_dag.is_unblinded_node("result") is True

    # 5. Verdict NEEDS_AMENDMENT / NEEDS AMENDMENT and Blinding check parsing
    rev = tmp_path / "REVIEW_x.md"
    rev.write_text("- **Verdict**: NEEDS AMENDMENT\n- **Blinding check**: PASS\n", encoding="utf-8")
    assert parse_review_verdict(rev) == "needs_amendment"
    assert parse_blinding_check(rev) == "pass"
    rev.write_text("Verdict: NEEDS_AMENDMENT\nBlinding check: `VIOLATION`\n", encoding="utf-8")
    assert parse_review_verdict(rev) == "needs_amendment"
    assert parse_blinding_check(rev) == "violation"


def test_awaiting_job_ready_exclusion_and_blinded_aliases(tmp_path: Path) -> None:
    plan = DagPlan(
        analysis_name="jobs",
        goal="g",
        nodes=[
            DagNode(id="a", name="A", description="A", status=NodeStatus.AWAITING_JOB),
            DagNode(id="b", name="B", description="B", depends_on=["a"]),
            DagNode(id="c", name="C", description="C"),
        ],
    )
    assert [n.id for n in plan.ready_nodes()] == ["c"]

    with pytest.raises(ValueError, match="only valid when blinded=True"):
        DatasetInput(path="/data/vis.root", aliases=["/data/alias.root"], blinded=False)
    with pytest.raises(ValueError, match="without wildcards"):
        DatasetInput(path="root://xrd.example.org//store/Run2024*", blinded=True)
    with pytest.raises(ValueError, match="without wildcards"):
        DatasetInput(
            path="root://xrd.example.org//store/Run2024C",
            aliases=["root://eos.example.org//eos/Run2024*"],
            blinded=True,
        )
    with pytest.raises(ValueError, match="absolute path"):
        DatasetInput(
            path="root://xrd.example.org//store/Run2024C",
            aliases=["relative/mount/dir"],
            blinded=True,
        )

    mount_dir = tmp_path / "eos_mount"
    mount_dir.mkdir()
    manifest = AnalysisInput(
        goal="g",
        datasets=[
            DatasetInput(
                path="root://cms-xrd-global.cern.ch//store/data/Run2024C",
                aliases=["root://eoscms.cern.ch//eos/cms/store/data/Run2024C", str(mount_dir)],
                blinded=True,
            )
        ],
    )
    redacted = redact_analysis_input(manifest)
    assert redacted.datasets[0].path == "<blinded>"
    assert redacted.datasets[0].aliases == ["<blinded>", "<blinded>"]
