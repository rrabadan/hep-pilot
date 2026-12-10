import json
import subprocess
from pathlib import Path

from click.testing import CliRunner

from orchestrator.cli import main
from orchestrator.schemas import NodeStatus, load_dag_plan, parse_regression_tickets


def test_e2e_autonomous_benchmark_with_regression_routing(tmp_path: Path) -> None:
    ws = tmp_path / "smoke_ws"
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "run",
            "--goal",
            "Measure Z -> mu+ mu- invariant mass peak and fiducial cross section",
            "--mode",
            "autonomous",
            "--adapter",
            "mock",
            "--benchmark-defect",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.stdout)
    assert summary["complete"] is True
    assert "Phase 0" in res.stderr
    assert "Tier-1 gate" in res.stderr
    assert "REGRESSED" in res.stderr
    assert "Run finished" in res.stderr
    assert any((ws / "logs").glob("*.log"))

    # Phase 0 artifacts
    assert (ws / "RESEARCH_REQUESTS.yaml").is_file()
    assert (ws / "DATA_PROFILE.md").is_file()
    assert (ws / "METHODOLOGY_SPEC.md").is_file()
    assert (ws / "DAG_PLAN.yaml").is_file()
    assert (ws / "research_briefs" / "lit_z_mumu_selection.md").is_file()
    assert (ws / "research_briefs" / "lit_z_boson_lineshape.md").is_file()
    assert (ws / "research_briefs" / "rea_muon_sf_and_cuts.md").is_file()

    # DAG final states and regression routing evidence
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert plan.is_complete()
    assert plan.get_node("event_selection").status == NodeStatus.APPROVED
    assert plan.get_node("event_selection").regression_count == 1
    assert plan.get_node("stat_fit").status == NodeStatus.APPROVED
    assert plan.get_node("final_plots").status == NodeStatus.APPROVED

    # Regression ticket resolved and archived old artifacts present
    tickets = parse_regression_tickets(ws / "REGRESSION_TICKETS.md")
    assert len(tickets) == 1
    assert tickets[0].ticket_id == "REG-EVENT-SEL-001"
    assert tickets[0].status == "resolved"
    assert any((ws / ".invalidated").iterdir())

    # Deliverables & corrected mass window after re-run
    cutflow = json.loads((ws / "phases" / "event_selection" / "cutflow.json").read_text())
    assert cutflow["mass_window"] == [60.0, 120.0]
    fit_res = json.loads((ws / "phases" / "stat_fit" / "fit_results.json").read_text())
    assert 88.0 <= fit_res["fitted_mZ_gev"] <= 94.0
    assert fit_res["n_sideband"] > 0
    assert (ws / "phases" / "final_plots" / "m_mumu_distribution.svg").is_file()

    # Two-layer observability + git provenance
    dec_entries = [
        json.loads(line) for line in (ws / "DECISION_LOG.jsonl").read_text().splitlines()
    ]
    assert any("regressed->event_selection" in (e.get("tier2_verdict") or "") for e in dec_entries)

    prov_entries = [json.loads(line) for line in (ws / "provenance.jsonl").read_text().splitlines()]
    assert len(prov_entries) >= 4

    span_entries = [
        json.loads(line) for line in (ws / "telemetry_spans.jsonl").read_text().splitlines()
    ]
    assert any(s["attributes"].get("gen_ai.operation.name") == "invoke_agent" for s in span_entries)
    assert any(s["attributes"].get("gen_ai.operation.name") == "chat" for s in span_entries)

    git_log = subprocess.run(
        ["git", "-C", str(ws), "log", "--oneline"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "phase0" in git_log.stdout
    assert "phase(event_selection)" in git_log.stdout
    assert "phase(stat_fit)" in git_log.stdout
    assert "phase(final_plots)" in git_log.stdout


def test_e2e_cli_with_input_manifest(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = repo_root / "examples" / "z_mumu_benchmark" / "analysis_input.yaml"
    ws = tmp_path / "manifest_ws"
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "run",
            "--input",
            str(manifest_path),
            "--mode",
            "autonomous",
            "--adapter",
            "mock",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.stdout)
    assert summary["complete"] is True
    assert (ws / "ANALYSIS_INPUT.yaml").is_file()
    assert (ws / "INDEXED_REFERENCES.yaml").is_file()
    assert "Phase 0 pre-flight:" in res.stderr
    assert any((ws / "logs").glob("*.log"))


def test_e2e_cli_quiet_suppresses_stderr_progress(tmp_path: Path) -> None:
    ws = tmp_path / "quiet_ws"
    runner = CliRunner()
    res = runner.invoke(
        main,
        [
            "run",
            "--goal",
            "Measure Z -> mu+ mu- quiet check",
            "--mode",
            "autonomous",
            "--adapter",
            "mock",
            "--quiet",
            "--workspace",
            str(ws),
        ],
    )
    assert res.exit_code == 0, res.output
    assert res.stderr == ""
    summary = json.loads(res.stdout)
    assert summary["complete"] is True
    assert any((ws / "logs").glob("*.log"))


def test_phase0_only_then_resume(tmp_path: Path) -> None:
    ws = tmp_path / "p0_ws"
    runner = CliRunner()
    base = ["run", "--goal", "Z peak", "--adapter", "mock", "--workspace", str(ws)]
    res = runner.invoke(main, [*base, "--phase0-only"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["complete"] is False
    assert (ws / "METHODOLOGY_SPEC.md").is_file() and (ws / "DAG_PLAN.yaml").is_file()
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert all(n.status == NodeStatus.PENDING for n in plan.nodes)
    assert not (ws / "phases").exists() or not any((ws / "phases").iterdir())

    res = runner.invoke(main, [*base, "--resume"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["complete"] is True
