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


def _write_manifest(path: Path, *, datasets: bool) -> None:
    lines = ["analysis_name: blk", "goal: Z peak"]
    if datasets:
        lines += ["datasets:", "  - path: data.root"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_missing_datasets_is_not_a_blocker(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=False)
    res = CliRunner().invoke(
        main,
        [
            "run",
            "--input",
            str(manifest),
            "--adapter",
            "mock",
            "--workspace",
            str(ws),
            "--phase0-only",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "no datasets declared" in res.stderr
    assert (ws / "DAG_PLAN.yaml").is_file() and not (ws / "PHASE0_BLOCKERS.md").exists()


def test_phase0_stops_before_synthesis_when_a_brief_is_blocked(tmp_path: Path, monkeypatch) -> None:
    from orchestrator.state_machine import phase0 as p0

    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    orig = p0.brief_is_blocked
    monkeypatch.setattr(
        p0,
        "brief_is_blocked",
        lambda path: "Status: BLOCKED — repo unreadable"
        if path.name.startswith("rea_")
        else orig(path),
    )
    res = CliRunner().invoke(
        main, ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]
    )
    assert res.exit_code == 2
    assert "repo unreadable" in res.stderr
    assert not (ws / "METHODOLOGY_SPEC.md").exists()  # Pass 2 never ran


def test_brief_is_blocked_marker_detection(tmp_path: Path) -> None:
    from orchestrator.state_machine.phase0 import brief_is_blocked

    cases = {
        "# rea brief: x — BLOCKED\n\nbody": True,
        "# Research Brief\n\n- **Status:** BLOCKED — no access\n": True,
        "**Status: BLOCKED — no datasets**\n": True,
        "# Literature Brief\n\nPages read: 7-12\nNo blocked items.\n": False,
        "# Brief\n\nStatus: OK (pinned core reference read; no BLOCKED condition)\n": False,
        "# Brief\n\n**Status:** OK (supersedes the earlier BLOCKED version)\n": False,
        "status: blocked (no repo content read)\n": True,
    }
    for i, (text, expected) in enumerate(cases.items()):
        f = tmp_path / f"b{i}.md"
        f.write_text(text, encoding="utf-8")
        assert (brief_is_blocked(f) is not None) is expected, text


def test_resume_reuses_existing_research_when_plan_is_missing(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]
    assert CliRunner().invoke(main, [*base, "--phase0-only"]).exit_code == 0
    (ws / "DAG_PLAN.yaml").unlink()
    (ws / "METHODOLOGY_SPEC.md").unlink()
    logs_before = len(list((ws / "logs").glob("*.log")))

    res = CliRunner().invoke(main, [*base, "--phase0-only", "--resume"])
    assert res.exit_code == 0, res.output
    assert "reusing existing RESEARCH_REQUESTS.yaml" in res.stderr
    new_logs = sorted((ws / "logs").glob("*.log"))[logs_before:]
    assert len(new_logs) == 1 and "pass2" in new_logs[0].name  # only the synthesis turn ran
    assert (ws / "DAG_PLAN.yaml").is_file()


def test_fresh_phase0_archives_stale_research_instead_of_reusing_it(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]
    assert CliRunner().invoke(main, [*base, "--phase0-only"]).exit_code == 0
    (ws / "RESEARCH_REQUESTS.yaml").write_text("STALE\n", encoding="utf-8")

    res = CliRunner().invoke(main, [*base, "--phase0-only"])  # no --resume: fresh Phase 0
    assert res.exit_code == 0, res.output
    assert "archived" in res.stderr
    archived = list((ws / ".invalidated").glob("*_phase0_rerun/RESEARCH_REQUESTS.yaml"))
    assert archived and archived[0].read_text(encoding="utf-8") == "STALE\n"
    assert (ws / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8") != "STALE\n"


def test_stop_after_pass1_then_resume_runs_fanout_from_edited_requests(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]

    res = CliRunner().invoke(main, [*base, "--stop-after", "pass1"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["stopped_after"] == "pass1"
    assert (ws / "RESEARCH_REQUESTS.yaml").is_file()
    assert not (ws / "research_briefs").exists() and not (ws / "DAG_PLAN.yaml").exists()
    assert len(list((ws / "logs").glob("*.log"))) == 1  # only the Pass 1 turn ran

    req = (ws / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8")
    (ws / "RESEARCH_REQUESTS.yaml").write_text(
        req.replace("goal:", "goal: EDITED", 1), encoding="utf-8"
    )
    res = CliRunner().invoke(main, [*base, "--phase0-only", "--resume"])
    assert res.exit_code == 0, res.output
    assert "skipping Pass 1" in res.stderr and "running the sub-agent fan-out" in res.stderr
    names = [p.name for p in (ws / "logs").glob("*.log")]
    assert sum("pass1" in n for n in names) == 1  # Pass 1 was not repeated
    assert any("pass2" in n for n in names)
    assert (ws / "DAG_PLAN.yaml").is_file()


def test_stop_after_fanout_then_resume_only_runs_pass2(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]
    res = CliRunner().invoke(main, [*base, "--stop-after", "fanout"])
    assert res.exit_code == 0 and json.loads(res.stdout)["stopped_after"] == "fanout"
    assert (ws / "research_briefs" / ".fanout_complete").exists()
    before = set((ws / "logs").glob("*.log"))

    res = CliRunner().invoke(main, [*base, "--phase0-only", "--resume"])
    assert res.exit_code == 0, res.output
    new = set((ws / "logs").glob("*.log")) - before
    assert len(new) == 1 and "pass2" in next(iter(new)).name


def test_resume_rejects_invalid_hand_edited_requests_before_spending(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=True)
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]
    assert CliRunner().invoke(main, [*base, "--stop-after", "pass1"]).exit_code == 0
    (ws / "RESEARCH_REQUESTS.yaml").write_text("literature_queries: not-a-list\n", encoding="utf-8")
    res = CliRunner().invoke(main, [*base, "--resume"])
    assert res.exit_code != 0 and "Invalid Phase 0 input" in res.output
    assert len(list((ws / "logs").glob("*.log"))) == 1
