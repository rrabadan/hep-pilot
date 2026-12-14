import json
import subprocess
from pathlib import Path

from click.testing import CliRunner

from orchestrator.cli import main
from orchestrator.schemas import NodeStatus, load_dag_plan, parse_regression_tickets


def _write_manifest(path: Path, *, datasets: bool) -> None:
    lines = ["analysis_name: blk", "goal: Z peak"]
    if datasets:
        lines += ["datasets:", "  - path: data.root"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_e2e_autonomous_benchmark_with_regression_routing(tmp_path: Path) -> None:
    ws = tmp_path / "smoke_ws"
    res = CliRunner().invoke(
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
    for token in ("Planning", "Tier-1 gate", "REGRESSED", "Run finished"):
        assert token in res.stderr
    assert any((ws / "logs").glob("*.log"))

    for rel in (
        "RESEARCH_REQUESTS.yaml",
        "DATA_PROFILE.md",
        "METHODOLOGY_SPEC.md",
        "DAG_PLAN.yaml",
        "research_briefs/lit_z_mumu_selection.md",
        "research_briefs/lit_z_boson_lineshape.md",
        "research_briefs/rea_muon_sf_and_cuts.md",
    ):
        assert (ws / rel).is_file()

    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert plan.is_complete()
    assert plan.get_node("event_selection").status == NodeStatus.APPROVED
    assert plan.get_node("event_selection").regression_count == 1
    assert plan.get_node("stat_fit").status == NodeStatus.APPROVED
    assert plan.get_node("final_plots").status == NodeStatus.APPROVED

    tickets = parse_regression_tickets(ws / "REGRESSION_TICKETS.md")
    assert len(tickets) == 1
    assert tickets[0].ticket_id == "REG-EVENT-SEL-001"
    assert tickets[0].status == "resolved"
    assert any((ws / ".invalidated").iterdir())

    cutflow = json.loads((ws / "phases" / "event_selection" / "cutflow.json").read_text())
    assert cutflow["mass_window"] == [60.0, 120.0]
    fit_res = json.loads((ws / "phases" / "stat_fit" / "fit_results.json").read_text())
    assert 88.0 <= fit_res["fitted_mZ_gev"] <= 94.0 and fit_res["n_sideband"] > 0
    assert (ws / "phases" / "final_plots" / "m_mumu_distribution.svg").is_file()

    dec_entries = [
        json.loads(line) for line in (ws / "DECISION_LOG.jsonl").read_text().splitlines()
    ]
    verdicts = {e.get("tier2_verdict") or "" for e in dec_entries}
    assert any("regressed->event_selection" in v for v in verdicts)
    assert {"node_started", "tier1_escalate_tier2", "tier2_started"} <= verdicts

    prov_entries = [json.loads(line) for line in (ws / "provenance.jsonl").read_text().splitlines()]
    assert len(prov_entries) >= 4

    git_log = subprocess.run(
        ["git", "-C", str(ws), "log", "--oneline"], capture_output=True, text=True, check=True
    )
    for msg in ("planning", "phase(event_selection)", "phase(stat_fit)", "phase(final_plots)"):
        assert msg in git_log.stdout


def test_e2e_cli_with_input_manifest(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = repo_root / "examples" / "z_mumu_benchmark" / "analysis_input.yaml"
    ws = tmp_path / "manifest_ws"
    res = CliRunner().invoke(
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
    assert json.loads(res.stdout)["complete"] is True
    assert (ws / "ANALYSIS_INPUT.yaml").is_file()
    assert (ws / "INDEXED_REFERENCES.yaml").is_file()
    assert "Planning pre-flight:" in res.stderr
    assert any((ws / "logs").glob("*.log"))


def test_planning_stops_before_synthesis_when_a_brief_is_blocked(
    tmp_path: Path, monkeypatch
) -> None:
    from orchestrator.state_machine import planning as p0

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
    assert not (ws / "METHODOLOGY_SPEC.md").exists()


def test_planning_only_fresh_rerun_archives_and_resumes(tmp_path: Path) -> None:
    ws, manifest = tmp_path / "ws", tmp_path / "in.yaml"
    _write_manifest(manifest, datasets=False)
    runner = CliRunner()
    base = ["run", "--input", str(manifest), "--adapter", "mock", "--workspace", str(ws)]

    res = runner.invoke(main, [*base, "--planning-only"])
    assert res.exit_code == 0, res.output
    assert "no datasets declared" in res.stderr
    assert json.loads(res.stdout)["complete"] is False
    assert (ws / "METHODOLOGY_SPEC.md").is_file() and (ws / "DAG_PLAN.yaml").is_file()
    plan = load_dag_plan(ws / "DAG_PLAN.yaml")
    assert all(n.status == NodeStatus.PENDING for n in plan.nodes)
    assert not (ws / "phases").exists() or not any((ws / "phases").iterdir())

    # Re-running without --resume or --restart-planning must refuse to overwrite
    (ws / "RESEARCH_REQUESTS.yaml").write_text("STALE\n", encoding="utf-8")
    res_refused = runner.invoke(main, [*base, "--planning-only"])
    assert res_refused.exit_code != 0
    assert "--resume" in res_refused.output and "--restart-planning" in res_refused.output
    assert (ws / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8") == "STALE\n"

    # --resume and --restart-planning together are rejected
    res_both = runner.invoke(main, [*base, "--resume", "--restart-planning"])
    assert res_both.exit_code != 0 and "together" in res_both.output

    # --restart-planning archives stale planning files before regenerating
    res = runner.invoke(main, [*base, "--planning-only", "--restart-planning"])
    assert res.exit_code == 0, res.output
    assert "archived" in res.stderr
    archived = list((ws / ".invalidated").glob("*_planning_rerun/RESEARCH_REQUESTS.yaml"))
    assert archived and archived[0].read_text(encoding="utf-8") == "STALE\n"
    assert (ws / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8") != "STALE\n"

    res = runner.invoke(main, [*base, "--resume"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["complete"] is True


def test_stop_after_plan_and_gather_resume_and_validation(tmp_path: Path) -> None:
    runner = CliRunner()
    ws1, manifest1 = tmp_path / "ws1", tmp_path / "in1.yaml"
    _write_manifest(manifest1, datasets=True)
    base1 = ["run", "--input", str(manifest1), "--adapter", "mock", "--workspace", str(ws1)]

    res = runner.invoke(main, [*base1, "--stop-after", "plan"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["stopped_after"] == "plan"
    assert (ws1 / "RESEARCH_REQUESTS.yaml").is_file()
    assert not (ws1 / "research_briefs").exists() and not (ws1 / "DAG_PLAN.yaml").exists()
    assert len(list((ws1 / "logs").glob("*.log"))) == 1
    assert subprocess.run(
        ["git", "-C", str(ws1), "ls-files", "--error-unmatch", "RESEARCH_REQUESTS.yaml"],
        capture_output=True,
        check=False,
    ).returncode == 0
    assert (
        subprocess.run(
            ["git", "-C", str(ws1), "status", "--porcelain", "--", "RESEARCH_REQUESTS.yaml"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        == ""
    )
    assert subprocess.run(
        ["git", "-C", str(ws1), "log", "-1", "--format=%s"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip() == "planning: write RESEARCH_REQUESTS.yaml"
    res_val = runner.invoke(main, ["validate", "--workspace", str(ws1)])
    assert res_val.exit_code == 0, res_val.output
    assert "research_requests" in json.loads(res_val.stdout)

    # Running without --resume must not overwrite the reviewed RESEARCH_REQUESTS.yaml
    res_overwrite = runner.invoke(main, base1)
    assert res_overwrite.exit_code != 0 and "--restart-planning" in res_overwrite.output
    assert len(list((ws1 / "logs").glob("*.log"))) == 1

    # Hand-edited invalid schema fails before spending on resume
    req = (ws1 / "RESEARCH_REQUESTS.yaml").read_text(encoding="utf-8")
    (ws1 / "RESEARCH_REQUESTS.yaml").write_text(
        "literature_queries: not-a-list\n", encoding="utf-8"
    )
    res_bad = runner.invoke(main, [*base1, "--resume"])
    assert res_bad.exit_code != 0 and "Invalid Planning input" in res_bad.output
    assert len(list((ws1 / "logs").glob("*.log"))) == 1

    # Restore and edit goal -> resume skips plan step, runs gather & synthesize
    (ws1 / "RESEARCH_REQUESTS.yaml").write_text(
        req.replace("goal:", "goal: EDITED", 1), encoding="utf-8"
    )
    res = runner.invoke(main, [*base1, "--planning-only", "--resume"])
    assert res.exit_code == 0, res.output
    assert "skipping plan step" in res.stderr and "running the sub-agent gather step" in res.stderr
    names = [p.name for p in (ws1 / "logs").glob("*.log")]
    assert sum("planning_plan" in n for n in names) == 1
    assert any("synthesize" in n for n in names)
    assert (ws1 / "DAG_PLAN.yaml").is_file()

    # Stop after gather, mark DATA_PROFILE.md BLOCKED, resume reruns only blocked turn
    ws2, manifest2 = tmp_path / "ws2", tmp_path / "in2.yaml"
    _write_manifest(manifest2, datasets=True)
    base2 = ["run", "--input", str(manifest2), "--adapter", "mock", "--workspace", str(ws2)]
    assert runner.invoke(main, [*base2, "--stop-after", "gather"]).exit_code == 0
    (ws2 / "research_briefs" / ".gather_complete").unlink()
    (ws2 / "DATA_PROFILE.md").write_text("Status: BLOCKED — data unreadable\n", encoding="utf-8")
    before = {p.name for p in (ws2 / "logs").glob("*.log")}

    res2 = runner.invoke(main, [*base2, "--planning-only", "--resume"])
    assert res2.exit_code == 0, res2.output
    assert "reusing" in res2.stderr and "running 1 again" in res2.stderr
    new = [p.name for p in (ws2 / "logs").glob("*.log") if p.name not in before]
    gathered = [n for n in new if "synthesize" not in n]
    assert len(gathered) == 1 and "planning_data_profile" in gathered[0]
    assert (ws2 / "DAG_PLAN.yaml").is_file()
