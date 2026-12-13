"""Workspace environment manager, `hep-run` / `hep-env`, and provenance lock hashing."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from orchestrator.cli import main as cli_main
from orchestrator.environment import (
    EnvironmentManager,
    WorkspaceEnvironmentError,
    add_command,
    detect_manager,
    lock_hash_for,
    resolve_manager,
    run_prefix,
)
from orchestrator.harness_adapter.base import WorkspaceContext, build_hep_env
from orchestrator.hep_run import env_main, run_main
from orchestrator.schemas import (
    AnalysisInput,
    EnvironmentSpec,
    McpServersConfig,
    ThresholdsConfig,
)
from orchestrator.state_machine import GitProvenanceManager, OrchestratorEngine
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.telemetry import ProvenanceLogger
from tests.conftest import REPO_ROOT, mock_harnesses

FAKE_PIXI = """#!/usr/bin/env bash
# Minimal pixi stand-in: `install`/`add` write a lock; `run` execs the trailing command.
cmd="$1"; shift
manifest=""
while [ $# -gt 0 ]; do
  case "$1" in
    --manifest-path) manifest="$2"; shift 2;;
    --locked|--no-progress|--pypi) shift;;
    *) break;;
  esac
done
case "$cmd" in
  install) echo "lock-v1" > "$(dirname "$manifest")/pixi.lock";;
  add) echo "lock-v2 $*" > "$(dirname "$manifest")/pixi.lock";;
  run) exec "$@";;
esac
"""


@pytest.fixture
def fake_pixi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "pixi"
    exe.write_text(FAKE_PIXI, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return exe


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    w = tmp_path / "Zmumu"
    w.mkdir()
    return w


def _last_record(ws: Path) -> dict[str, object]:
    log = ws / "phases" / "fit" / "commands.jsonl"
    return json.loads(log.read_text(encoding="utf-8").splitlines()[-1])


def _hep_env(ws: Path, node: str = "fit", **extra: str) -> dict[str, str]:
    return {"HEP_WORKSPACE": str(ws), "HEP_NODE_ID": node, "HEP_ROLE": "implementer", **extra}


def test_render_pixi_manifest_and_bootstrap_keeps_existing(ws: Path, fake_pixi: Path) -> None:
    spec = EnvironmentSpec(
        manager="pixi",
        dependencies=["python>=3.12,<3.14", "numpy"],
        pypi_dependencies=["uproot>=5"],
    )
    mgr = EnvironmentManager(ws, spec)
    lock = mgr.bootstrap()
    text = mgr.manifest_path.read_text(encoding="utf-8")
    assert 'python = ">=3.12,<3.14"' in text
    assert 'numpy = "*"' in text
    assert 'uproot = ">=5"' in text
    assert lock == lock_hash_for(ws) and lock is not None
    assert detect_manager(ws) == "pixi"

    # An agent-evolved manifest survives a re-bootstrap (resume).
    mgr.manifest_path.write_text(text + 'scipy = "*"\n', encoding="utf-8")
    mgr.bootstrap()
    assert 'scipy = "*"' in mgr.manifest_path.read_text(encoding="utf-8")


def test_bootstrap_requires_binary(ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(WorkspaceEnvironmentError, match="not on PATH"):
        EnvironmentManager(ws, EnvironmentSpec(manager="pixi")).bootstrap()


def test_run_prefix_and_add_command(ws: Path, fake_pixi: Path) -> None:
    assert run_prefix(ws) == []
    EnvironmentManager(ws, EnvironmentSpec(manager="pixi")).bootstrap()
    prefix = run_prefix(ws)
    assert prefix[:2] == ["pixi", "run"] and "--locked" in prefix
    assert add_command(ws, ["scipy"], pypi=True)[-2:] == ["--pypi", "scipy"] or "--pypi" in (
        add_command(ws, ["scipy"], pypi=True)
    )


def test_add_command_without_env_errors(ws: Path) -> None:
    with pytest.raises(WorkspaceEnvironmentError):
        add_command(ws, ["numpy"])


def test_hep_run_runs_in_phase_dir_and_logs(ws: Path) -> None:
    res = CliRunner().invoke(run_main, ["pwd"], env=_hep_env(ws), catch_exceptions=False)
    assert res.exit_code == 0
    rec = _last_record(ws)
    assert rec["argv"] == ["pwd"] and rec["cwd"] == "phases/fit"
    assert rec["exit_code"] == 0 and rec["env_manager"] is None and not rec["timed_out"]


def test_hep_run_timeout_kills_process_group(ws: Path) -> None:
    res = CliRunner().invoke(
        run_main, ["--timeout", "1", "bash", "-c", "sleep 30"], env=_hep_env(ws)
    )
    assert res.exit_code == 124
    rec = _last_record(ws)
    assert rec["timed_out"] is True and rec["duration_seconds"] < 15


def test_hep_run_rejects_node_id_escaping_workspace(ws: Path) -> None:
    res = CliRunner().invoke(run_main, ["pwd"], env=_hep_env(ws, node="../../etc"))
    assert res.exit_code != 0
    assert not (ws.parent.parent / "etc").exists()


def test_hep_run_uses_environment_and_logs_lock_hash(ws: Path, fake_pixi: Path) -> None:
    EnvironmentManager(ws, EnvironmentSpec(manager="pixi")).bootstrap()
    res = CliRunner().invoke(run_main, ["echo", "hi"], env=_hep_env(ws))
    assert res.exit_code == 0  # child output goes straight to the real stdout
    rec = _last_record(ws)
    assert rec["env_manager"] == "pixi" and rec["env_lock_hash"] == lock_hash_for(ws)


def test_hep_env_add_updates_lock(ws: Path, fake_pixi: Path) -> None:
    EnvironmentManager(ws, EnvironmentSpec(manager="pixi")).bootstrap()
    before = lock_hash_for(ws)
    res = CliRunner().invoke(env_main, ["add", "scipy"], env=_hep_env(ws))
    assert res.exit_code == 0
    assert lock_hash_for(ws) != before
    rec = _last_record(ws)
    assert rec["kind"] == "env-add"


def test_build_hep_env(tmp_path: Path) -> None:
    ctx = WorkspaceContext(
        goal="g",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="implementer",
        node_id="fit",
        metadata={"max_command_seconds": 99},
    )
    env = build_hep_env(ctx)
    assert env["HEP_NODE_ID"] == "fit" and env["HEP_MAX_COMMAND_SECONDS"] == "99"
    assert env["HEP_WORKSPACE"] == str(tmp_path.resolve())


def test_provenance_records_lock_hash_and_excludes_env_dirs(ws: Path, fake_pixi: Path) -> None:
    EnvironmentManager(ws, EnvironmentSpec(manager="pixi")).bootstrap()
    (ws / ".pixi").mkdir()
    (ws / ".pixi" / "big.bin").write_text("x", encoding="utf-8")
    prov = GitProvenanceManager(ws, ProvenanceLogger(ws))
    prov.commit_phase(
        node_id="planning",
        message="planning",
        artifact_paths=[],
        data_paths=None,
        command="hep-pilot run",
        status="approved",
    )
    tracked = subprocess.run(
        ["git", "-C", str(ws), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    assert "pixi.toml" in tracked and "pixi.lock" in tracked
    assert not any(t.startswith(".pixi/") for t in tracked)
    entry = json.loads((ws / "provenance.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert entry["env_lock_hash"] == lock_hash_for(ws)


def test_p0_hep_run_prepends_workspace_src_to_pythonpath(ws: Path, monkeypatch) -> None:
    import os

    from orchestrator.hep_run import _run_env

    monkeypatch.setenv("PYTHONPATH", "/existing/lib")
    assert _run_env(ws) is None  # no src/ dir -> env untouched

    src = ws / "src"
    src.mkdir()
    (src / "shared_helper.py").write_text("VALUE = 42\n", encoding="utf-8")
    env_with_src = _run_env(ws)
    assert env_with_src is not None
    assert env_with_src["PYTHONPATH"].split(os.pathsep) == [str(src.resolve()), "/existing/lib"]
    assert os.environ["PYTHONPATH"] == "/existing/lib"

    res = CliRunner().invoke(
        run_main,
        ["python", "-c", "import shared_helper; assert shared_helper.VALUE == 42"],
        env=_hep_env(ws),
    )
    assert res.exit_code == 0


def _touch_bin(bin_dir: Path, name: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe = bin_dir / name
    exe.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


@pytest.mark.parametrize(
    ("bins", "is_mock", "existing_uv", "expected"),
    [
        (["pixi", "uv"], False, False, "pixi"),
        (["uv"], False, False, "uv"),
        ([], False, False, "error"),
        ([], True, False, "none"),
        (["pixi"], False, True, "uv"),
    ],
)
def test_auto_environment_resolution_and_uv_dependencies_guard(
    ws: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bins: list[str],
    is_mock: bool,
    existing_uv: bool,
    expected: str,
) -> None:
    bin_dir = tmp_path / "empty_bin"
    bin_dir.mkdir()
    for name in bins:
        _touch_bin(bin_dir, name)
    monkeypatch.setenv("PATH", str(bin_dir))
    if existing_uv:
        (ws / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")

    spec = EnvironmentSpec()
    assert spec.manager == "auto"
    if expected == "error":
        with pytest.raises(WorkspaceEnvironmentError, match="neither 'pixi' nor 'uv'"):
            resolve_manager(ws, spec, is_mock=is_mock)
    else:
        assert resolve_manager(ws, spec, is_mock=is_mock) == expected

    bad_uv = EnvironmentManager(
        ws, EnvironmentSpec(manager="uv", dependencies=["python>=3.12", "root"])
    )
    with pytest.raises(WorkspaceEnvironmentError, match="pypi_dependencies"):
        bad_uv.render_manifest()


def test_engine_fails_before_planning_when_env_manager_missing(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    hcfg = mock_harnesses()
    hcfg.roles["lead_architect"].adapter = "claude_code"
    llm_calls = 0

    def fail_if_called(*_a, **_kw):
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError("LLM should not be invoked when env manager is missing")

    monkeypatch.setattr(RoleRunner, "invoke", fail_if_called)
    eng = OrchestratorEngine(
        repo_root=REPO_ROOT,
        workspace_dir=ws,
        harnesses_config=hcfg,
        thresholds_config=ThresholdsConfig(),
        mcp_config=McpServersConfig(),
    )

    for kwargs in (
        {"goal": "g"},
        {"goal": "g", "analysis_input": AnalysisInput(goal="g"), "planning_only": True},
        {"goal": "g", "analysis_input": AnalysisInput(goal="g"), "stop_after": "plan"},
    ):
        with pytest.raises(WorkspaceEnvironmentError, match="neither 'pixi' nor 'uv'"):
            eng.run(**kwargs)
    assert llm_calls == 0


def test_cli_default_workspace_derives_from_analysis_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    manifest = tmp_path / "in.yaml"
    manifest.write_text(
        "analysis_name: Z MuMu 2024\ngoal: Measure Z peak\n", encoding="utf-8"
    )

    res_auto = runner.invoke(
        cli_main, ["run", "--input", str(manifest), "--adapter", "mock", "--mode", "gated"]
    )
    assert res_auto.exit_code == 0, res_auto.output
    expected_ws = tmp_path / "workspace" / "Z_MuMu_2024"
    assert (expected_ws / "DAG_PLAN.yaml").is_file()
    assert "--workspace workspace/Z_MuMu_2024" in res_auto.stderr

    custom_ws = tmp_path / "custom_dir"
    res_explicit = runner.invoke(
        cli_main,
        [
            "run", "--input", str(manifest), "--adapter", "mock",
            "--planning-only", "--workspace", str(custom_ws),
        ],
    )
    assert res_explicit.exit_code == 0, res_explicit.output
    assert (custom_ws / "DAG_PLAN.yaml").is_file()

    res_goal = runner.invoke(
        cli_main, ["run", "--goal", "Bare goal", "--adapter", "mock", "--stop-after", "plan"]
    )
    assert res_goal.exit_code == 0, res_goal.output
    assert (tmp_path / "workspace" / "RESEARCH_REQUESTS.yaml").is_file()

    bad_manifest = tmp_path / "bad.yaml"
    bad_manifest.write_text("analysis_name: '..'\ngoal: Bad\n", encoding="utf-8")
    res_bad = runner.invoke(
        cli_main, ["run", "--input", str(bad_manifest), "--adapter", "mock"]
    )
    assert res_bad.exit_code != 0 and "Cannot derive workspace" in res_bad.output
