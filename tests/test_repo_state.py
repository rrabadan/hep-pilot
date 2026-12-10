"""Tests for deterministic reference-repo provenance (REPO_STATE.yaml)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from orchestrator.harness_adapter import AgentResult
from orchestrator.repo_state import capture_repo_state
from orchestrator.schemas import (
    AnalysisInput,
    McpServersConfig,
    ReferenceRepo,
    ThresholdsConfig,
    Tier1Config,
)
from orchestrator.state_machine import OrchestratorEngine
from tests.test_state_machine import _mock_harnesses

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "ref"
    r.mkdir()
    _git(r, "init", "-q", "-b", "feat/x")
    (r / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(r, "add", "a.py")
    _git(r, "commit", "-q", "-m", "init")
    return r


def test_capture_repo_state(repo: Path, tmp_path: Path) -> None:
    clean = capture_repo_state(repo, "feat/x")
    assert clean.error is None and len(clean.commit or "") == 40
    assert clean.ref_matches is True and clean.dirty is False and clean.warnings() == []

    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    dirty = capture_repo_state(repo, "main")
    assert dirty.ref_matches is False and dirty.dirty_files == ["a.py"]
    assert len(dirty.warnings()) == 2

    assert capture_repo_state(tmp_path / "nope").error  # never raises


def test_planning_logs_repo_state_and_gives_it_to_the_archaeologist(
    repo: Path, tmp_path: Path
) -> None:
    ws = tmp_path / "ws"
    seen: list[str] = []

    def arch(role_prompt, ctx, skills, mcps):
        (ws / "RESEARCH_REQUESTS.yaml").write_text(
            "goal: g\\nliterature_queries: []\\ncode_archaeology_queries:\\n"
            f'  - id: sel\\n    feature: f\\n    query: q\\n    repo_url: "{repo}"\\n'
            "    provider: local\\n    ref: feat/x\\n".replace("\\n", "\n"),
            encoding="utf-8",
        )
        return AgentResult(success=True, summary="p1")

    def rea(role_prompt, ctx, skills, mcps):
        seen.append(ctx.task_prompt)
        brief = ws / "research_briefs" / "rea_sel.md"
        brief.parent.mkdir(parents=True, exist_ok=True)
        brief.write_text("# rea\n\nStatus: OK\n", encoding="utf-8")
        return AgentResult(success=True, summary="ok", output_files=[brief])

    engine = OrchestratorEngine(
        repo_root=Path(__file__).resolve().parent.parent,
        workspace_dir=ws,
        harnesses_config=_mock_harnesses(),
        thresholds_config=ThresholdsConfig(tier1=Tier1Config()),
        mcp_config=McpServersConfig(),
        mode="autonomous",
        override_adapter="mock",
        mock_handlers={"lead_architect": arch, "sub_code_archaeologist": rea},
    )
    engine.run(
        goal="g",
        analysis_input=AnalysisInput(
            goal="g", reference_repos=[ReferenceRepo(url=str(repo), provider="local", ref="feat/x")]
        ),
        stop_after="gather",
    )
    commit = capture_repo_state(repo).commit or ""
    assert f"commit {commit[:12]}" in seen[0] and "working tree clean" in seen[0]
    log = (ws / "DECISION_LOG.jsonl").read_text(encoding="utf-8")
    assert "planning_repo_state" in log and commit in log
