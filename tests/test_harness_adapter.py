import json
from pathlib import Path
from unittest.mock import MagicMock

from orchestrator.harness_adapter import (
    AgentResult,
    ClaudeCodeAdapter,
    GenericCLIAdapter,
    MockAdapter,
    WorkspaceContext,
    create_adapter,
)
from orchestrator.schemas import McpServerConfig, RoleHarnessConfig


def test_claude_code_adapter_command_and_json_parse(monkeypatch, tmp_path: Path) -> None:
    cfg = RoleHarnessConfig(
        adapter="claude_code",
        model="claude-sonnet-4-20250514",
        command="claude",
        input_cost_per_1m=3.0,
        output_cost_per_1m=15.0,
    )
    adapter = ClaudeCodeAdapter(cfg)

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    fake_proc = MagicMock(
        returncode=0,
        stdout=json.dumps(
            {
                "result": "Done",
                "is_error": False,
                "total_cost_usd": 0.042,
                "usage": {"input_tokens": 1000, "output_tokens": 500},
            }
        ),
        stderr="",
    )
    captured_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return fake_proc

    monkeypatch.setattr("subprocess.run", fake_run)

    ctx = WorkspaceContext(
        goal="Test goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="implementer",
        node_id="event_selection",
    )
    res = adapter.run_agent(
        "System role prompt",
        ctx,
        [tmp_path / "skills" / "hep-stat-validation" / "SKILL.md"],
        {
            "experiment-compute": McpServerConfig(
                category="compute",
                access="read_write",
                command="compute-mcp",
                args=[],
            )
        },
    )
    assert res.success is True
    assert res.input_tokens == 1000
    assert res.output_tokens == 500
    assert res.cost_usd == 0.042
    assert "--output-format" in captured_cmd
    assert "--mcp-config" in captured_cmd
    assert "--append-system-prompt" in captured_cmd


def test_claude_code_adapter_missing_binary(monkeypatch, tmp_path: Path) -> None:
    cfg = RoleHarnessConfig(adapter="claude_code", command="nonexistent-claude")
    adapter = ClaudeCodeAdapter(cfg)
    monkeypatch.setattr("shutil.which", lambda name: None)
    ctx = WorkspaceContext(
        goal="g", workspace_dir=tmp_path, repo_root=tmp_path, role_name="implementer"
    )
    res = adapter.run_agent("role", ctx, [], {})
    assert res.success is False
    assert "Missing CLI executable" in (res.error or "")


def test_generic_cli_adapter_stdin_mode(monkeypatch, tmp_path: Path) -> None:
    cfg = RoleHarnessConfig(
        adapter="generic_cli",
        model="gemini-2.5-pro",
        command="gemini",
        args_template=["--model", "{model}"],
        prompt_mode="stdin",
    )
    adapter = GenericCLIAdapter(cfg)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gemini")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["input"] = kwargs.get("input")
        return MagicMock(returncode=0, stdout="Reviewed OK", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    ctx = WorkspaceContext(
        goal="Test goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="adversarial_reviewer",
    )
    res = adapter.run_agent("Reviewer prompt", ctx, [], {})
    assert res.success is True
    assert seen["cmd"] == ["gemini", "--model", "gemini-2.5-pro"]
    assert "Reviewer prompt" in seen["input"]


def test_mock_adapter_and_factory(tmp_path: Path) -> None:
    cfg = RoleHarnessConfig(adapter="mock", model="mock-1")
    called = []

    def handler(role_prompt, ctx, skills, mcps):
        called.append(ctx.role_name)
        return AgentResult(success=True, summary="custom handler")

    adapter = create_adapter("lead_architect", cfg, mock_handler=handler)
    assert isinstance(adapter, MockAdapter)
    ctx = WorkspaceContext(
        goal="g", workspace_dir=tmp_path, repo_root=tmp_path, role_name="lead_architect"
    )
    res = adapter.run_agent("prompt", ctx, [], {})
    assert res.summary == "custom handler"
    assert called == ["lead_architect"]
