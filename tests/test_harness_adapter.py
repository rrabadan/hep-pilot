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
from orchestrator.schemas import McpServerConfig, RoleHarnessConfig, load_harnesses_config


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


def test_claude_code_adapter_internal_subagent_policy(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    ctx = WorkspaceContext(
        goal="Test goal", workspace_dir=tmp_path, repo_root=tmp_path, role_name="lead_architect"
    )

    # 1. Default allow_internal_subagents=False -> blocks Agent,Task + adds constraint + env=0
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return MagicMock(returncode=0, stdout='{"result": "OK"}', stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)
    disallowed_adapter = ClaudeCodeAdapter(
        RoleHarnessConfig(adapter="claude_code", model="claude-sonnet-4-20250514")
    )
    res_blocked = disallowed_adapter.run_agent("Role prompt", ctx, [], {})
    assert res_blocked.success is True
    assert res_blocked.metadata["usage_source"] == "parsed_json"
    cmd_blocked = captured["cmd"]
    assert isinstance(cmd_blocked, list)
    idx = cmd_blocked.index("--disallowedTools")
    assert cmd_blocked[idx + 1] == "Agent,Task"
    prompt_arg = cmd_blocked[cmd_blocked.index("-p") + 1]
    assert "## Execution Constraints" in prompt_arg
    assert "Do NOT spawn internal subagents" in prompt_arg
    assert captured["env"]["HEP_ALLOW_INTERNAL_SUBAGENTS"] == "0"

    # 2. allow_internal_subagents=True -> omits --disallowedTools + omits constraint + env=1
    allowed_adapter = ClaudeCodeAdapter(
        RoleHarnessConfig(adapter="claude_code", allow_internal_subagents=True)
    )
    res_allowed = allowed_adapter.run_agent("Role prompt", ctx, [], {})
    assert res_allowed.success is True
    cmd_allowed = captured["cmd"]
    assert "--disallowedTools" not in cmd_allowed
    prompt_allowed = cmd_allowed[cmd_allowed.index("-p") + 1]
    assert "## Execution Constraints" not in prompt_allowed
    assert captured["env"]["HEP_ALLOW_INTERNAL_SUBAGENTS"] == "1"

    # 3. Custom --disallowedTools in args_template is preserved without duplication
    custom_adapter = ClaudeCodeAdapter(
        RoleHarnessConfig(
            adapter="claude_code",
            allow_internal_subagents=False,
            args_template=["--disallowedTools", "Bash,Agent,Task"],
        )
    )
    custom_adapter.run_agent("Role prompt", ctx, [], {})
    cmd_custom = captured["cmd"]
    assert cmd_custom.count("--disallowedTools") == 1
    assert cmd_custom[cmd_custom.index("--disallowedTools") + 1] == "Bash,Agent,Task"


def test_generic_cli_adapter_json_gemini_stats_and_error(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gemini")
    ctx = WorkspaceContext(
        goal="Test goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="adversarial_reviewer",
    )

    # 1. Gemini CLI stats.models multi-model token rollup (including thoughts)
    gemini_payload = {
        "response": "Verdict: APPROVED",
        "stats": {
            "models": {
                "gemini-2.5-pro": {
                    "tokens": {"input": 1000, "candidates": 300, "thoughts": 200}
                },
                "gemini-2.5-flash": {
                    "tokens": {"input": 500, "candidates": 100, "thoughts": 50}
                },
            }
        },
    }
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(
            returncode=0, stdout=json.dumps(gemini_payload), stderr=""
        ),
    )
    cfg_gemini = RoleHarnessConfig(
        adapter="generic_cli",
        command="gemini",
        args_template=["-p", "{prompt}", "--output-format", "json"],
        output_format="json",
        allow_internal_subagents=True,
        input_cost_per_1m=2.0,
        output_cost_per_1m=10.0,
    )
    res_gemini = GenericCLIAdapter(cfg_gemini).run_agent("Review", ctx, [], {})
    assert res_gemini.success is True
    assert res_gemini.summary == "Verdict: APPROVED"
    assert res_gemini.input_tokens == 1500
    assert res_gemini.output_tokens == 650
    expected_cost = (1500 / 1_000_000.0) * 2.0 + (650 / 1_000_000.0) * 10.0
    assert abs(res_gemini.cost_usd - expected_cost) < 1e-12
    assert res_gemini.metadata["usage_source"] == "parsed_json"

    # 2. OpenAI/Claude-style usage + total_cost_usd + is_error=True
    err_payload = {
        "result": "Tool failed",
        "is_error": True,
        "total_cost_usd": 0.123,
        "usage": {"prompt_tokens": 400, "completion_tokens": 50},
    }
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout=json.dumps(err_payload), stderr=""),
    )
    res_err = GenericCLIAdapter(cfg_gemini).run_agent("Review", ctx, [], {})
    assert res_err.success is False
    assert res_err.error == "Tool failed"
    assert res_err.input_tokens == 400
    assert res_err.output_tokens == 50
    assert res_err.cost_usd == 0.123
    assert res_err.metadata["usage_source"] == "parsed_json"

    # 3. Non-JSON stdout falls back gracefully to char estimation
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout="Plain text answer", stderr=""),
    )
    res_fb = GenericCLIAdapter(cfg_gemini).run_agent("Review", ctx, [], {})
    assert res_fb.success is True
    assert res_fb.summary == "Plain text answer"
    assert res_fb.metadata["usage_source"] == "estimated_chars_fallback"


def test_generic_cli_adapter_jsonl_aggregation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/codex")
    jsonl_stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Intermediate step"},
                }
            ),
            json.dumps(
                {"type": "turn.completed", "usage": {"input_tokens": 300, "output_tokens": 80}}
            ),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Final review complete"},
                }
            ),
            json.dumps(
                {"type": "turn.completed", "usage": {"input_tokens": 200, "output_tokens": 40}}
            ),
        ]
    )
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout=jsonl_stdout, stderr=""),
    )
    cfg = RoleHarnessConfig(
        adapter="generic_cli",
        command="codex",
        args_template=["exec", "--json", "{prompt}"],
        output_format="jsonl",
        input_cost_per_1m=1.0,
        output_cost_per_1m=4.0,
    )
    ctx = WorkspaceContext(
        goal="Test goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="adversarial_reviewer",
    )
    res = GenericCLIAdapter(cfg).run_agent("Review", ctx, [], {})
    assert res.success is True
    assert res.summary == "Final review complete"
    assert res.input_tokens == 500
    assert res.output_tokens == 120
    expected_cost = (500 / 1_000_000.0) * 1.0 + (120 / 1_000_000.0) * 4.0
    assert abs(res.cost_usd - expected_cost) < 1e-12
    assert res.metadata["usage_source"] == "parsed_jsonl"


def test_default_harnesses_yaml_subagent_and_output_policy() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = load_harnesses_config(root / "config" / "harnesses.yaml")
    for restricted in (
        "lead_architect",
        "sub_literature_scout",
        "sub_code_archaeologist",
        "sub_data_profiler",
    ):
        assert cfg.roles[restricted].allow_internal_subagents is False

    assert cfg.roles["implementer"].allow_internal_subagents is True
    assert cfg.roles["adversarial_reviewer"].allow_internal_subagents is True
    assert cfg.roles["adversarial_reviewer"].output_format == "json"
