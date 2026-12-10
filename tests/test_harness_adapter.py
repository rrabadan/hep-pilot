import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from orchestrator.harness_adapter import (
    AgentResult,
    ClaudeCodeAdapter,
    GenericCLIAdapter,
    MockAdapter,
    WorkspaceContext,
    build_agent_prompt,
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


def test_claude_code_adapter_failed_turn_keeps_cost_and_reason(monkeypatch, tmp_path: Path) -> None:
    adapter = ClaudeCodeAdapter(RoleHarnessConfig(adapter="claude_code", command="claude"))
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    payload = {"is_error": True, "result": "You've hit your limit", "total_cost_usd": 0.57}
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: MagicMock(returncode=1, stdout=json.dumps(payload), stderr=""),
    )
    ctx = WorkspaceContext(
        goal="g", workspace_dir=tmp_path, repo_root=tmp_path, role_name="implementer"
    )
    res = adapter.run_agent("role", ctx, [], {})
    assert res.success is False
    assert res.cost_usd == 0.57
    assert "hit your limit" in (res.error or "")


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
                "gemini-2.5-pro": {"tokens": {"input": 1000, "candidates": 300, "thoughts": 200}},
                "gemini-2.5-flash": {"tokens": {"input": 500, "candidates": 100, "thoughts": 50}},
            }
        },
    }
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(returncode=0, stdout=json.dumps(gemini_payload), stderr=""),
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

    for claude_role in (
        "lead_architect",
        "sub_literature_scout",
        "sub_code_archaeologist",
        "sub_data_profiler",
        "implementer",
    ):
        assert cfg.roles[claude_role].permission_mode == "acceptEdits"

    rev_cfg = cfg.roles["adversarial_reviewer"]
    assert "-m" in rev_cfg.args_template
    assert "{model}" in rev_cfg.args_template
    assert "--approval-mode" in rev_cfg.args_template
    assert "yolo" in rev_cfg.args_template
    assert rev_cfg.mcp_settings_path == ".gemini/settings.json"


def test_claude_code_adapter_headless_permissions_and_mcp_tool_scoping(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    repo_dir = tmp_path / "repo"
    ws_dir = tmp_path / "ws"
    repo_dir.mkdir()
    ws_dir.mkdir()

    mcps = {
        "knowledgebase": McpServerConfig(
            category="knowledgebase",
            access="read_only",
            command="kb-mcp",
            allowed_tools=["search", "get_section"],
        ),
        "experiment-compute": McpServerConfig(
            category="compute",
            access="read_write",
            command="compute-mcp",
        ),
    }

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return MagicMock(returncode=0, stdout='{"result": "OK"}', stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    # 1. Distinct repo_root != workspace_dir:
    # adds --permission-mode, --add-dir, --strict-mcp-config, --allowedTools
    cfg = RoleHarnessConfig(
        adapter="claude_code",
        model="claude-sonnet-4-20250514",
        permission_mode="acceptEdits",
        allowed_tools=["Read", "Grep"],
        strict_mcp_config=True,
        allow_internal_subagents=True,
    )
    ctx_diff = WorkspaceContext(
        goal="Goal",
        workspace_dir=ws_dir,
        repo_root=repo_dir,
        role_name="implementer",
    )
    res = ClaudeCodeAdapter(cfg).run_agent("Role prompt", ctx_diff, [], mcps)
    assert res.success is True
    cmd1 = captured_cmds[-1]
    assert cmd1[cmd1.index("--permission-mode") + 1] == "acceptEdits"
    assert cmd1[cmd1.index("--add-dir") + 1] == str(repo_dir.resolve())
    assert "--strict-mcp-config" in cmd1
    allowed_val = cmd1[cmd1.index("--allowedTools") + 1]
    assert allowed_val == (
        "Read,Grep,mcp__experiment-compute__*,"
        "mcp__knowledgebase__search,mcp__knowledgebase__get_section"
    )

    # 2. Equal repo_root == workspace_dir -> omits --add-dir
    ctx_same = WorkspaceContext(
        goal="Goal",
        workspace_dir=ws_dir,
        repo_root=ws_dir,
        role_name="implementer",
    )
    ClaudeCodeAdapter(cfg).run_agent("Role prompt", ctx_same, [], mcps)
    cmd2 = captured_cmds[-1]
    assert "--add-dir" not in cmd2

    # 3. Flags present in args_template are NOT duplicated
    cfg_custom = RoleHarnessConfig(
        adapter="claude_code",
        permission_mode="acceptEdits",
        allowed_tools=["Read"],
        strict_mcp_config=True,
        args_template=[
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "Read,Edit",
            "--add-dir",
            str(repo_dir),
            "--strict-mcp-config",
        ],
    )
    ClaudeCodeAdapter(cfg_custom).run_agent("Role prompt", ctx_diff, [], mcps)
    cmd3 = captured_cmds[-1]
    assert cmd3.count("--permission-mode") == 1
    assert cmd3[cmd3.index("--permission-mode") + 1] == "dontAsk"
    assert cmd3.count("--allowedTools") == 1
    assert cmd3[cmd3.index("--allowedTools") + 1] == "Read,Edit"
    assert cmd3.count("--add-dir") == 1
    assert cmd3.count("--strict-mcp-config") == 1


def test_generic_cli_adapter_scoped_gemini_mcp_settings(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gemini")
    mcps = {
        "knowledgebase": McpServerConfig(
            category="knowledgebase",
            access="read_only",
            transport="streamable_http",
            url="http://localhost:8000/mcp",
            headers={"Authorization": "Bearer secret"},
        ),
        "legacy-sse": McpServerConfig(
            category="code_archaeology",
            access="read_only",
            transport="sse",
            url="http://localhost:8001/sse",
        ),
        "local-stdio": McpServerConfig(
            category="code_archaeology",
            access="read_only",
            transport="stdio",
            command="kb-mcp",
            args=["--read-only"],
        ),
    }

    ws_fresh = tmp_path / "fresh_ws"
    ws_fresh.mkdir()
    observed_settings: list[dict] = []

    def fake_run(cmd, **kwargs):
        settings_file = Path(kwargs["cwd"]) / ".gemini" / "settings.json"
        assert settings_file.exists()
        observed_settings.append(json.loads(settings_file.read_text(encoding="utf-8")))
        return MagicMock(
            returncode=0,
            stdout=json.dumps({"response": "Verdict: APPROVED"}),
            stderr="",
        )

    monkeypatch.setattr("subprocess.run", fake_run)

    cfg = RoleHarnessConfig(
        adapter="generic_cli",
        model="gemini-2.5-pro",
        command="gemini",
        args_template=["-m", "{model}", "-p", "{prompt}", "--output-format", "json"],
        output_format="json",
        mcp_settings_path=".gemini/settings.json",
    )
    ctx_fresh = WorkspaceContext(
        goal="Goal",
        workspace_dir=ws_fresh,
        repo_root=tmp_path,
        role_name="adversarial_reviewer",
    )
    res = GenericCLIAdapter(cfg).run_agent("Review", ctx_fresh, [], mcps)
    assert res.success is True
    assert len(observed_settings) == 1
    mcp_servers = observed_settings[0]["mcpServers"]
    assert mcp_servers["knowledgebase"] == {
        "httpUrl": "http://localhost:8000/mcp",
        "headers": {"Authorization": "Bearer secret"},
    }
    assert mcp_servers["legacy-sse"] == {"url": "http://localhost:8001/sse"}
    assert mcp_servers["local-stdio"] == {"command": "kb-mcp", "args": ["--read-only"]}
    # Scoped file and empty created .gemini/ directory are cleaned up afterward
    assert not (ws_fresh / ".gemini" / "settings.json").exists()
    assert not (ws_fresh / ".gemini").exists()

    # Pre-existing .gemini/settings.json keeps existing keys during run & restores original bytes
    ws_existing = tmp_path / "existing_ws"
    (ws_existing / ".gemini").mkdir(parents=True)
    existing_file = ws_existing / ".gemini" / "settings.json"
    original_raw = '{\n  "theme": "dark",\n  "mcpServers": {"user_srv": {"command": "old"}}\n}\n'
    existing_file.write_text(original_raw, encoding="utf-8")

    ctx_existing = WorkspaceContext(
        goal="Goal",
        workspace_dir=ws_existing,
        repo_root=tmp_path,
        role_name="adversarial_reviewer",
    )
    GenericCLIAdapter(cfg).run_agent("Review", ctx_existing, [], mcps)
    assert len(observed_settings) == 2
    assert observed_settings[1]["theme"] == "dark"
    assert set(observed_settings[1]["mcpServers"].keys()) == {
        "knowledgebase",
        "legacy-sse",
        "local-stdio",
    }
    assert existing_file.read_text(encoding="utf-8") == original_raw

    # Path escaping workspace raises ValueError
    cfg_escape = RoleHarnessConfig(
        adapter="generic_cli",
        model="gemini-2.5-pro",
        command="gemini",
        args_template=["-p", "{prompt}"],
        mcp_settings_path="../escape.json",
    )
    with pytest.raises(ValueError, match="resolves outside workspace"):
        GenericCLIAdapter(cfg_escape).run_agent("Review", ctx_fresh, [], mcps)


def test_build_agent_prompt_includes_and_omits_retry_feedback(tmp_path: Path) -> None:
    ctx_clean = WorkspaceContext(
        goal="Goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="implementer",
    )
    prompt_clean = build_agent_prompt(ctx_clean, [], {})
    assert "## Previous Attempt Feedback" not in prompt_clean

    ctx_retry = WorkspaceContext(
        goal="Goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="implementer",
        retry_feedback="Attempt 2: fix mass window bounds per REVIEW_event_selection.md",
    )
    prompt_retry = build_agent_prompt(ctx_retry, [], {})
    assert "## Previous Attempt Feedback (Fix Before Finishing)" in prompt_retry
    assert "fix mass window bounds per REVIEW_event_selection.md" in prompt_retry


def test_adapters_capture_stderr_exit_code_and_timeout(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    ctx = WorkspaceContext(
        goal="Goal",
        workspace_dir=tmp_path,
        repo_root=tmp_path,
        role_name="implementer",
        node_id="event_selection",
    )

    claude = ClaudeCodeAdapter(
        RoleHarnessConfig(adapter="claude_code", command="claude", timeout_seconds=12)
    )
    generic = GenericCLIAdapter(
        RoleHarnessConfig(
            adapter="generic_cli",
            command="gemini",
            args_template=["-p", "{prompt}", "--output-format", "json"],
            output_format="json",
            timeout_seconds=12,
        )
    )

    # 1. Zero returncode preserves stderr + metadata["returncode"]
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(
            returncode=0,
            stdout=json.dumps({"result": "OK", "usage": {"input_tokens": 10, "output_tokens": 5}}),
            stderr="warning: deprecation notice\n",
        ),
    )
    for adapter in (claude, generic):
        res_ok = adapter.run_agent("Role", ctx, [], {})
        assert res_ok.success is True
        assert res_ok.raw_stderr == "warning: deprecation notice\n"
        assert res_ok.metadata["returncode"] == 0

    # 2. Non-zero returncode preserves both raw_output and raw_stderr
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kwargs: MagicMock(
            returncode=2,
            stdout="partial json stdout",
            stderr="fatal: tool crashed\n",
        ),
    )
    for adapter in (claude, generic):
        res_fail = adapter.run_agent("Role", ctx, [], {})
        assert res_fail.success is False
        assert res_fail.raw_output == "partial json stdout"
        assert res_fail.raw_stderr == "fatal: tool crashed\n"
        assert res_fail.error == "fatal: tool crashed"
        assert res_fail.metadata["returncode"] == 2

    # 3. TimeoutExpired decodes bytes stdout/stderr cleanly
    def raise_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=12,
            output=b"partial stdout bytes",
            stderr=b"timeout stderr bytes",
        )

    monkeypatch.setattr("subprocess.run", raise_timeout)
    for adapter in (claude, generic):
        res_to = adapter.run_agent("Role", ctx, [], {})
        assert res_to.success is False
        assert res_to.error == "TimeoutExpired"
        assert res_to.raw_output == "partial stdout bytes"
        assert res_to.raw_stderr == "timeout stderr bytes"
        assert res_to.metadata["timed_out"] is True


def test_claude_code_configured_add_dirs_survive_args_template(tmp_path: Path) -> None:
    repo_dir, extra = tmp_path / "repo", tmp_path / "ref_repo"
    repo_dir.mkdir()
    extra.mkdir()
    cfg = RoleHarnessConfig(
        adapter="claude_code", add_dirs=[str(extra)], args_template=["--add-dir", "/elsewhere"]
    )
    cmd = ClaudeCodeAdapter(cfg).build_command(
        prompt="p",
        role_prompt="r",
        mcp_json_path=None,
        add_dirs=[repo_dir.resolve(), extra.resolve()],
    )
    dirs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--add-dir"]
    assert str(repo_dir.resolve()) in dirs  # framework root is no longer suppressed
    assert str(extra.resolve()) in dirs and "/elsewhere" in dirs


def test_run_refuses_unreadable_local_reference_repo(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from orchestrator.cli import main

    repo = tmp_path / "ref"
    repo.mkdir()
    manifest = tmp_path / "in.yaml"
    manifest.write_text(
        f"goal: g\nreference_repos:\n  - url: {repo}\n    provider: local\n"
        "datasets:\n  - path: d.root\n",
        encoding="utf-8",
    )
    harnesses = tmp_path / "h.yaml"
    harnesses.write_text(
        "roles:\n  sub_code_archaeologist:\n    adapter: claude_code\n", encoding="utf-8"
    )
    res = CliRunner().invoke(
        main,
        [
            "run",
            "--input",
            str(manifest),
            "--harnesses",
            str(harnesses),
            "--workspace",
            str(tmp_path / "ws"),
        ],
    )
    assert res.exit_code != 0
    assert "not readable by sub_code_archaeologist" in res.output
