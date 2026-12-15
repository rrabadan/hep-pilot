import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from orchestrator.cli import main
from orchestrator.harness_adapter import (
    AgentResult,
    ClaudeCodeAdapter,
    GenericCLIAdapter,
    MockAdapter,
    WorkspaceContext,
    build_agent_prompt,
    create_adapter,
    is_rate_limit_result,
)
from orchestrator.schemas import McpServerConfig, RoleHarnessConfig, load_harnesses_config
from tests.conftest import REPO_ROOT


def _ctx(
    tmp_path: Path, *, role: str = "implementer", repo_root: Path | None = None
) -> WorkspaceContext:
    return WorkspaceContext(
        goal="Test goal", workspace_dir=tmp_path, repo_root=repo_root or tmp_path,
        role_name=role, node_id="event_selection",
    )


def test_claude_code_adapter_command_and_json_parse(monkeypatch, tmp_path: Path) -> None:
    cfg = RoleHarnessConfig(
        adapter="claude_code", model="claude-sonnet-4-20250514", command="claude",
        input_cost_per_1m=3.0, output_cost_per_1m=15.0,
    )
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    fake_proc = MagicMock(
        returncode=0,
        stdout=json.dumps({
            "result": "Done", "is_error": False, "total_cost_usd": 0.042,
            "usage": {"input_tokens": 1000, "output_tokens": 500},
        }),
        stderr="",
    )
    captured_cmd: list[str] = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **kw: captured_cmd.extend(cmd) or fake_proc)

    res = ClaudeCodeAdapter(cfg).run_agent(
        "System role prompt",
        _ctx(tmp_path),
        [tmp_path / "skills" / "hep-stat-validation" / "SKILL.md"],
        {"experiment-compute": McpServerConfig(
            category="compute", access="read_write", command="compute-mcp",
        )},
    )
    assert res.success is True
    assert (res.input_tokens, res.output_tokens, res.cost_usd) == (1000, 500, 0.042)
    for flag in ("--output-format", "--mcp-config", "--append-system-prompt"):
        assert flag in captured_cmd


@pytest.mark.parametrize(
    ("case", "rc", "stdout", "exp_ok", "exp_in", "exp_out", "exp_cost", "exp_src"),
    [
        (
            "claude_limit_error", 1,
            json.dumps(
                {"is_error": True, "result": "You've hit your limit", "total_cost_usd": 0.57}
            ),
            False, 0, 0, 0.57, None,
        ),
        (
            "gemini_stats", 0,
            json.dumps({
                "response": "Verdict: APPROVED",
                "stats": {"models": {
                    "gemini-2.5-pro": {
                        "tokens": {"input": 1000, "candidates": 300, "thoughts": 200}
                    },
                    "gemini-2.5-flash": {
                        "tokens": {"input": 500, "candidates": 100, "thoughts": 50}
                    },
                }},
            }),
            True, 1500, 650, (1500 / 1e6) * 2.0 + (650 / 1e6) * 10.0, "parsed_json",
        ),
        (
            "generic_json_error", 0,
            json.dumps({
                "result": "Tool failed", "is_error": True, "total_cost_usd": 0.123,
                "usage": {"prompt_tokens": 400, "completion_tokens": 50},
            }),
            False, 400, 50, 0.123, "parsed_json",
        ),
        (
            "generic_plain", 0, "Plain text answer", True, None, None, None,
            "estimated_chars_fallback",
        ),
        (
            "generic_jsonl_rollup", 0,
            "\n".join([
                json.dumps({"type": "thread.started", "thread_id": "t1"}),
                json.dumps({"type": "item.completed",
                            "item": {"type": "agent_message", "text": "Intermediate"}}),
                json.dumps({"type": "turn.completed",
                            "usage": {"input_tokens": 300, "output_tokens": 80}}),
                json.dumps({"type": "item.completed",
                            "item": {"type": "agent_message", "text": "Final review complete"}}),
                json.dumps({"type": "turn.completed",
                            "usage": {"input_tokens": 200, "output_tokens": 40}}),
            ]),
            True, 500, 120, (500 / 1e6) * 2.0 + (120 / 1e6) * 10.0, "parsed_jsonl",
        ),
    ],
)
def test_adapter_output_parsing(
    monkeypatch, tmp_path: Path, case: str, rc: int, stdout: str, exp_ok: bool,
    exp_in: int | None, exp_out: int | None, exp_cost: float | None, exp_src: str | None,
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "subprocess.run", lambda cmd, **kw: MagicMock(returncode=rc, stdout=stdout, stderr="")
    )
    if case == "claude_limit_error":
        adapter = ClaudeCodeAdapter(RoleHarnessConfig(adapter="claude_code", command="claude"))
    else:
        fmt = "jsonl" if case == "generic_jsonl_rollup" else "json"
        adapter = GenericCLIAdapter(RoleHarnessConfig(
            adapter="generic_cli", command="gemini", output_format=fmt,
            args_template=["-p", "{prompt}", "--output-format", fmt],
            input_cost_per_1m=2.0, output_cost_per_1m=10.0,
        ))
    res = adapter.run_agent("Review", _ctx(tmp_path, role="adversarial_reviewer"), [], {})
    assert res.success is exp_ok
    if exp_src is not None:
        assert res.metadata["usage_source"] == exp_src
    if exp_in is not None:
        assert (res.input_tokens, res.output_tokens) == (exp_in, exp_out)
    if exp_cost is not None:
        assert abs(res.cost_usd - exp_cost) < 1e-12
    if case == "claude_limit_error":
        assert "hit your limit" in (res.error or "")
        assert res.metadata.get("rate_limited") is True
        assert is_rate_limit_result(res) is True
    elif case == "generic_json_error":
        assert res.error == "Tool failed"
        assert is_rate_limit_result(res) is False
    elif case == "generic_jsonl_rollup":
        assert res.summary == "Final review complete"


def test_adapter_missing_binary_stdin_and_mock_factory(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    cfg_miss = RoleHarnessConfig(adapter="claude_code", command="no-cl")
    res_miss = ClaudeCodeAdapter(cfg_miss).run_agent("role", _ctx(tmp_path), [], {})
    assert res_miss.success is False and "Missing CLI executable" in (res_miss.error or "")

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gemini")
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: seen.update({"cmd": cmd, "input": kw.get("input")})
        or MagicMock(returncode=0, stdout="Reviewed OK", stderr=""),
    )
    res_stdin = GenericCLIAdapter(RoleHarnessConfig(
        adapter="generic_cli", model="gemini-2.5-pro", command="gemini",
        args_template=["--model", "{model}"], prompt_mode="stdin",
    )).run_agent("Reviewer prompt", _ctx(tmp_path, role="adversarial_reviewer"), [], {})
    assert res_stdin.success is True and seen["cmd"] == ["gemini", "--model", "gemini-2.5-pro"]
    assert "Reviewer prompt" in str(seen["input"])

    called: list[str] = []
    adapter = create_adapter(
        "lead_architect", RoleHarnessConfig(adapter="mock", model="mock-1"),
        mock_handler=lambda rp, c, s, m: called.append(c.role_name)
        or AgentResult(success=True, summary="custom handler"),
    )
    assert isinstance(adapter, MockAdapter)
    res_m = adapter.run_agent("p", _ctx(tmp_path, role="lead_architect"), [], {})
    assert res_m.summary == "custom handler" and called == ["lead_architect"]


def test_claude_code_subagent_policy_and_add_dirs(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: captured.update({"cmd": cmd, "env": kw.get("env", {})})
        or MagicMock(returncode=0, stdout='{"result": "OK"}', stderr=""),
    )
    c = _ctx(tmp_path, role="lead_architect")

    ClaudeCodeAdapter(RoleHarnessConfig(adapter="claude_code")).run_agent("Role", c, [], {})
    cmd1 = list(captured["cmd"])  # type: ignore[arg-type]
    assert cmd1[cmd1.index("--disallowedTools") + 1] == "Agent,Task"
    assert "Do NOT spawn internal subagents" in cmd1[cmd1.index("-p") + 1]
    assert captured["env"]["HEP_ALLOW_INTERNAL_SUBAGENTS"] == "0"  # type: ignore[index]

    ClaudeCodeAdapter(
        RoleHarnessConfig(adapter="claude_code", allow_internal_subagents=True)
    ).run_agent("Role", c, [], {})
    cmd2 = list(captured["cmd"])  # type: ignore[arg-type]
    assert "--disallowedTools" not in cmd2
    assert "## Execution Constraints" not in cmd2[cmd2.index("-p") + 1]
    assert captured["env"]["HEP_ALLOW_INTERNAL_SUBAGENTS"] == "1"  # type: ignore[index]

    ClaudeCodeAdapter(RoleHarnessConfig(
        adapter="claude_code", allow_internal_subagents=False,
        args_template=["--disallowedTools", "Bash,Agent,Task"],
    )).run_agent("Role", c, [], {})
    cmd3 = list(captured["cmd"])  # type: ignore[arg-type]
    assert cmd3.count("--disallowedTools") == 1
    assert cmd3[cmd3.index("--disallowedTools") + 1] == "Bash,Agent,Task"

    repo_dir, extra = tmp_path / "repo", tmp_path / "ref_repo"
    repo_dir.mkdir()
    extra.mkdir()
    built = ClaudeCodeAdapter(RoleHarnessConfig(
        adapter="claude_code", add_dirs=[str(extra)], args_template=["--add-dir", "/elsewhere"],
    )).build_command(
        prompt="p", role_prompt="r", mcp_json_path=None,
        add_dirs=[repo_dir.resolve(), extra.resolve()],
    )
    dirs = [built[i + 1] for i, a in enumerate(built) if a == "--add-dir"]
    assert str(repo_dir.resolve()) in dirs and str(extra.resolve()) in dirs and "/elsewhere" in dirs


def test_claude_code_headless_permissions_and_mcp_tool_scoping(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/claude")
    repo_dir, ws_dir = tmp_path / "repo", tmp_path / "ws"
    repo_dir.mkdir()
    ws_dir.mkdir()
    mcps = {
        "knowledgebase": McpServerConfig(
            category="knowledgebase", access="read_only", command="kb-mcp",
            allowed_tools=["search", "get_section"],
            write_tools=["ingest_documents", "reload_library"],
        ),
        "experiment-compute": McpServerConfig(
            category="compute", access="read_write", command="compute-mcp",
        ),
    }
    cmds: list[list[str]] = []
    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: cmds.append(list(cmd))
        or MagicMock(returncode=0, stdout='{"result": "OK"}', stderr=""),
    )
    cfg = RoleHarnessConfig(
        adapter="claude_code", model="claude-sonnet-4-20250514", permission_mode="acceptEdits",
        allowed_tools=["Read", "Grep"], strict_mcp_config=True, allow_internal_subagents=True,
    )
    ctx_diff = WorkspaceContext(
        goal="Goal", workspace_dir=ws_dir, repo_root=repo_dir, role_name="implementer",
    )
    assert ClaudeCodeAdapter(cfg).run_agent("Role", ctx_diff, [], mcps).success is True
    assert cmds[-1][cmds[-1].index("--permission-mode") + 1] == "acceptEdits"
    assert cmds[-1][cmds[-1].index("--setting-sources") + 1] == ""
    assert "--disable-slash-commands" in cmds[-1]
    assert cmds[-1][cmds[-1].index("--disallowedTools") + 1] == (
        "mcp__knowledgebase__ingest_documents,mcp__knowledgebase__reload_library"
    )
    assert cmds[-1][cmds[-1].index("--add-dir") + 1] == str(repo_dir.resolve())
    assert "--strict-mcp-config" in cmds[-1]
    assert cmds[-1][cmds[-1].index("--allowedTools") + 1] == (
        "Read,Grep,mcp__experiment-compute__*,"
        "mcp__knowledgebase__search,mcp__knowledgebase__get_section"
    )

    ctx_same = WorkspaceContext(
        goal="Goal", workspace_dir=ws_dir, repo_root=ws_dir, role_name="implementer",
    )
    ClaudeCodeAdapter(cfg).run_agent("Role", ctx_same, [], mcps)
    assert "--add-dir" not in cmds[-1]

    cfg_custom = RoleHarnessConfig(
        adapter="claude_code", permission_mode="acceptEdits", allowed_tools=["Read"],
        strict_mcp_config=True,
        args_template=[
            "--permission-mode", "dontAsk", "--allowedTools", "Read,Edit",
            "--add-dir", str(repo_dir), "--strict-mcp-config",
        ],
    )
    ClaudeCodeAdapter(cfg_custom).run_agent("Role", ctx_diff, [], mcps)
    assert cmds[-1].count("--permission-mode") == 1
    assert cmds[-1][cmds[-1].index("--permission-mode") + 1] == "dontAsk"
    assert cmds[-1].count("--allowedTools") == 1
    assert cmds[-1][cmds[-1].index("--allowedTools") + 1] == "Read,Edit"
    assert cmds[-1].count("--add-dir") == 1 and cmds[-1].count("--strict-mcp-config") == 1


def test_generic_cli_adapter_scoped_gemini_mcp_settings(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/gemini")
    mcps = {
        "knowledgebase": McpServerConfig(
            category="knowledgebase", access="read_only", transport="streamable_http",
            url="http://localhost:8000/mcp", headers={"Authorization": "Bearer secret"},
        ),
        "legacy-sse": McpServerConfig(
            category="code_archaeology", access="read_only", transport="sse",
            url="http://localhost:8001/sse",
        ),
        "local-stdio": McpServerConfig(
            category="code_archaeology", access="read_only", transport="stdio",
            command="kb-mcp", args=["--read-only"],
        ),
    }
    observed: list[dict] = []

    def fake_run(cmd, **kwargs):
        sf = Path(kwargs["cwd"]) / ".gemini" / "settings.json"
        assert sf.exists()
        observed.append(json.loads(sf.read_text(encoding="utf-8")))
        return MagicMock(
            returncode=0, stdout=json.dumps({"response": "Verdict: APPROVED"}), stderr="",
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    cfg = RoleHarnessConfig(
        adapter="generic_cli", model="gemini-2.5-pro", command="gemini",
        args_template=["-m", "{model}", "-p", "{prompt}", "--output-format", "json"],
        output_format="json", mcp_settings_path=".gemini/settings.json",
    )
    ws_fresh = tmp_path / "fresh_ws"
    ws_fresh.mkdir()
    rev_ctx = _ctx(ws_fresh, role="adversarial_reviewer")
    assert GenericCLIAdapter(cfg).run_agent("Review", rev_ctx, [], mcps).success is True
    assert observed[0]["mcpServers"] == {
        "knowledgebase": {
            "httpUrl": "http://localhost:8000/mcp", "headers": {"Authorization": "Bearer secret"},
        },
        "legacy-sse": {"url": "http://localhost:8001/sse"},
        "local-stdio": {"command": "kb-mcp", "args": ["--read-only"]},
    }
    assert not (ws_fresh / ".gemini").exists()

    ws_existing = tmp_path / "existing_ws"
    (ws_existing / ".gemini").mkdir(parents=True)
    existing_file = ws_existing / ".gemini" / "settings.json"
    orig_raw = '{\n  "theme": "dark",\n  "mcpServers": {"user_srv": {"command": "old"}}\n}\n'
    existing_file.write_text(orig_raw, encoding="utf-8")
    GenericCLIAdapter(cfg).run_agent(
        "Review", _ctx(ws_existing, role="adversarial_reviewer"), [], mcps
    )
    assert observed[1]["theme"] == "dark"
    assert set(observed[1]["mcpServers"]) == {"knowledgebase", "legacy-sse", "local-stdio"}
    assert existing_file.read_text(encoding="utf-8") == orig_raw

    with pytest.raises(ValueError, match="resolves outside workspace"):
        GenericCLIAdapter(RoleHarnessConfig(
            adapter="generic_cli", model="gemini-2.5-pro", command="gemini",
            args_template=["-p", "{prompt}"], mcp_settings_path="../escape.json",
        )).run_agent("Review", rev_ctx, [], mcps)


@pytest.mark.parametrize("adapter_kind", ["claude_code", "generic_cli"])
def test_adapters_capture_stderr_exit_code_and_timeout(
    monkeypatch, tmp_path: Path, adapter_kind: str
) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    ctx = _ctx(tmp_path)
    adapter = (
        ClaudeCodeAdapter(
            RoleHarnessConfig(adapter="claude_code", command="claude", timeout_seconds=12)
        )
        if adapter_kind == "claude_code"
        else GenericCLIAdapter(RoleHarnessConfig(
            adapter="generic_cli", command="gemini", output_format="json",
            args_template=["-p", "{prompt}", "--output-format", "json"], timeout_seconds=12,
        ))
    )

    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: MagicMock(
            returncode=0,
            stdout=json.dumps({"result": "OK", "usage": {"input_tokens": 10, "output_tokens": 5}}),
            stderr="warning: deprecation notice\n",
        ),
    )
    res_ok = adapter.run_agent("Role", ctx, [], {})
    assert res_ok.success is True and res_ok.raw_stderr == "warning: deprecation notice\n"
    assert res_ok.metadata["returncode"] == 0

    monkeypatch.setattr(
        "subprocess.run",
        lambda cmd, **kw: MagicMock(
            returncode=2, stdout="partial json stdout", stderr="fatal: tool crashed\n",
        ),
    )
    res_fail = adapter.run_agent("Role", ctx, [], {})
    assert res_fail.success is False and res_fail.raw_output == "partial json stdout"
    assert res_fail.error == "fatal: tool crashed" and res_fail.metadata["returncode"] == 2

    def raise_timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(
            cmd=cmd, timeout=12, output=b"partial stdout bytes", stderr=b"timeout stderr bytes",
        )

    monkeypatch.setattr("subprocess.run", raise_timeout)
    res_to = adapter.run_agent("Role", ctx, [], {})
    assert res_to.success is False and res_to.error == "TimeoutExpired"
    assert res_to.raw_output == "partial stdout bytes"
    assert res_to.raw_stderr == "timeout stderr bytes"
    assert res_to.metadata["timed_out"] is True


def test_build_prompt_default_harnesses_and_unreadable_ref_repo(tmp_path: Path) -> None:
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text("---\nname: demo-skill\ndescription: Short summary.\n---\n", "utf-8")
    p_with_skill = build_agent_prompt(_ctx(tmp_path), [skill_md], {})
    assert f"- `demo-skill` ({skill_md}): Short summary." in p_with_skill
    assert "## Previous Attempt Feedback" not in build_agent_prompt(_ctx(tmp_path), [], {})
    prompt_retry = build_agent_prompt(
        WorkspaceContext(
            goal="Goal", workspace_dir=tmp_path, repo_root=tmp_path, role_name="implementer",
            retry_feedback="Attempt 2: fix mass window bounds per REVIEW_event_selection.md",
        ),
        [], {},
    )
    assert "## Previous Attempt Feedback (Fix Before Finishing)" in prompt_retry
    assert "fix mass window bounds per REVIEW_event_selection.md" in prompt_retry

    cfg = load_harnesses_config(REPO_ROOT / "config" / "harnesses.yaml")
    planning_roles = (
        "lead_architect", "sub_literature_scout", "sub_code_archaeologist", "sub_data_profiler",
    )
    for r in planning_roles:
        assert cfg.roles[r].allow_internal_subagents is False
        assert cfg.roles[r].permission_mode == "acceptEdits"
    assert cfg.roles["implementer"].allow_internal_subagents is True
    assert cfg.roles["implementer"].permission_mode == "acceptEdits"
    rev_cfg = cfg.roles["adversarial_reviewer"]
    assert rev_cfg.allow_internal_subagents is True and rev_cfg.output_format == "json"
    assert "-m" in rev_cfg.args_template and "{model}" in rev_cfg.args_template
    assert "--approval-mode" in rev_cfg.args_template and "yolo" in rev_cfg.args_template
    assert rev_cfg.mcp_settings_path == ".gemini/settings.json"

    repo, manifest, harnesses = tmp_path / "ref", tmp_path / "in.yaml", tmp_path / "h.yaml"
    repo.mkdir()
    manifest.write_text(
        f"goal: g\nreference_repos:\n  - url: {repo}\n    provider: local\n"
        "datasets:\n  - path: d.root\n", encoding="utf-8",
    )
    harnesses.write_text(
        "roles:\n  sub_code_archaeologist:\n    adapter: claude_code\n", encoding="utf-8",
    )
    res = CliRunner().invoke(
        main, ["run", "--input", str(manifest), "--harnesses", str(harnesses),
               "--workspace", str(tmp_path / "ws")],
    )
    assert res.exit_code != 0 and "not readable by sub_code_archaeologist" in res.output
