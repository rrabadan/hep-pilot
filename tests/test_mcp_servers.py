import json
import sys
import time
from pathlib import Path

import pytest

from examples.reference_mcp_servers.compute_server import ComputeBackend
from examples.reference_mcp_servers.pageindex_server import PageIndexStore
from examples.reference_mcp_servers.repo_archaeology_server import RepoArchaeologyStore
from orchestrator.mcp_client import (
    McpToolClient,
    resolve_role_mcp_servers,
    write_scoped_mcp_json,
)
from orchestrator.schemas import (
    HarnessesConfig,
    McpServerConfig,
    McpServersConfig,
    RoleHarnessConfig,
    ThresholdsConfig,
)
from orchestrator.state_machine import OrchestratorEngine, resolve_mcps_for_role


def test_pageindex_store_tools() -> None:
    docs_dir = (
        Path(__file__).resolve().parent.parent / "examples" / "z_mumu_benchmark" / "literature"
    )
    store = PageIndexStore(docs_dir)
    all_docs = store.list_documents()
    assert len(all_docs) == 2
    core_docs = store.list_documents(tier="core")
    assert [d["doc_id"] for d in core_docs] == ["core_cms_z_mumu_an"]

    toc = store.get_toc("core_cms_z_mumu_an")
    obj_sec = next(s for s in toc if "Object Definitions" in s["title"])

    sec = store.query_section("core_cms_z_mumu_an", obj_sec["section_id"])
    assert "60.0" in sec["content"] and "120.0" in sec["content"]

    tbl = store.extract_table("core_cms_z_mumu_an", 0)
    assert "Cut Stage" in tbl["headers"]
    assert len(tbl["rows"]) == 4


def test_repo_archaeology_store_and_path_traversal() -> None:
    repo_dir = (
        Path(__file__).resolve().parent.parent / "examples" / "z_mumu_benchmark" / "reference_repo"
    )
    store = RepoArchaeologyStore(repo_dir)
    syms = store.search_symbols("dimuon")
    assert any(s["name"] == "dimuon_invariant_mass" for s in syms["symbols"])

    matches = store.grep_code("MASS_WINDOW")
    assert len(matches) >= 2

    sl = store.read_file_slice("selection.py", 1, 15)
    assert "MUON_PT_CUT = 25.0" in sl["content"]

    deps = store.list_dependencies()
    assert "requirements.txt" in deps["manifests"]

    with pytest.raises(ValueError, match="Path traversal rejected"):
        store.read_file_slice("../../pyproject.toml", 1, 5)


def test_compute_backend_inspect_smoke_and_readonly(tmp_path: Path) -> None:
    data_dir = Path(__file__).resolve().parent.parent / "examples" / "z_mumu_benchmark" / "data"
    ro = ComputeBackend(data_dir, read_only=True)
    info = ro.inspect_ntuple("events.json")
    assert info["event_count"] == 400
    assert "mu1_pt" in info["branches"]

    with pytest.raises(PermissionError, match="--read-only"):
        ro.run_smoke_test([sys.executable, "-c", "print(1)"], str(tmp_path))

    rw = ComputeBackend(data_dir, read_only=False, logs_dir=tmp_path / "logs")
    smoke = rw.run_smoke_test([sys.executable, "-c", "print('hello-smoke')"], str(tmp_path))
    assert smoke["passed"] is True
    assert "hello-smoke" in smoke["stdout"]

    sub = rw.submit_job([sys.executable, "-c", "print('async-ok')"], str(tmp_path))
    job_id = sub["job_id"]
    status = {"status": "running"}
    for _ in range(100):
        status = rw.poll_job(job_id)
        if status["status"] != "running":
            break
        time.sleep(0.02)
    assert status["status"] == "succeeded"
    logs = rw.fetch_logs(job_id)
    assert "async-ok" in logs["content"]


def test_category_and_access_resolution_and_overrides(tmp_path: Path) -> None:
    cfg = McpServersConfig(
        mcpServers={
            "knowledgebase": McpServerConfig(
                category="knowledgebase",
                access="read_only",
                command="uv",
                args=["--directory", "../kb-service", "run", "kb-mcp"],
            ),
            "github": McpServerConfig(
                category="code_archaeology",
                access="read_only",
                command="github-mcp-server",
                args=["stdio", "--read-only"],
            ),
            "compute-tools": McpServerConfig(
                category="compute",
                access="read_write",
                command="compute-mcp",
                read_only_tools=["inspect_ntuple", "list_datasets"],
            ),
            "compute-args": McpServerConfig(
                category="compute",
                access="read_write",
                command="slurm-mcp",
                read_only_args=["--read-only"],
            ),
            "unrestricted-write": McpServerConfig(
                category="compute",
                access="read_write",
                command="raw-shell-mcp",
            ),
            "disabled-kb": McpServerConfig(
                category="knowledgebase",
                access="read_only",
                command="old-kb",
                enabled=False,
            ),
            "atlas-custom": McpServerConfig(
                category="custom",
                access="read_only",
                transport="streamable_http",
                url="https://atlas.example.org/mcp",
                headers={"Authorization": "Bearer tok"},
            ),
        }
    )

    # Read-only compute role gets read_only_tools / read_only_args, skips unrestricted-write
    dp = resolve_role_mcp_servers(cfg, categories=["compute"], max_access="read_only")
    assert set(dp.keys()) == {"compute-tools", "compute-args"}
    assert dp["compute-tools"].access == "read_only"
    assert dp["compute-tools"].allowed_tools == ["inspect_ntuple", "list_datasets"]
    assert dp["compute-args"].access == "read_only"
    assert "--read-only" in dp["compute-args"].args
    assert "unrestricted-write" not in dp

    # Read-write compute role gets all enabled compute servers unmodified
    impl = resolve_role_mcp_servers(cfg, categories=["compute"], max_access="read_write")
    assert set(impl.keys()) == {"compute-tools", "compute-args", "unrestricted-write"}
    assert impl["compute-tools"].allowed_tools == []

    # Knowledgebase role gets knowledgebase only (disabled-kb skipped)
    lit = resolve_role_mcp_servers(cfg, categories=["knowledgebase"], max_access="read_only")
    assert list(lit.keys()) == ["knowledgebase"]

    # Explicit server override via RoleHarnessConfig
    role_cfg = RoleHarnessConfig(
        adapter="mock",
        mcp_categories=["knowledgebase"],
        mcp_servers=["atlas-custom"],
        mcp_max_access="read_only",
    )
    overridden = resolve_mcps_for_role("sub_literature_scout", cfg, role_cfg)
    assert set(overridden.keys()) == {"knowledgebase", "atlas-custom"}

    # Engine._mcp_for uses harnesses.yaml overrides
    harnesses = HarnessesConfig(
        roles={
            "lead_architect": RoleHarnessConfig(adapter="mock"),
            "sub_literature_scout": role_cfg,
            "sub_code_archaeologist": RoleHarnessConfig(adapter="mock"),
            "sub_data_profiler": RoleHarnessConfig(adapter="mock"),
            "implementer": RoleHarnessConfig(adapter="mock"),
            "adversarial_reviewer": RoleHarnessConfig(adapter="mock"),
        }
    )
    engine = OrchestratorEngine(
        repo_root=Path(__file__).resolve().parent.parent,
        workspace_dir=tmp_path / "ws",
        harnesses_config=harnesses,
        thresholds_config=ThresholdsConfig(),
        mcp_config=cfg,
    )
    scout_mcps = engine.roles.mcp_for("sub_literature_scout")
    assert set(scout_mcps) == {"knowledgebase", "atlas-custom"}
    assert engine.roles.mcp_for("lead_architect") == {}


def test_mcp_harness_dict_stripping_and_validation() -> None:
    stdio_srv = McpServerConfig(
        category="knowledgebase",
        access="read_only",
        transport="stdio",
        command="uv",
        args=["run", "kb-mcp"],
        cwd="../kb-service",
        env={"FOO": "bar"},
        read_only_tools=["list_docs"],
        description="internal metadata",
    )
    stdio_out = stdio_srv.to_harness_dict()
    assert stdio_out == {
        "command": "uv",
        "args": ["run", "kb-mcp"],
        "env": {"FOO": "bar"},
        "cwd": "../kb-service",
    }

    http_srv = McpServerConfig(
        category="custom",
        transport="streamable_http",
        url="https://mcp.example.org/v1",
        headers={"X-API-Key": "secret"},
    )
    assert http_srv.to_harness_dict() == {
        "type": "http",
        "url": "https://mcp.example.org/v1",
        "headers": {"X-API-Key": "secret"},
    }

    sse_srv = McpServerConfig(
        category="custom",
        transport="sse",
        url="https://mcp.example.org/sse",
    )
    assert sse_srv.to_harness_dict() == {
        "type": "sse",
        "url": "https://mcp.example.org/sse",
    }

    with pytest.raises(ValueError, match="requires 'command'"):
        McpServerConfig(transport="stdio")
    with pytest.raises(ValueError, match="requires 'url'"):
        McpServerConfig(transport="streamable_http")
    with pytest.raises(ValueError, match="requires 'url'"):
        McpServerConfig(transport="sse")


def test_write_scoped_mcp_json_strips_framework_keys(tmp_path: Path) -> None:
    dest = write_scoped_mcp_json(
        {
            "knowledgebase": McpServerConfig(
                category="knowledgebase",
                access="read_only",
                command="uv",
                args=["--directory", "../kb-service", "run", "kb-mcp"],
                read_only_tools=["list_documents"],
                ingest_tool="ingest_documents",
                description="KB",
            )
        },
        tmp_path / "mcp.json",
    )
    written = json.loads(dest.read_text(encoding="utf-8"))
    assert "category" not in written["mcpServers"]["knowledgebase"]
    assert "access" not in written["mcpServers"]["knowledgebase"]
    assert "ingest_tool" not in written["mcpServers"]["knowledgebase"]
    assert written["mcpServers"]["knowledgebase"]["command"] == "uv"


def test_real_config_knowledgebase_read_only_scoping() -> None:
    from orchestrator.schemas import load_harnesses_config, load_mcp_servers_config

    root = Path(__file__).resolve().parent.parent
    mcp_cfg = load_mcp_servers_config(root / "config" / "mcp_servers.json")
    harnesses = load_harnesses_config(root / "config" / "harnesses.yaml")

    scout_mcps = resolve_mcps_for_role(
        "sub_literature_scout", mcp_cfg, harnesses.roles["sub_literature_scout"]
    )
    assert list(scout_mcps.keys()) == ["knowledgebase"]
    assert scout_mcps["knowledgebase"].access == "read_only"
    assert "ingest_documents" not in scout_mcps["knowledgebase"].allowed_tools
    assert "list_documents" in scout_mcps["knowledgebase"].allowed_tools

    rev_mcps = resolve_mcps_for_role(
        "adversarial_reviewer", mcp_cfg, harnesses.roles["adversarial_reviewer"]
    )
    assert list(rev_mcps.keys()) == ["knowledgebase"]
    assert "ingest_documents" not in rev_mcps["knowledgebase"].allowed_tools


def test_mcp_stdio_discovery_and_allowed_tools_enforcement() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    docs_dir = repo_root / "examples" / "z_mumu_benchmark" / "literature"

    full_cfg = McpServersConfig(
        mcpServers={
            "kb-ref": McpServerConfig(
                category="knowledgebase",
                access="read_only",
                command=sys.executable,
                args=[
                    "-m",
                    "examples.reference_mcp_servers.pageindex_server",
                    "--docs-dir",
                    str(docs_dir),
                ],
            ),
            "compute-ref": McpServerConfig(
                category="compute",
                access="read_write",
                command=sys.executable,
                args=["-m", "examples.reference_mcp_servers.compute_server"],
                read_only_tools=["inspect_ntuple"],
            ),
        }
    )

    ro_compute = resolve_role_mcp_servers(full_cfg, categories=["compute"], max_access="read_only")
    assert ro_compute["compute-ref"].allowed_tools == ["inspect_ntuple"]
    ro_client = McpToolClient(servers=ro_compute, cwd=repo_root)
    with pytest.raises(PermissionError, match="allowed_tools"):
        ro_client.call_tool("compute-ref", "run_smoke_test", {"command": ["echo"], "workdir": "."})

    lit_servers = resolve_role_mcp_servers(
        full_cfg, categories=["knowledgebase"], max_access="read_only"
    )
    client = McpToolClient(servers=lit_servers, cwd=repo_root)
    discovered = client.discover_tools()
    tool_names = [t["name"] for t in discovered["kb-ref"]]
    assert set(tool_names) >= {"list_documents", "get_toc", "query_section", "extract_table"}

    docs_res = client.call_tool("kb-ref", "list_documents", {"tier": "core"})
    assert isinstance(docs_res, dict)
    assert docs_res["documents"][0]["doc_id"] == "core_cms_z_mumu_an"
