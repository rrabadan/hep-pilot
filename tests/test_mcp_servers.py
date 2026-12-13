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
    McpServerConfig,
    McpServersConfig,
    RoleHarnessConfig,
    ThresholdsConfig,
    load_harnesses_config,
    load_mcp_servers_config,
)
from orchestrator.state_machine import OrchestratorEngine, resolve_mcps_for_role
from tests.conftest import REPO_ROOT, mock_harnesses


def test_pageindex_store_tools() -> None:
    store = PageIndexStore(REPO_ROOT / "examples" / "z_mumu_benchmark" / "literature")
    assert len(store.list_documents()) == 2
    assert [d["doc_id"] for d in store.list_documents(tier="core")] == ["core_cms_z_mumu_an"]

    toc = store.get_toc("core_cms_z_mumu_an")
    obj_sec = next(s for s in toc if "Object Definitions" in s["title"])
    sec = store.query_section("core_cms_z_mumu_an", obj_sec["section_id"])
    assert "60.0" in sec["content"] and "120.0" in sec["content"]

    tbl = store.extract_table("core_cms_z_mumu_an", 0)
    assert "Cut Stage" in tbl["headers"] and len(tbl["rows"]) == 4


def test_repo_archaeology_store_and_path_traversal() -> None:
    store = RepoArchaeologyStore(REPO_ROOT / "examples" / "z_mumu_benchmark" / "reference_repo")
    syms = store.search_symbols("dimuon")
    assert any(s["name"] == "dimuon_invariant_mass" for s in syms["symbols"])
    assert len(store.grep_code("MASS_WINDOW")) >= 2
    assert "MUON_PT_CUT = 25.0" in store.read_file_slice("selection.py", 1, 15)["content"]
    assert "requirements.txt" in store.list_dependencies()["manifests"]
    with pytest.raises(ValueError, match="Path traversal rejected"):
        store.read_file_slice("../../pyproject.toml", 1, 5)


def test_compute_backend_inspect_smoke_and_readonly(tmp_path: Path) -> None:
    data_dir = REPO_ROOT / "examples" / "z_mumu_benchmark" / "data"
    ro = ComputeBackend(data_dir, read_only=True)
    info = ro.inspect_ntuple("events.json")
    assert info["event_count"] == 400 and "mu1_pt" in info["branches"]
    with pytest.raises(PermissionError, match="--read-only"):
        ro.run_smoke_test([sys.executable, "-c", "print(1)"], str(tmp_path))

    rw = ComputeBackend(data_dir, read_only=False, logs_dir=tmp_path / "logs")
    smoke = rw.run_smoke_test([sys.executable, "-c", "print('hello-smoke')"], str(tmp_path))
    assert smoke["passed"] is True and "hello-smoke" in smoke["stdout"]

    sub = rw.submit_job([sys.executable, "-c", "print('async-ok')"], str(tmp_path))
    status = {"status": "running"}
    for _ in range(100):
        status = rw.poll_job(sub["job_id"])
        if status["status"] != "running":
            break
        time.sleep(0.02)
    assert status["status"] == "succeeded"
    assert "async-ok" in rw.fetch_logs(sub["job_id"])["content"]


def test_category_access_resolution_and_real_config_scoping(tmp_path: Path) -> None:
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
                category="compute", access="read_write", command="raw-shell-mcp"
            ),
            "disabled-kb": McpServerConfig(
                category="knowledgebase", access="read_only", command="old-kb", enabled=False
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

    dp = resolve_role_mcp_servers(cfg, categories=["compute"], max_access="read_only")
    assert set(dp.keys()) == {"compute-tools", "compute-args"}
    assert dp["compute-tools"].access == "read_only"
    assert dp["compute-tools"].allowed_tools == ["inspect_ntuple", "list_datasets"]
    assert dp["compute-args"].access == "read_only" and "--read-only" in dp["compute-args"].args
    assert "unrestricted-write" not in dp

    impl = resolve_role_mcp_servers(cfg, categories=["compute"], max_access="read_write")
    assert set(impl.keys()) == {"compute-tools", "compute-args", "unrestricted-write"}
    assert impl["compute-tools"].allowed_tools == []

    lit = resolve_role_mcp_servers(cfg, categories=["knowledgebase"], max_access="read_only")
    assert list(lit.keys()) == ["knowledgebase"]

    role_cfg = RoleHarnessConfig(
        adapter="mock",
        mcp_categories=["knowledgebase"],
        mcp_servers=["atlas-custom"],
        mcp_max_access="read_only",
    )
    assert set(resolve_mcps_for_role("sub_literature_scout", cfg, role_cfg)) == {
        "knowledgebase",
        "atlas-custom",
    }

    harnesses = mock_harnesses()
    harnesses.roles["sub_literature_scout"] = role_cfg
    engine = OrchestratorEngine(
        repo_root=REPO_ROOT,
        workspace_dir=tmp_path / "ws",
        harnesses_config=harnesses,
        thresholds_config=ThresholdsConfig(),
        mcp_config=cfg,
    )
    assert set(engine.roles.mcp_for("sub_literature_scout")) == {"knowledgebase", "atlas-custom"}
    assert engine.roles.mcp_for("lead_architect") == {}

    # Real config sanity: read-only knowledgebase scoping
    real_mcp = load_mcp_servers_config(REPO_ROOT / "config" / "mcp_servers.json")
    real_h = load_harnesses_config(REPO_ROOT / "config" / "harnesses.yaml")
    for role_name in ("sub_literature_scout", "adversarial_reviewer"):
        scoped = resolve_mcps_for_role(role_name, real_mcp, real_h.roles[role_name])
        assert list(scoped.keys()) == ["knowledgebase"]
        assert scoped["knowledgebase"].access == "read_only"
        assert "ingest_documents" not in scoped["knowledgebase"].allowed_tools
    assert (
        "list_documents"
        in resolve_mcps_for_role(
            "sub_literature_scout", real_mcp, real_h.roles["sub_literature_scout"]
        )["knowledgebase"].allowed_tools
    )


def test_mcp_serialization_validation_and_scoped_json(tmp_path: Path) -> None:
    stdio_srv = McpServerConfig(
        category="knowledgebase",
        access="read_only",
        transport="stdio",
        command="uv",
        args=["run", "kb-mcp"],
        cwd="../kb-service",
        env={"FOO": "bar"},
        read_only_tools=["list_docs"],
        ingest_tool="ingest_documents",
        description="internal metadata",
    )
    assert stdio_srv.to_harness_dict() == {
        "command": "uv",
        "args": ["run", "kb-mcp"],
        "env": {"FOO": "bar"},
        "cwd": "../kb-service",
    }
    assert McpServerConfig(
        category="custom",
        transport="streamable_http",
        url="https://mcp.example.org/v1",
        headers={"X-API-Key": "secret"},
    ).to_harness_dict() == {
        "type": "http",
        "url": "https://mcp.example.org/v1",
        "headers": {"X-API-Key": "secret"},
    }
    assert McpServerConfig(
        category="custom", transport="sse", url="https://mcp.example.org/sse"
    ).to_harness_dict() == {"type": "sse", "url": "https://mcp.example.org/sse"}

    for bad_transport, msg in [
        ("stdio", "requires 'command'"),
        ("streamable_http", "requires 'url'"),
        ("sse", "requires 'url'"),
    ]:
        with pytest.raises(ValueError, match=msg):
            McpServerConfig(transport=bad_transport)  # type: ignore[arg-type]

    dest = write_scoped_mcp_json({"knowledgebase": stdio_srv}, tmp_path / "mcp.json")
    written = json.loads(dest.read_text(encoding="utf-8"))
    kb_entry = written["mcpServers"]["knowledgebase"]
    for key in ("category", "access", "ingest_tool"):
        assert key not in kb_entry
    assert kb_entry["command"] == "uv"


def test_mcp_stdio_discovery_and_allowed_tools_enforcement() -> None:
    docs_dir = REPO_ROOT / "examples" / "z_mumu_benchmark" / "literature"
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
    ro_client = McpToolClient(servers=ro_compute, cwd=REPO_ROOT)
    with pytest.raises(PermissionError, match="allowed_tools"):
        ro_client.call_tool("compute-ref", "run_smoke_test", {"command": ["echo"], "workdir": "."})

    lit_servers = resolve_role_mcp_servers(
        full_cfg, categories=["knowledgebase"], max_access="read_only"
    )
    client = McpToolClient(servers=lit_servers, cwd=REPO_ROOT)
    tool_names = [t["name"] for t in client.discover_tools()["kb-ref"]]
    assert set(tool_names) >= {"list_documents", "get_toc", "query_section", "extract_table"}

    docs_res = client.call_tool("kb-ref", "list_documents", {"tier": "core"})
    assert isinstance(docs_res, dict)
    assert docs_res["documents"][0]["doc_id"] == "core_cms_z_mumu_an"
