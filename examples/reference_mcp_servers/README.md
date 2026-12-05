# Optional Reference MCP Server Templates

These stdio MCP servers (`pageindex_server.py`, `repo_archaeology_server.py`, `compute_server.py`) are **optional reference templates and offline test doubles**.

In production, `hep-dag-agent` expects independent external MCP projects configured in `config/mcp_servers.json` (for example a `knowledgebase` service such as PageIndex, standard RAG, or GraphRAG; GitHub / GitLab MCP for `code_archaeology`; and experiment/user-specific `compute` MCP servers).

To run tests or demos using these reference servers instead of external installations, pass `--mcp-config examples/z_mumu_benchmark/mcp_servers.reference.json` to `hep-orchestrator run`.
