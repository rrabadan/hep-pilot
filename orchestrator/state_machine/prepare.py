"""Planning pre-flight: input snapshot, repo state, reference resolution, library catalogue."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from orchestrator.mcp_client import McpToolClient
from orchestrator.repo_state import RepoState, capture_repo_state, resolve_local_repo
from orchestrator.schemas import (
    AnalysisInput,
    DecisionLogEntry,
    IndexedReferences,
    McpServerConfig,
    ReferenceDocument,
    redact_analysis_input,
    save_analysis_input,
    save_indexed_references,
)
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.ingest import ingest_references

_CATALOG_DESC_CHARS = 600


def _already_logged(ctx: RunContext, node_id: str, proposal: str) -> bool:
    """True if `DECISION_LOG.jsonl` already has an entry with this `(node_id, proposal)`."""
    path = ctx.decision_logger.path
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("node_id") == node_id and rec.get("proposal") == proposal:
            return True
    return False


def prepare(
    ctx: RunContext,
    analysis_input: AnalysisInput,
    catalog_names: set[str],
    *,
    reuse_existing: bool = False,
) -> tuple[list[Path], dict[str, RepoState]]:
    """Snapshot ANALYSIS_INPUT.yaml, record repo state, and resolve the manifest references.

    Returns the files written and the captured state of each local reference repo."""
    written: list[Path] = []
    input_path = ctx.workspace_dir / "ANALYSIS_INPUT.yaml"
    save_analysis_input(redact_analysis_input(analysis_input), input_path)
    written.append(input_path)

    for ds in analysis_input.datasets:
        ctx.register_data_target(ds.path, blinded=ds.blinded)
        if ds.blinded:
            for alias in ds.aliases:
                ctx.register_data_target(alias, blinded=True)
        if ds.blinded_view:
            ctx.register_data_target(ds.blinded_view, blinded=False, blinded_view=True)

    repo_states = record_repo_states(ctx, analysis_input)

    tagged_refs: list[tuple[str, ReferenceDocument]] = [
        ("core", r) for r in analysis_input.references.core
    ] + [("broad", r) for r in analysis_input.references.broad]

    if not tagged_refs:
        return written, repo_states

    refs_path = ctx.workspace_dir / "INDEXED_REFERENCES.yaml"
    if reuse_existing and refs_path.is_file():
        written.append(refs_path)
        return written, repo_states

    ctx.emit_progress(f"Planning pre-flight: preparing {len(tagged_refs)} reference(s)...")
    server_name, idx_entries = ingest_references(ctx, tagged_refs, catalog_names)

    save_indexed_references(
        IndexedReferences(server=server_name, references=idx_entries), refs_path
    )
    written.append(refs_path)
    proposal = (
        f"Prepared {len(idx_entries)} reference(s)"
        + (f" via {server_name}" if server_name else " (pre-indexed)")
    )
    if not _already_logged(ctx, "planning_ingest", proposal):
        ctx.decision_logger.log(
            DecisionLogEntry(
                node_id="planning_ingest",
                agent_role="orchestrator",
                proposal=proposal,
                citations=[e.doc_id for e in idx_entries],
            )
        )
    ctx.emit_progress(
        f"Planning pre-flight: indexed {len(idx_entries)} reference(s)"
        + (f" via {server_name}" if server_name else " (pre-indexed)")
    )
    return written, repo_states


def record_repo_states(ctx: RunContext, analysis_input: AnalysisInput) -> dict[str, RepoState]:
    """Snapshot commit/branch/dirty state of local reference repos (logged, not a new file)."""
    repo_states: dict[str, RepoState] = {}
    for repo in analysis_input.reference_repos:
        if repo.provider != "local":
            continue
        path = resolve_local_repo(repo.url, ctx.repo_root)
        state = capture_repo_state(path, repo.ref)
        repo_states[str(path)] = state
        for warning in state.warnings():
            ctx.emit_progress(f"Planning pre-flight: repo {path.name}: {warning}")
    for state in repo_states.values():
        summary = f"{Path(state.path).name}: {state.summary()}"
        ctx.emit_progress(f"Planning pre-flight: repo {summary}")
        if not _already_logged(ctx, "planning_repo_state", summary):
            ctx.decision_logger.log(
                DecisionLogEntry(
                    node_id="planning_repo_state",
                    agent_role="orchestrator",
                    proposal=summary,
                    citations=[state.commit] if state.commit else [],
                )
            )
    return repo_states


def repo_state_for(
    ctx: RunContext, repo_states: dict[str, RepoState], repo_url: str | None
) -> RepoState | None:
    if not repo_url:
        return None
    return repo_states.get(str(resolve_local_repo(repo_url, ctx.repo_root)))


def write_library_catalog(
    ctx: RunContext, core_names: Iterable[str] = ()
) -> tuple[Path | None, set[str]]:
    """List what the knowledgebase holds so the Lead Architect can plan beyond the manifest.

    Each entry carries the document's description; the core documents also get a section outline.
    """
    found = find_knowledgebase_catalog(ctx)
    if found is None or (ctx.mcp_client is None and ctx.override_adapter == "mock"):
        return None, set()
    server_name, srv = found
    client = ctx.mcp_client or McpToolClient(servers={server_name: srv}, cwd=ctx.repo_root)
    try:
        raw = client.call_tool(server_name, "list_documents", {}, node_id="planning_catalog")
    except Exception as exc:  # the catalog is advisory; never fail Planning over it
        ctx.emit_progress(f"Planning: library catalog unavailable ({exc.__class__.__name__})")
        return None, set()
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None, set()
    docs = raw.get("documents", []) if isinstance(raw, dict) else []
    names = {str(d.get("name")) for d in docs if d.get("name")}
    lines = [
        "# LIBRARY_CATALOG",
        "",
        f"Documents available in knowledgebase `{server_name}` "
        f"({len(docs)} total; showing up to 200). Scouts can search all of them, not only "
        "the ones pinned in the manifest.",
        "",
    ]
    for d in docs[:200]:
        meta = d.get("metadata") or {}
        bits = [str(meta[k]) for k in ("kind", "year", "experiment") if meta.get(k)]
        if d.get("pages"):
            bits.append(f"{d['pages']} pp")
        desc = " ".join(str(d.get("description") or "").split())[:_CATALOG_DESC_CHARS]
        lines.append(
            f"- `{d.get('name')}` — {d.get('title') or ''} ({', '.join(bits)}) {desc}".rstrip()
        )
    for name in dict.fromkeys(core_names):
        if name not in names:
            continue
        outline = _document_outline(ctx, client, server_name, name)
        if outline:
            lines += ["", f"## Outline of core document `{name}`", "", *outline]
    path = ctx.workspace_dir / "LIBRARY_CATALOG.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, names


def _document_outline(ctx: RunContext, client, server_name: str, doc: str) -> list[str]:
    """Top two levels of a document's section tree (titles and pages); advisory, never raises."""
    try:
        raw = client.call_tool(
            server_name, "get_document_structure", {"doc": doc}, node_id="planning_catalog"
        )
        data = json.loads(raw) if isinstance(raw, str) else raw
        nodes = data.get("structure", []) if isinstance(data, dict) else []
    except Exception as exc:
        ctx.emit_progress(f"Planning: outline of {doc} unavailable ({exc.__class__.__name__})")
        return []
    out: list[str] = []

    def walk(items: list, depth: int) -> None:
        for n in items:
            pages = f"pp {n.get('start_index')}-{n.get('end_index')}"
            out.append(f"{'  ' * depth}- {n.get('title')} ({pages})")
            if depth < 1:
                walk(n.get("nodes") or [], depth + 1)

    walk(nodes, 0)
    return out


def find_knowledgebase_catalog(ctx: RunContext) -> tuple[str, McpServerConfig] | None:
    for name, srv in ctx.mcp_config.mcpServers.items():
        if (
            srv.enabled
            and srv.category == "knowledgebase"
            and "list_documents" in (srv.read_only_tools or srv.allowed_tools)
        ):
            return name, srv
    return None
