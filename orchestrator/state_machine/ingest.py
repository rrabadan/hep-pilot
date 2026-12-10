"""Planning: resolve and ingest the manifest's references into the knowledgebase."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from orchestrator.mcp_client import McpToolClient
from orchestrator.schemas import (
    IndexedReference,
    IngestDocumentItem,
    IngestRequest,
    IngestResponse,
    IngestResultItem,
    McpServerConfig,
    ReferenceDocument,
)
from orchestrator.state_machine.context import RunContext
from orchestrator.telemetry import (
    sha256_file,
)


def find_knowledgebase_ingestor(ctx: RunContext) -> tuple[str, McpServerConfig] | None:
    for name, srv in ctx.mcp_config.mcpServers.items():
        if srv.enabled and srv.category == "knowledgebase" and srv.ingest_tool:
            return name, srv
    return None


def resolve_local_ref_path(ctx: RunContext, source: str) -> Path | None:
    p = Path(source).expanduser()
    if p.is_file():
        return p.resolve()
    rel = (ctx.repo_root / source).resolve()
    if rel.is_file():
        return rel
    return None


def ingest_references(
    ctx: RunContext,
    tagged_refs: list[tuple[str, ReferenceDocument]],
    catalog_names: set[str],
) -> tuple[str | None, list[IndexedReference]]:
    """Ingest the manifest's references via the knowledgebase ingest_tool, or record them as
    pre-indexed (no ingest tool, mock mode, or already in the library catalogue)."""
    ingestor = find_knowledgebase_ingestor(ctx)
    # References already in the library need no ingest (unless forced).
    already_indexed = bool(tagged_refs) and all(
        not r.force and (r.doc_id or Path(r.source).name) in catalog_names for _, r in tagged_refs
    )
    should_call_mcp = (
        ingestor is not None
        and not already_indexed
        and (ctx.mcp_client is not None or ctx.override_adapter != "mock")
    )

    idx_entries: list[IndexedReference] = []
    server_name: str | None = None

    if should_call_mcp and ingestor is not None:
        server_name, srv = ingestor
        docs_items: list[IngestDocumentItem] = []
        local_hashes: list[str | None] = []
        for tier, ref in tagged_refs:
            tags = sorted({tier, *ref.tags})
            local_path = resolve_local_ref_path(ctx, ref.source)
            if local_path is not None:
                local_hashes.append(sha256_file(local_path))
                if srv.transport in ("streamable_http", "sse"):
                    docs_items.append(
                        IngestDocumentItem(
                            source=ref.source,
                            filename=ref.doc_id or local_path.name,
                            content_base64=base64.b64encode(local_path.read_bytes()).decode(
                                "ascii"
                            ),
                            tags=tags,
                            kind=ref.kind,
                            force=ref.force,
                        )
                    )
                else:
                    docs_items.append(
                        IngestDocumentItem(
                            source=str(local_path),
                            tags=tags,
                            kind=ref.kind,
                            force=ref.force,
                        )
                    )
            else:
                local_hashes.append(None)
                docs_items.append(
                    IngestDocumentItem(
                        source=ref.source,
                        tags=tags,
                        kind=ref.kind,
                        force=ref.force,
                    )
                )

        payload = IngestRequest(documents=docs_items).model_dump(mode="json", exclude_none=True)
        client = ctx.mcp_client or McpToolClient(
            servers={server_name: srv},
            telemetry=ctx.telemetry,
            cwd=ctx.repo_root,
        )
        raw_resp = client.call_tool(
            server_name,
            srv.ingest_tool or "ingest_documents",
            payload,
            node_id="planning_ingest",
        )
        if isinstance(raw_resp, str):
            raw_resp = json.loads(raw_resp)
        resp_results = (
            IngestResponse.model_validate(raw_resp).results if isinstance(raw_resp, dict) else []
        )

        for idx, (tier, ref) in enumerate(tagged_refs):
            rec = resp_results[idx] if idx < len(resp_results) else IngestResultItem()
            idx_entries.append(
                IndexedReference(
                    source=ref.source,
                    tier=tier,  # type: ignore[arg-type]
                    doc_id=str(rec.doc_id or ref.doc_id or ref.source),
                    status=str(rec.status or "unknown"),
                    sha256=local_hashes[idx],
                    notes=ref.notes,
                    error=rec.error,
                )
            )
    else:
        for tier, ref in tagged_refs:
            local_path = resolve_local_ref_path(ctx, ref.source)
            idx_entries.append(
                IndexedReference(
                    source=ref.source,
                    tier=tier,  # type: ignore[arg-type]
                    doc_id=ref.doc_id or (local_path.name if local_path else ref.source),
                    status="pre_indexed",
                    sha256=sha256_file(local_path) if local_path else None,
                    notes=ref.notes,
                )
            )
    return server_name, idx_entries
