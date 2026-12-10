# Knowledgebase MCP Plugin Contract

This document defines the formal plugin interface between `hep-pilot` and any external `knowledgebase` MCP server (PageIndex, vector/hybrid RAG, GraphRAG, or a custom literature database).

The framework separates **read-only retrieval** (agent-driven via dynamic MCP tool discovery) from **Planning reference ingestion** (deterministic Python-driven via `ingest_tool`).

---

## 1. Overview

| Interaction | Caller | MCP Tools Used | Contract |
| --- | --- | --- | --- |
| **Planning Pre-Flight Ingestion** | `PlanningRunner` (`state_machine/prepare.py`, `ingest.py`) | Single `ingest_tool` configured in `config/mcp_servers.json` (optional) | Strict JSON wire contract defined below (`IngestRequest` / `IngestResponse`) |
| **Literature Research & Review** | `sub_literature_scout`, `adversarial_reviewer` | `read_only_tools` (discovered dynamically via MCP `list_tools`) | Backend-agnostic; agents adapt to the server's tool schemas |

Because Planning Pre-Flight runs deterministically in Python without an LLM in the loop, any backend that opts into automatic ingestion of `ANALYSIS_INPUT.yaml` references must conform to the `ingest_tool` wire schema in Sections 3–5.

---

## 2. Registration in `config/mcp_servers.json`

Register a `knowledgebase` server under `mcpServers` with `"category": "knowledgebase"`:

```json
{
  "mcpServers": {
    "knowledgebase": {
      "category": "knowledgebase",
      "access": "read_write",
      "transport": "stdio",
      "command": "knowledgebase-mcp",
      "args": [],
      "read_only_tools": [
        "list_documents",
        "search",
        "get_document",
        "get_section"
      ],
      "ingest_tool": "ingest_documents",
      "env": {}
    }
  }
}
```

### Configuration Rules

1. **Optional `ingest_tool`:** If `ingest_tool` is omitted or `null` (or `"enabled": false`), Planning skips remote ingestion, treats every entry in `ANALYSIS_INPUT.yaml` as pre-existing (`status: "pre_indexed"`), and records resolved `doc_id`s in `workspace/INDEXED_REFERENCES.yaml`.
2. **Orchestrator-only isolation:** `ingest_tool` **must not** appear in `read_only_tools`. Read-only research roles (`sub_literature_scout`, `adversarial_reviewer`) resolve with `max_access: "read_only"`, which restricts them to `read_only_tools`.
3. **Transports:** `stdio`, `streamable_http`, and `sse` are all supported by both `McpToolClient` and `state_machine/ingest.py`.

---

## 3. Request Contract (`ingest_tool` Arguments)

The orchestrator calls `ingest_tool` once per Planning Pre-Flight run (skipped when every manifest reference is already in the library catalogue) with a single JSON object matching `IngestRequest` (`orchestrator/schemas/planning.py`).

### Input JSON Schema (Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "IngestRequest",
  "type": "object",
  "required": ["documents"],
  "additionalProperties": false,
  "properties": {
    "documents": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["source"],
        "additionalProperties": false,
        "properties": {
          "source": {
            "type": "string",
            "description": "Resolved absolute local file path (stdio), original relative/local path (when accompanied by content_base64 over HTTP/SSE), inspire:<id>, arxiv:<id>, HTTP(S) URL, or pre-indexed doc_id."
          },
          "filename": {
            "type": "string",
            "description": "Preferred filename/alias when uploading inline bytes over streamable_http or sse (defaults to ref.doc_id or basename of local path)."
          },
          "content_base64": {
            "type": "string",
            "contentEncoding": "base64",
            "description": "Base64-encoded PDF bytes, sent automatically when source resolves to a readable local file and transport is streamable_http or sse."
          },
          "tags": {
            "type": "array",
            "items": { "type": "string" },
            "default": [],
            "description": "Deduplicated sorted tags; always includes the reference tier ('core' or 'broad') plus any user tags from ANALYSIS_INPUT.yaml."
          },
          "kind": {
            "type": "string",
            "description": "Optional document kind hint from ANALYSIS_INPUT.yaml (e.g., 'internal_note', 'paper', 'pdg'). Omitted if unset."
          },
          "force": {
            "type": "boolean",
            "default": false,
            "description": "If true, request re-indexing even if the document already exists in the knowledgebase."
          }
        }
      }
    }
  }
}
```

### Field Summary

| Field | Always Sent | Type | Notes |
| --- | --- | --- | --- |
| `source` | Yes | `string` | Local resolved path (`stdio`), manifest `source` (`http`/`sse` or non-local), `inspire:<id>`, `arxiv:<id>`, `https://...`, or existing `doc_id` |
| `tags` | Yes | `list[str]` | Sorted union of `{tier}` (`"core"` or `"broad"`) and `ref.tags` |
| `force` | Yes | `bool` | Defaults to `false` |
| `kind` | When set | `string` | Omitted (`exclude_none=True`) when `null` |
| `filename` | HTTP/SSE local file | `string` | `ref.doc_id` if provided, else local file basename |
| `content_base64` | HTTP/SSE local file | `string` | Standard base64 ASCII of the local file's raw bytes |

### Payload Examples

**Local `stdio` server:**

```json
{
  "documents": [
    {
      "source": "/work/analysis/papers/CMS-AN-2023-001.pdf",
      "tags": ["baseline", "core", "z_mumu"],
      "kind": "internal_note",
      "force": false
    },
    {
      "source": "inspire:2643451",
      "tags": ["broad", "pdg"],
      "force": false
    }
  ]
}
```

**Remote `streamable_http` / `sse` server (local file auto-uploaded inline):**

```json
{
  "documents": [
    {
      "source": "./papers/CMS-AN-2023-001.pdf",
      "filename": "CMS-AN-2023-001.pdf",
      "content_base64": "JVBERi0xLjQK...",
      "tags": ["baseline", "core", "z_mumu"],
      "kind": "internal_note",
      "force": false
    }
  ]
}
```

---

## 4. Response Contract (`ingest_tool` Output)

### Accepted MCP Wire Encodings

The orchestrator (`McpToolClient` + `state_machine.prepare.prepare`) accepts either:
1. **MCP `structuredContent` dict** (recommended — returned automatically by FastMCP/MCP servers returning a JSON-serializable `dict`), or
2. **A JSON-encoded string** inside the first MCP `TextContent` block (parsed with `json.loads` when `structuredContent` is absent).

### Output JSON Schema (Draft 2020-12)

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "IngestResponse",
  "type": "object",
  "required": ["results"],
  "additionalProperties": true,
  "properties": {
    "results": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": true,
        "properties": {
          "doc_id": {
            "type": ["string", "null"],
            "description": "Canonical document identifier used by read_only_tools for retrieval and citations. Falls back to manifest doc_id or source if null/omitted."
          },
          "status": {
            "type": "string",
            "default": "unknown",
            "description": "Standard statuses: 'indexed', 'already_indexed', 'skipped', 'error'."
          },
          "error": {
            "type": ["string", "null"],
            "default": null,
            "description": "Human-readable error reason when status is 'error'; null or omitted otherwise."
          }
        }
      }
    }
  }
}
```

Backend-specific metadata (e.g., `chunks`, `pages`, `nodes`, `warnings`, `source`) is permitted at both the response root and inside each `results[i]` object (`additionalProperties: true` / `extra="allow"`).

### Response Example

```json
{
  "results": [
    {
      "source": "./papers/CMS-AN-2023-001.pdf",
      "doc_id": "CMS-AN-2023-001.pdf",
      "status": "indexed",
      "pages": 42,
      "error": null
    },
    {
      "source": "inspire:2643451",
      "doc_id": "2643451.pdf",
      "status": "already_indexed",
      "error": null
    }
  ]
}
```

---

## 5. Behavioral Requirements

1. **Positional 1-to-1 Alignment:** `results[i]` **must** correspond to `documents[i]` in the same order and length. The orchestrator pairs `tagged_refs[i]` with `results[i]` by index when constructing `workspace/INDEXED_REFERENCES.yaml`.
2. **Idempotency:** When `force` is `false` and a document is already present in the knowledgebase, return `"status": "already_indexed"` with its canonical `doc_id` rather than duplicating entries or failing.
3. **Per-Item Error Isolation:** If a single document fails (e.g., unreachable URL, corrupt PDF, or restricted path), populate that entry with `"status": "error"` and an `"error"` message instead of failing the entire batch when sibling documents succeeded.
4. **Security & Transport Hygiene (for `ingest_tool` implementers):**
   - For `content_base64` uploads, decode inside a temporary or managed staging directory, sanitize `filename` against path traversal, and enforce a configurable maximum payload size.
   - For local filesystem `source` paths, optionally restrict accessible directories with an allowlist when exposed beyond a trusted local workstation.
5. **Synchronous Execution:** Planning currently invokes `ingest_tool` synchronously. Long-running ingestion pipelines (heavy OCR, large GraphRAG builds) should either complete within the MCP call timeout or pre-populate the store externally and omit `ingest_tool` from `config/mcp_servers.json`.

---

## 6. Read-Only Retrieval Expectations

The framework does **not** hardcode retrieval tool names or signatures—research roles discover `read_only_tools` via MCP `list_tools`. To work seamlessly with `roles/sub_literature_scout.md` and `skills/literature-synthesis/SKILL.md`, retrieval tools should:

1. **Share Canonical `doc_id`s:** Retrieval tools must accept/return the exact `doc_id` values emitted by `ingest_tool` (or configured in `ANALYSIS_INPUT.yaml` when pre-indexed).
2. **Return Citable Structural Locators:** Include section titles/numbers, table/figure labels, or page identifiers alongside excerpts so agents can emit grounded citations in `[doc_id §section | table]` format.

---

## 7. Implementation References

- Wire schemas: [`orchestrator/schemas/planning.py`](../orchestrator/schemas/planning.py) (`IngestDocumentItem`, `IngestRequest`, `IngestResultItem`, `IngestResponse`, `IndexedReference`, `IndexedReferences`)
- Planning Pre-Flight caller: [`orchestrator/state_machine/ingest.py`](../orchestrator/state_machine/ingest.py) (`ingest_references`, called from `prepare`)
- Minimal reference template: [`examples/reference_mcp_servers/pageindex_server.py`](../examples/reference_mcp_servers/pageindex_server.py)
