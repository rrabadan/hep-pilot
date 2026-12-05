"""Reference PageIndex MCP server for tree-indexed HEP literature retrieval."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server import MCPServer

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")


@dataclass
class IndexedSection:
    section_id: str
    level: int
    title: str
    content: str
    tables: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class IndexedDocument:
    doc_id: str
    title: str
    tier: str
    path: Path
    sections: list[IndexedSection]


def _extract_markdown_tables(lines: list[str]) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    i = 0
    while i + 1 < len(lines):
        if "|" in lines[i] and _TABLE_SEP_RE.match(lines[i + 1]):
            headers = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                row = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                rows.append(row)
                j += 1
            tables.append({"headers": headers, "rows": rows})
            i = j
        else:
            i += 1
    return tables


def _parse_document(path: Path) -> IndexedDocument:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    doc_id = path.stem
    tier = "core" if doc_id.startswith("core_") else "broad"
    title = doc_id

    # Optional lightweight frontmatter lines at top (`tier: core`, `title: ...`)
    start_idx = 0
    if lines and lines[0].strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                start_idx = idx + 1
                break
            if ":" in lines[idx]:
                k, v = lines[idx].split(":", 1)
                if k.strip().lower() == "tier":
                    tier = v.strip().lower()
                elif k.strip().lower() == "title":
                    title = v.strip()

    sections: list[IndexedSection] = []
    curr_title = "Overview"
    curr_level = 1
    curr_lines: list[str] = []
    sec_num = 0

    def _flush() -> None:
        nonlocal sec_num
        body = "\n".join(curr_lines).strip()
        if body:
            sec_num += 1
            sections.append(
                IndexedSection(
                    section_id=f"s{sec_num}",
                    level=curr_level,
                    title=curr_title,
                    content=body,
                    tables=_extract_markdown_tables(curr_lines),
                )
            )

    for line in lines[start_idx:]:
        m = _HEADING_RE.match(line)
        if m:
            if curr_lines:
                _flush()
            hashes, htitle = m.group(1), m.group(2)
            if len(hashes) == 1 and title == doc_id:
                title = htitle
            curr_level = len(hashes)
            curr_title = htitle
            curr_lines = []
        else:
            curr_lines.append(line)

    if curr_lines or not sections:
        _flush()

    return IndexedDocument(doc_id=doc_id, title=title, tier=tier, path=path, sections=sections)


class PageIndexStore:
    """In-memory tree index over a directory of Markdown literature documents."""

    def __init__(self, docs_dir: Path) -> None:
        self.docs_dir = docs_dir.resolve()
        self._docs: dict[str, IndexedDocument] = {}
        if self.docs_dir.exists():
            for path in sorted(self.docs_dir.glob("*.md")):
                doc = _parse_document(path)
                self._docs[doc.doc_id] = doc

    def list_documents(self, tier: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for doc in self._docs.values():
            if tier and doc.tier != tier.lower():
                continue
            out.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "tier": doc.tier,
                    "section_count": len(doc.sections),
                }
            )
        return out

    def get_toc(self, doc_id: str) -> list[dict[str, Any]]:
        doc = self._get_doc(doc_id)
        return [
            {
                "section_id": s.section_id,
                "level": s.level,
                "title": s.title,
                "table_count": len(s.tables),
            }
            for s in doc.sections
        ]

    def query_section(self, doc_id: str, section_id: str) -> dict[str, Any]:
        doc = self._get_doc(doc_id)
        for s in doc.sections:
            if s.section_id == section_id or s.title.lower() == section_id.lower():
                return {
                    "doc_id": doc.doc_id,
                    "tier": doc.tier,
                    "section_id": s.section_id,
                    "title": s.title,
                    "content": s.content,
                    "citation": f"[{doc.doc_id} §{s.section_id} | {s.title}]",
                }
        raise KeyError(f"Section '{section_id}' not found in '{doc_id}'")

    def extract_table(self, doc_id: str, table_index: int = 0) -> dict[str, Any]:
        doc = self._get_doc(doc_id)
        all_tables: list[tuple[IndexedSection, dict[str, Any]]] = []
        for s in doc.sections:
            for t in s.tables:
                all_tables.append((s, t))
        if table_index < 0 or table_index >= len(all_tables):
            raise IndexError(
                f"Table index {table_index} out of range "
                f"(found {len(all_tables)} tables in '{doc_id}')"
            )
        sec, table = all_tables[table_index]
        return {
            "doc_id": doc.doc_id,
            "section_id": sec.section_id,
            "section_title": sec.title,
            "table_index": table_index,
            "headers": table["headers"],
            "rows": table["rows"],
            "citation": f"[{doc.doc_id} §{sec.section_id} | Table {table_index + 1}]",
        }

    def _get_doc(self, doc_id: str) -> IndexedDocument:
        if doc_id not in self._docs:
            raise KeyError(f"Unknown document '{doc_id}'")
        return self._docs[doc_id]


def create_pageindex_server(docs_dir: Path) -> MCPServer:
    """Construct the `pageindex-mcp` MCPServer instance."""
    store = PageIndexStore(docs_dir)
    server = MCPServer("pageindex-mcp")

    @server.tool()
    def list_documents(tier: str | None = None) -> dict[str, Any]:
        """List indexed literature documents, optionally filtered by tier ('core' or 'broad')."""
        return {"documents": store.list_documents(tier=tier)}

    @server.tool()
    def get_toc(doc_id: str) -> dict[str, Any]:
        """Return the hierarchical table of contents for a document."""
        return {"doc_id": doc_id, "sections": store.get_toc(doc_id)}

    @server.tool()
    def query_section(doc_id: str, section_id: str) -> dict[str, Any]:
        """Retrieve exact markdown content and citation tag for a section."""
        return store.query_section(doc_id, section_id)

    @server.tool()
    def extract_table(doc_id: str, table_index: int = 0) -> dict[str, Any]:
        """Extract a structured table (headers + rows) from a document."""
        return store.extract_table(doc_id, table_index=table_index)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run pageindex-mcp stdio server")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("examples/z_mumu_benchmark/literature"),
    )
    args = parser.parse_args(argv)
    server = create_pageindex_server(args.docs_dir)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
