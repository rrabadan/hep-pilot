---
name: literature-synthesis
description: Query an external knowledgebase MCP service (PageIndex, standard RAG, GraphRAG, etc.), distinguish pinned Core References from Broad Literature, extract exact cut/systematic tables, and format verifiable citations.
---

# Literature Synthesis Skill

Use this skill whenever querying a `knowledgebase` MCP server (whether backed by PageIndex, standard vector RAG, GraphRAG, or a custom literature database) to synthesize physics methodology or audit cuts.

## Procedure
1. **Discover Server Tools:** Inspect the configured `knowledgebase` server's tools via MCP `list_tools` so you use its exact tool and argument names (e.g., listing documents, semantic/graph/tree search, retrieving sections/chunks, or extracting tables).
2. **List & Classify Documents:** Separate pinned **Core References** (`tier: core` — Analysis Notes / baseline papers) from **Broad Literature** (`tier: broad` — PDG, general theory/experimental references). Core References take precedence for baseline event selection and binning.
3. **Retrieve Narrow-to-Wide:** Search or traverse the index to locate relevant sections (`Object Definitions`, `Event Selection`, `Signal Extraction`, `Systematic Uncertainties`) before pulling detailed passages.
4. **Extract Quantitative Claims & Tables Verbatim:** Retrieve exact prose, equations, cutflows, and systematic uncertainty tables verbatim. Never paraphrase numerical bounds or uncertainties.
5. **Format Verifiable Citations:** Attach `[<doc_id> §<section_or_page> | <Table N or Eq. M>]` to every parameter written into `research_briefs/lit_<id>.md`. See `references/citation_conventions.md`.
