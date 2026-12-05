---
name: literature-synthesis
description: Traverse PageIndex tree indices, distinguish pinned Core References from Broad Literature, extract exact cut/systematic tables, and format verifiable citations.
---

# Literature Synthesis Skill

Use this skill whenever querying a `knowledgebase` MCP server (such as `treeref` or any PageIndex store) to synthesize physics methodology or audit cuts.

## Procedure
1. **Discover Server Tools:** Inspect the configured `knowledgebase` server's tools via MCP `list_tools` so you use its exact tool and argument names (e.g., listing documents, fetching TOC/tree structure, querying sections, extracting tables).
2. **List & Classify Documents:** Separate pinned **Core References** (`tier: core` — Analysis Notes / baseline papers) from **Broad Literature** (`tier: broad` — PDG, general theory/experimental references). Core References take precedence for baseline event selection and binning.
3. **Inspect Table of Contents / Tree Index:** Traverse the document tree to locate relevant sections (`Object Definitions`, `Event Selection`, `Signal Extraction`, `Systematic Uncertainties`) instead of dumping full documents.
4. **Query Targeted Sections & Tables:** Retrieve exact prose, equations, cutflows, and systematic uncertainty tables verbatim. Never paraphrase numerical bounds or uncertainties.
5. **Format Verifiable Citations:** Attach `[<doc_id> §<section_number> | <Table N or Eq. M>]` to every parameter written into `research_briefs/lit_<id>.md`. See `references/citation_conventions.md`.
