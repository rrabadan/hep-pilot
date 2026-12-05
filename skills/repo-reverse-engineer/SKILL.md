---
name: repo-reverse-engineer
description: Inspect legacy HEP codebases (C++/ROOT, Python/awkward, Combine/TRExFitter) to extract object definitions, systematic variations, and scale factor recipes without copying boilerplate.
---

# Repo Reverse-Engineering Skill

Use this skill when inspecting legacy reference repositories via a `code_archaeology` MCP server (such as GitHub or GitLab MCP) or local helper scripts.

## Procedure
1. **Discover Server Tools:** Inspect the configured `code_archaeology` MCP server via `list_tools` to identify its symbol search, regex grep, file-slice, and dependency inspection tools.
2. **Inventory Dependencies:** Inspect dependency manifests to capture framework versions (Python, ROOT, Combine, TRExFitter, coffea/awkward).
3. **Locate Physics Symbols:** Search symbols or run `python skills/repo-reverse-engineer/scripts/extract_hep_symbols.py <repo_dir>` to map functions, classes, and cut constants.
4. **Grep for Scale Factors & Systematics:** Search for patterns like `sf`, `weight`, `pt`, `eta`, `syst`, `up`, `down`, `m_ll`, `mass`.
5. **Read Exact Slices:** Read targeted line ranges to verify formulas and edge-case guards (`>=` vs `>`, absolute values, charge products).
6. **Summarize Cleanly:** Output only the distilled mathematical formulas, exact branch names, and `[repo:<path>#L<start>-L<end>]` citations into `research_briefs/rea_<id>.md`. Do not copy unused boilerplate.
