# First real check — runbook

Goal: validate real agents (`claude` CLI for Planning + Implementer, `agy` CLI with Gemini 4 Neon for `adversarial_reviewer`), real PDFs, TreeRef, `data-profiling`, and a reference repo end-to-end.
Cost is capped in `thresholds.yaml`; the Tier-2 reviewer runs on every passing node.

## 0. Prerequisites
- Both CLIs logged in: `claude` CLI (planning + implementation roles, receiving scoped MCPs via `--mcp-config`) and `agy` CLI (`adversarial_reviewer` with `gemini-4-neon-high`).
- `pixi` (or `uv`) on `PATH`; `uv sync` done in `hep-pilot`; `../treeref` has its `.venv`.
- Register `treeref` in `~/.gemini/config/mcp_config.json` (or `agy mcp`) so `adversarial_reviewer` (`agy`) can run literature verification against TreeRef during Phase reviews.
- A **small** dataset (one file or polarity, ~10^5 events) for the initial check.

## 1. Fill in the kit
Copy this directory to `examples/kit_local/` (gitignored via `examples/*_local/`), then edit:
- `examples/kit_local/analysis_input.yaml` (goal, PDF paths, local repo, datasets)
- `examples/kit_local/harnesses.yaml` (the `--add-dir` paths for the reference repo clone and dataset folder)
- `examples/kit_local/mcp_servers.json` (the `pdg-mcp` directory path)

## 2. Index the PDFs in TreeRef first (avoiding ingest spend during the run)
```bash
cd ../treeref
cp /path/to/*.pdf pdfs/             # optional <name>.meta.json: {"kind":"internal_note","title":"...","tags":["..."]}
uv run python -m service.ingest     # idempotent by SHA-256; hep-pilot's planning phase will report "already_indexed"
```
Check page counts first; documents over TreeRef's page cap (default 60) are refused.

## 3. Clone the reference repo locally (pinned)
```bash
git clone <url> /ABS/PATH/TO/reference_repo_clone && git -C /ABS/PATH/TO/reference_repo_clone checkout <ref>
```
The clone must be checked out at the ref you want: agents read the working tree.

## 4. Start TreeRef (separate terminal, leave running)
```bash
cd ../treeref && uv run python -m service.server      # http://127.0.0.1:8765/mcp
```
One shared HTTP server avoids multiple processes contending on `.pageindex/`. Local PDFs sent over HTTP are base64-encoded (cap 25 MB; raise `HEP_INGEST_MAX_BYTES` if needed).

## 5. Validate, then dry-run the wiring
```bash
cd ../hep-pilot
K=examples/kit_local
uv run hep-pilot validate --config-dir $K
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765/mcp   # any HTTP response means it is up
```

## 6-pre. Review the architect's plan before any sub-agent runs

Add `--stop-after plan` to the Planning command. It writes `LIBRARY_CATALOG.md` (with `init` committed) and `RESEARCH_REQUESTS.yaml`, parses and schema-validates `RESEARCH_REQUESTS.yaml`, commits it, and exits. Review/edit the queries, `pinned_refs`, `missing_sources`, and `data_profile_request`. Re-run with `--resume`: the plan step is skipped, your edits are validated, and the sub-agent gather step runs from them. Re-running without `--resume` refuses to overwrite existing Planning artifacts unless `--restart-planning` is passed. Use `--stop-after gather` the same way to review `research_briefs/` and `DATA_PROFILE.md` before synthesis.

## 6a. Planning only (research + spec + DAG plan, no implementers) — do this first
```bash
K=examples/kit_local
uv run hep-pilot run \
  --input $K/analysis_input.yaml \
  --harnesses $K/harnesses.yaml --thresholds $K/thresholds.yaml --mcp-config $K/mcp_servers.json \
  --mode gated --planning-only
```
Without `--workspace`, outputs go to `workspace/<analysis_name>/`. Inspect items 1–4 in section 7; edit `METHODOLOGY_SPEC.md` or `DAG_PLAN.yaml` if needed.

## 6b. Execute the DAG (implementers + reviewer)
Re-run the same command without `--planning-only`, adding `--resume` (Planning is skipped; `workspace/<analysis_name>/` is reused).
After a human gate (including mandatory unblinding gates on `requires_unblinded_data: true` nodes, which pause even in `--mode autonomous`): `--workspace workspace/<analysis_name> --resume --approve-gate <node_id>` (plus `--input $K/analysis_input.yaml` when blinded datasets exist). Inspect status with:
`uv run hep-pilot status --workspace workspace/<analysis_name>`.

If Planning finds missing inputs (any scout/archaeologist/profiler output marked `BLOCKED`) it stops before synthesis, prints the blockers, and exits with code 2. Fix the cause and re-run with `--resume` (`--allow-blocked` overrides the stop).

## 7. What to inspect (in order)
1. `workspace/<analysis_name>/INDEXED_REFERENCES.yaml` — all references resolved, none `failed`/`refused`.
2. `research_briefs/` — citations carry real page numbers (`[doc_id §…]`), not invented ones.
3. `DATA_PROFILE.md` — real branch names, grouped schema summary, entry counts, weight/sanity checks (bounded, no full-dataset load).
4. `METHODOLOGY_SPEC.md` + `DAG_PLAN.yaml` — sound strategy, quantitative feasibility estimate, and final `id: result` node (`RESULT.md` + `results.json`).
5. `phases/<node>/commands.jsonl` — all physics execution ran via `hep-run` (long jobs via `hep-run --detach` → `awaiting_job`); `REVIEW_<node>.md` — cross-family (`gemini-4-neon-high`) review findings.
6. `logs/` (git-excluded) — per-turn transcripts with `harness_version` and cost; `provenance.jsonl` — `orchestrator_version`, `harness_versions`, and `env_lock_hash`.

## Known gaps for this check
- No `compute` MCP: the profiler and implementer run locally via `hep-run` (not sandboxed — run on a machine without grid credentials).
- Verify the `Bash(hep-run:*)` allowed-tools pattern in `claude -p` and `agy -p --output-format json` parsing for `adversarial_reviewer` in `logs/` on the first turn.
