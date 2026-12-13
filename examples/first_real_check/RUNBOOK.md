# First real check — runbook

Goal: find out what breaks with real agents, real PDFs, TreeRef, and a reference repo. Not physics quality.
Cost is capped at $6 (`thresholds.yaml`); the reviewer runs on every node.

## 0. Prerequisites
- `claude` CLI logged in; `pixi` on PATH; `uv sync` done in hep-pilot; `../treeref` has its `.venv`.
- A **small** dataset (one file, ~10^5 events). Not the full sample.

## 1. Fill in the kit
Copy this directory somewhere untracked (for example `workspace/kit_local/`), then edit the copy: `analysis_input.yaml` (goal, PDF paths, repo, dataset), the two `add_dirs` paths in `harnesses.yaml` (the dataset folders are added for the profiler, implementer and reviewer automatically), and the `pdg-mcp` path in `mcp_servers.json` (the run refuses to start if a path is missing or the manifest's local repo is not covered).

## 2. Index the PDFs in TreeRef first (spends your Claude subscription, not the run's budget)
```bash
cd ../treeref
cp /path/to/*.pdf pdfs/             # optional <name>.meta.json: {"kind":"internal_note","title":"...","tags":["..."]}
uv run python -m service.ingest     # idempotent by SHA-256; hep-pilot's planning phase will then report "skipped"
```
Check the page counts first; documents over TreeRef's page cap (default 60) are refused.

## 3. Clone the reference repo locally (pinned)
```bash
git clone <url> /ABS/PATH/TO/reference_repo_clone && git -C /ABS/PATH/TO/reference_repo_clone checkout <ref>
```
The clone must be checked out at the ref you want: agents read the working tree.
(Chosen over the GitHub/GitLab MCP: nothing to install or authenticate.)

## 4. Start TreeRef (separate terminal, leave running)
```bash
cd ../treeref && uv run python -m service.server      # http://127.0.0.1:8765/mcp
```
One shared HTTP server avoids several stdio processes writing the same `.pageindex/` store.
Local PDFs sent over HTTP are base64-encoded (cap 25 MB; raise `HEP_INGEST_MAX_BYTES` if needed).

## 5. Validate, then dry-run the wiring
```bash
cd ../hep-pilot
K=examples/first_real_check
uv run hep-pilot validate --config-dir $K   # resolves each role's MCP bindings; check `adversarial_reviewer` and `sub_literature_scout` list treeref
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8765/mcp   # any HTTP response means it is up
```

## 6-pre. Review the architect's plan before any sub-agent runs (about $0.2)

Add `--stop-after plan` to the Planning command. It writes `RESEARCH_REQUESTS.yaml` and
`LIBRARY_CATALOG.md`, then exits. Read and edit the queries, `pinned_refs`, `missing_sources`
and the data request. Re-run the same command with `--resume` instead: the plan step is skipped, your
edited file is validated first, and the sub-agent gather step runs from it. Use `--stop-after gather`
the same way to review `research_briefs/` before the architect's synthesis step.

## 6a. Planning only (research + spec + DAG plan, no implementers) — do this first
```bash
uv run hep-pilot run \
  --input $K/analysis_input.yaml \
  --harnesses $K/harnesses.yaml --thresholds $K/thresholds.yaml --mcp-config $K/mcp_servers.json \
  --mode gated --workspace workspace/first_real_check --planning-only
```
It stops once `DAG_PLAN.yaml` exists, so only the architect and the scout/profiler/archaeologist agents have run.
Inspect items 1–4 in section 7; edit `METHODOLOGY_SPEC.md` or `DAG_PLAN.yaml` if needed.

## 6b. Execute the DAG (implementers + reviewer)
Same command without `--planning-only`, plus `--resume` (Planning is skipped; the workspace plan is used).
After a human gate (including mandatory unblinding gates on `requires_unblinded_data: true` nodes, which pause intentionally even in `--mode autonomous`): `--resume --approve-gate <node_id>` (also pass `--input <analysis_input.yaml>` when any dataset has `blinded: true`, because workspace `ANALYSIS_INPUT.yaml` redacts blinded paths; use absolute paths for blinded datasets). Progress goes to stderr; status:
`uv run hep-pilot status --workspace workspace/first_real_check`.

If Planning finds missing inputs (any scout or archaeologist output marked `BLOCKED`; an empty `datasets:` is only a warning) it stops before synthesis,
prints the blockers, and exits with code 2. Fix the cause and re-run with `--resume`: only the
missing or BLOCKED sub-agents run again. `--allow-blocked` overrides the stop.

## 7. What to inspect (in order)
1. `workspace/first_real_check/INDEXED_REFERENCES.yaml` — all references resolved, none `failed`/`refused`.
2. `research_briefs/` — citations carry real page numbers (`[doc_id §…]`), not invented ones.
3. `DATA_PROFILE.md` — real branch names and event counts.
4. `METHODOLOGY_SPEC.md` + `DAG_PLAN.yaml` — sensible, and every number cited.
5. `phases/<node>/commands.jsonl` — what the implementer actually ran (long toy/fit runs use `hep-run --detach` -> `awaiting_job` -> `run_detached_done`, resumable mid-wait with `--resume`); `REVIEW_<node>.md` — did the reviewer catch anything real?
6. `logs/` (git-excluded) — raw transcripts for every agent turn; `provenance.jsonl` — `env_lock_hash` present.

## Known gaps for this check
- No `compute` MCP: the profiler and implementer run locally via `hep-run` (not sandboxed — run on a machine without grid credentials).
- Verify the `Bash(hep-run:*)` allowed-tools pattern actually works in `claude -p` (look for permission denials in `logs/`).
- Reviewer is the same model as the implementer here (no gemini); treat its approvals sceptically.
