"""Planning research: plan step planning and the sub-agent gather step."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.repo_state import RepoState
from orchestrator.schemas import (
    AnalysisInput,
    DecisionLogEntry,
    ResearchRequests,
    load_research_requests,
)
from orchestrator.state_machine.context import RunContext, truncate_inline
from orchestrator.state_machine.prepare import repo_state_for
from orchestrator.state_machine.roles import RoleRunner

GATHER_MARKER = "research_briefs/.gather_complete"


def gather_complete(ctx: RunContext) -> bool:
    """True if a previous run finished the sub-agent gather step (marker file)."""
    return (ctx.workspace_dir / GATHER_MARKER).exists()


def brief_relpath(kind: str, query_id: str) -> str:
    """Canonical workspace-relative brief path for a literature (`lit`) or code (`rea`) query."""
    return f"research_briefs/{kind}_{query_id}.md"


def profiler_data_paths(ctx: RunContext, requests: ResearchRequests) -> list[str]:
    """Visible dataset paths and declared blinded views to pass to `sub_data_profiler`."""
    paths = [p for p in requests.data_profile_request.data_paths if not ctx.is_blinded_path(p)]
    for view in ctx.blinded_views:
        view_str = str(view)
        if view_str not in paths:
            paths.append(view_str)
    return paths


def expected_gather_outputs(
    ctx: RunContext, requests: ResearchRequests, *, has_datasets: bool
) -> list[Path]:
    """Expected workspace output paths produced during the Planning gather step."""
    ws = ctx.workspace_dir
    expected = [ws / brief_relpath("lit", lq.id) for lq in requests.literature_queries]
    expected.extend(ws / brief_relpath("rea", cq.id) for cq in requests.code_archaeology_queries)
    if has_datasets or profiler_data_paths(ctx, requests):
        expected.append(ws / "DATA_PROFILE.md")
    return expected


def dataset_blinding_rules(analysis_input: AnalysisInput | None) -> list[str]:
    """Collect authoritative blinding rules declared in ANALYSIS_INPUT.yaml."""
    if analysis_input is None:
        return []
    rules: list[str] = []
    for ds in analysis_input.datasets:
        target = (ds.blinded_view or "<blinded>") if ds.blinded else ds.path
        explicit = ds.blinding_rules.strip()
        if explicit:
            rules.append(f"- `{target}`: {explicit}")
        elif ds.blinded:
            view_note = (
                f" inspect only `blinded_view` (`{ds.blinded_view}`)."
                if ds.blinded_view
                else " do not inspect any blinded files."
            )
            rules.append(f"- `{target}`: dataset is strictly `blinded: true`;{view_note}")
    return rules


def list_briefs(ctx: RunContext) -> list[Path]:
    briefs_dir = ctx.workspace_dir / "research_briefs"
    return sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []


def _finished_turns(ctx: RunContext) -> set[str]:
    """Node ids of gather turns from the latest Planning run (via DECISION_LOG.jsonl)."""
    path = ctx.workspace_dir / "DECISION_LOG.jsonl"
    done: set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        node_id = str(entry.get("node_id", ""))
        if node_id == "planning_plan":
            done.clear()
        elif str(entry.get("agent_role", "")).startswith("sub_"):
            done.add(node_id)
    return done


def _brief_matches_query(stem: str, query_id: str) -> bool:
    """True if `stem` corresponds to `query_id` (exact or `<prefix>_<query_id>`)."""
    return bool(query_id) and (stem == query_id or stem.endswith(f"_{query_id}"))


def _blocked_outputs(ctx: RunContext, tctx: WorkspaceContext) -> list[Path]:
    """Outputs of an earlier run of this turn that are marked BLOCKED."""
    if tctx.role_name == "sub_data_profiler":
        candidates = [ctx.workspace_dir / "DATA_PROFILE.md"]
    else:  # brief names vary (lit_<id>.md, lit_planning_lit_<id>.md): match on the query id
        query_id = str(tctx.metadata.get("query_id", ""))
        candidates = [b for b in list_briefs(ctx) if _brief_matches_query(b.stem, query_id)]
    return [p for p in candidates if p.exists() and brief_is_blocked(p)]


def _unattributed_blocked(ctx: RunContext, tasks: list[tuple[str, WorkspaceContext]]) -> bool:
    """True if some BLOCKED brief cannot be traced to any turn (then nothing is reused)."""
    query_ids = [str(t.metadata.get("query_id", "")) for _, t in tasks]
    return any(
        brief_is_blocked(b) and not any(_brief_matches_query(b.stem, q) for q in query_ids)
        for b in list_briefs(ctx)
    )


def report_wishlist(ctx: RunContext) -> None:
    """Print the scouts' `Wanted for the library` entries so you know what to index."""
    wanted: list[str] = []
    for brief in list_briefs(ctx):
        if not brief.name.startswith("lit_"):
            continue
        in_section = False
        for line in brief.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("## "):
                in_section = line.lower().startswith("## wanted for the library")
            elif in_section and line.lstrip().startswith(("-", "*")):
                item = line.lstrip("-* ").strip()
                if item and not item.lower().startswith("none"):
                    wanted.append(f"{brief.stem}: {truncate_inline(item, 200)}")
    if wanted:
        ctx.emit_progress(f"Planning: scouts want {len(wanted)} paper(s) added to the library:")
        for w in wanted:
            ctx.emit_progress(f"  - {w}")


def plan_research(
    ctx: RunContext, roles: RoleRunner, goal: str, prepare_files: list[Path]
) -> ResearchRequests:
    """plan step: Lead Architect -> RESEARCH_REQUESTS.yaml."""
    plan_ctx = WorkspaceContext(
        goal=goal,
        workspace_dir=ctx.workspace_dir,
        repo_root=ctx.repo_root,
        role_name="lead_architect",
        node_id="planning_plan",
        pass_name="plan",
        task_prompt=(
            "Decompose the goal into scoped Literature, Code-Archaeology, "
            "and Data Profile requests."
        ),
        relevant_files=prepare_files,
    )
    plan_res = roles.invoke("lead_architect", plan_ctx)
    if not plan_res.success:
        raise RuntimeError(f"Lead Architect plan step failed: {plan_res.error or plan_res.summary}")
    ctx.check_budget()

    req_path = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
    requests = load_research_requests(req_path, persist_repair=True)
    ctx.emit_progress(
        f"Planning: validated RESEARCH_REQUESTS.yaml "
        f"({len(requests.literature_queries)} lit, "
        f"{len(requests.code_archaeology_queries)} code, "
        f"{len(requests.data_profile_request.data_paths)} data path(s))"
    )
    if requests.missing_sources:
        ctx.emit_progress(
            f"Planning: architect reports {len(requests.missing_sources)} missing source(s) "
            "(see missing_sources in RESEARCH_REQUESTS.yaml):"
        )
        for m in requests.missing_sources:
            ctx.emit_progress(f"  - {m.description}")

    ctx.decision_logger.log(
        DecisionLogEntry(
            node_id="planning_plan",
            agent_role="lead_architect",
            proposal=plan_res.summary,
            alternatives_rejected=plan_res.alternatives_rejected,
            citations=plan_res.citations,
        )
    )
    return requests


def gather_evidence(
    ctx: RunContext,
    roles: RoleRunner,
    goal: str,
    requests: ResearchRequests,
    repo_states: dict[str, RepoState],
    *,
    analysis_input: AnalysisInput | None = None,
    reuse_finished: bool = False,
) -> list[Path]:
    """Parallel gather step: Literature Scouts, Code-Archaeologists, Data Profiler.

    With `reuse_finished` (a resumed run), turns that succeeded before and left no BLOCKED
    output are not run again; only missing or BLOCKED ones are.
    """

    def task(role: str, node_id: str, prompt: str, **metadata: object) -> WorkspaceContext:
        return WorkspaceContext(
            goal=goal,
            workspace_dir=ctx.workspace_dir,
            repo_root=ctx.repo_root,
            role_name=role,
            node_id=node_id,
            task_prompt=prompt,
            metadata=metadata,
        )

    tasks: list[tuple[str, WorkspaceContext]] = []
    for lq in requests.literature_queries:
        rel_out = brief_relpath("lit", lq.id)
        tasks.append(
            (
                "sub_literature_scout",
                task(
                    "sub_literature_scout",
                    f"planning_lit_{lq.id}",
                    f"{lq.topic}: {lq.query} (pinned_refs={lq.pinned_refs}). "
                    f"Write your brief to `{rel_out}`.",
                    query_id=lq.id,
                    pinned_refs=lq.pinned_refs,
                    output_path=rel_out,
                ),
            )
        )
    for cq in requests.code_archaeology_queries:
        rel_out = brief_relpath("rea", cq.id)
        repo_suffix = f", repo={cq.repo_url}@{cq.ref or 'main'}" if cq.repo_url else ""
        repo_state = repo_state_for(ctx, repo_states, cq.repo_url)
        if repo_state is not None:
            repo_suffix += f", repo_state=[{repo_state.summary()}]"
        tasks.append(
            (
                "sub_code_archaeologist",
                task(
                    "sub_code_archaeologist",
                    f"planning_rea_{cq.id}",
                    f"{cq.feature}: {cq.query} (hints={cq.target_hints}{repo_suffix}). "
                    f"Write your brief to `{rel_out}`.",
                    query_id=cq.id,
                    target_hints=cq.target_hints,
                    repo_url=cq.repo_url,
                    provider=cq.provider,
                    ref=cq.ref,
                    focus=cq.focus,
                    output_path=rel_out,
                ),
            )
        )
    profile = requests.data_profile_request
    profiler_paths = profiler_data_paths(ctx, requests)
    if profiler_paths:
        rules = dataset_blinding_rules(analysis_input)
        profiler_prompt = (
            f"Inspect paths={profiler_paths}, trees={profile.expected_trees}. "
            "Write your profile to `DATA_PROFILE.md`."
        )
        if rules:
            profiler_prompt += (
                "\nMandatory blinding rules from ANALYSIS_INPUT.yaml "
                "(authoritative — never loosen):\n" + "\n".join(rules)
            )
        if profile.notes.strip():
            profiler_prompt += (
                "\nArchitect notes (may only tighten, never loosen, the blinding rules above): "
                f"{profile.notes.strip()}"
            )
        tasks.append(
            (
                "sub_data_profiler",
                task(
                    "sub_data_profiler",
                    "planning_data_profile",
                    profiler_prompt,
                    data_paths=profiler_paths,
                    blinding_rules=rules,
                    output_path="DATA_PROFILE.md",
                ),
            )
        )
    else:
        # Nothing to inspect: do not spend a turn, and do not let the profiler
        # go looking for data on its own (it has local execution, no sandbox).
        write_empty_data_profile(ctx, profile.notes)
        ctx.emit_progress("Planning: no data paths requested; skipping the data profiler")

    if reuse_finished and not _unattributed_blocked(ctx, tasks):
        finished = _finished_turns(ctx)
        has_briefs = bool(list_briefs(ctx))
        has_profile = (ctx.workspace_dir / "DATA_PROFILE.md").is_file()
        rerun: list[tuple[str, WorkspaceContext]] = []
        for role, tctx in tasks:
            blocked = _blocked_outputs(ctx, tctx)
            out_rel = tctx.metadata.get("output_path")
            if out_rel:
                out_file = ctx.workspace_dir / str(out_rel)
                output_present = out_file.is_file() and out_file.stat().st_size > 0
            else:
                output_present = has_profile if role == "sub_data_profiler" else has_briefs
            if tctx.node_id in finished and not blocked and output_present:
                continue
            for path in blocked:  # a fresh turn may name its brief differently
                if path.name != "DATA_PROFILE.md":
                    path.unlink()
            rerun.append((role, tctx))
        if len(rerun) < len(tasks):
            ctx.emit_progress(
                f"Planning: reusing {len(tasks) - len(rerun)} finished sub-agent output(s); "
                f"running {len(rerun)} again"
            )
        tasks = rerun

    max_workers = max(1, ctx.thresholds_config.guardrails.max_parallel_subagents)
    ctx.emit_progress(
        f"Planning gather step: launching {len(tasks)} sub-agent(s) (max_parallel={max_workers})"
    )
    brief_files: list[Path] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(roles.invoke, role, tctx): (role, tctx) for role, tctx in tasks}
        for fut in as_completed(futures):
            role, tctx = futures[fut]
            res = fut.result()
            if not res.success:
                raise RuntimeError(
                    f"Sub-agent {role} ({tctx.node_id}) failed: {res.error or res.summary}"
                )
            brief_files.extend(res.output_files)
            ctx.decision_logger.log(
                DecisionLogEntry(
                    node_id=tctx.node_id,
                    agent_role=role,
                    proposal=res.summary,
                    alternatives_rejected=res.alternatives_rejected,
                    citations=res.citations,
                )
            )
    ctx.check_budget()
    return brief_files


def mark_gather_complete(ctx: RunContext) -> None:
    """Record that the gather step finished with no BLOCKED output, so `--resume` can reuse it."""
    marker = ctx.workspace_dir / GATHER_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("gather step finished\n", encoding="utf-8")


def write_empty_data_profile(ctx: RunContext, notes: str) -> None:
    body = (
        "Status: BLOCKED — no dataset paths were declared, so nothing was profiled.\n\n"
        "Branch names, event counts and the software stack are unknown. Every item that "
        "depends on them stays `TBD(data)` until a dataset is provided.\n"
    )
    if notes.strip():
        body += f"\nArchitect's notes on the data request:\n\n{notes.strip()}\n"
    (ctx.workspace_dir / "DATA_PROFILE.md").write_text(body, encoding="utf-8")
