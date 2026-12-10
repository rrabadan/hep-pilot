"""Planning research: plan step planning and the sub-agent gather step."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.repo_state import RepoState
from orchestrator.schemas import (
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


def list_briefs(ctx: RunContext) -> list[Path]:
    briefs_dir = ctx.workspace_dir / "research_briefs"
    return sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []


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
    requests = load_research_requests(req_path)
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
) -> list[Path]:
    """Parallel gather step: Literature Scouts, Code-Archaeologists, Data Profiler."""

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
        tasks.append(
            (
                "sub_literature_scout",
                task(
                    "sub_literature_scout",
                    f"planning_lit_{lq.id}",
                    f"{lq.topic}: {lq.query} (pinned_refs={lq.pinned_refs})",
                    query_id=lq.id,
                    pinned_refs=lq.pinned_refs,
                ),
            )
        )
    for cq in requests.code_archaeology_queries:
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
                    f"{cq.feature}: {cq.query} (hints={cq.target_hints}{repo_suffix})",
                    query_id=cq.id,
                    target_hints=cq.target_hints,
                    repo_url=cq.repo_url,
                    provider=cq.provider,
                    ref=cq.ref,
                    focus=cq.focus,
                ),
            )
        )
    profile = requests.data_profile_request
    if profile.data_paths:
        tasks.append(
            (
                "sub_data_profiler",
                task(
                    "sub_data_profiler",
                    "planning_data_profile",
                    f"Inspect paths={profile.data_paths}, trees={profile.expected_trees}.",
                    data_paths=profile.data_paths,
                ),
            )
        )
    else:
        # Nothing to inspect: do not spend a turn, and do not let the profiler
        # go looking for data on its own (it has local execution, no sandbox).
        write_empty_data_profile(ctx, profile.notes)
        ctx.emit_progress("Planning: no data paths requested; skipping the data profiler")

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
