"""Planning: prepare, plan, gather, synthesize. Stage code lives in the sibling modules."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.schemas import AnalysisInput, ResearchRequests, load_research_requests
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.prepare import prepare, write_library_catalog
from orchestrator.state_machine.research import (
    expected_gather_outputs,
    gather_complete,
    gather_evidence,
    list_briefs,
    mark_gather_complete,
    plan_research,
    report_wishlist,
)
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.state_machine.synthesis import synthesize

# Outputs of an earlier Planning that a fresh run moves aside instead of silently reusing.
STALE_ARTIFACTS = (
    "RESEARCH_REQUESTS.yaml",
    "research_briefs",
    "DATA_PROFILE.md",
    "METHODOLOGY_SPEC.md",
    "DAG_PLAN.yaml",
)


class PlanningBlockedError(RuntimeError):
    """Planning cannot produce a trustworthy plan because required inputs are missing."""

    def __init__(self, blockers: list[str]) -> None:
        self.blockers = blockers
        super().__init__("Planning blocked:\n" + "\n".join(f"- {b}" for b in blockers))


class PlanningRunner:
    """Sequences the Planning stages; the work of each stage is a function in its own module."""

    def __init__(self, ctx: RunContext, roles: RoleRunner) -> None:
        self.ctx = ctx
        self.roles = roles

    def existing_artifacts(self) -> list[Path]:
        """Return existing Planning outputs in the workspace."""
        ws = self.ctx.workspace_dir
        return [ws / name for name in STALE_ARTIFACTS if (ws / name).exists()]

    def guard_can_start(self, *, reuse_research: bool, restart_planning: bool) -> None:
        """Fail fast before touching workspace artifacts or running agents."""
        if reuse_research and restart_planning:
            raise ValueError("Cannot use --resume and --restart-planning together.")
        if not reuse_research and not restart_planning:
            existing = self.existing_artifacts()
            if existing:
                names = ", ".join(p.name for p in existing)
                raise ValueError(
                    f"Workspace {self.ctx.workspace_dir} already has Planning artifact(s) "
                    f"({names}). Pass --resume to continue from them, or --restart-planning to "
                    "archive them and start Planning over."
                )

    def _register_request_data_targets(self, requests: ResearchRequests) -> None:
        for p in requests.data_profile_request.data_paths:
            if not self.ctx.is_blinded_path(p):
                self.ctx.register_data_target(p)

    def run(
        self,
        goal: str,
        *,
        analysis_input: AnalysisInput | None = None,
        allow_blocked: bool = False,
        reuse_research: bool = False,
        restart_planning: bool = False,
        stop_after: str | None = None,
    ) -> bool:
        """Run Planning. Returns False if it stopped early at `stop_after` (plan | gather)."""
        ctx, roles = self.ctx, self.roles
        self.guard_can_start(reuse_research=reuse_research, restart_planning=restart_planning)

        has_datasets = bool(analysis_input is not None and analysis_input.datasets)
        has_visible_datasets = bool(
            analysis_input is not None
            and any((not ds.blinded) or ds.blinded_view for ds in analysis_input.datasets)
        )
        if not has_datasets:
            ctx.emit_progress(
                "Planning: no datasets declared; DATA_PROFILE.md will be empty and "
                "data-dependent items stay TBD."
            )
        elif not has_visible_datasets:
            ctx.emit_progress(
                "Planning: all declared datasets are blinded with no blinded_view; "
                "DATA_PROFILE.md will cover visible data only."
            )

        # The catalogue comes first: prepare skips ingesting references that are already in it.
        core_names = (
            [ref.doc_id or Path(ref.source).name for ref in analysis_input.references.core]
            if analysis_input is not None
            else []
        )
        catalog, catalog_names = write_library_catalog(ctx, core_names)
        prepare_files: list[Path] = []
        repo_states = {}
        if analysis_input is not None:
            prepare_files, repo_states = prepare(
                ctx, analysis_input, catalog_names, reuse_existing=reuse_research
            )
        if catalog is not None:
            prepare_files.append(catalog)
        env_files = [
            ctx.workspace_dir / name
            for name in ("pixi.toml", "pixi.lock", "pyproject.toml", "uv.lock")
            if (ctx.workspace_dir / name).is_file()
        ]
        ctx.provenance.commit_init(
            artifact_paths=[*prepare_files, *env_files],
            data_paths=ctx.provenance_data_paths(include_blinded=False),
            command=ctx.command_str,
        )

        req_path = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        resuming = reuse_research and req_path.exists()

        # Stage 1: plan step (architect plans the research)
        if resuming:
            requests = load_research_requests(req_path)  # validates hand edits before any spend
            self._register_request_data_targets(requests)
            ctx.emit_progress(
                "Planning: reusing existing RESEARCH_REQUESTS.yaml (skipping plan step; "
                f"{len(requests.literature_queries)} lit, "
                f"{len(requests.code_archaeology_queries)} code, "
                f"{len(requests.data_profile_request.data_paths)} data path(s))"
            )
        else:
            self._archive_stale_artifacts()
            requests = plan_research(ctx, roles, goal, prepare_files)
            self._register_request_data_targets(requests)
            ctx.provenance.commit_phase(
                node_id="planning_plan",
                message="planning: write RESEARCH_REQUESTS.yaml",
                artifact_paths=[*prepare_files, req_path],
                data_paths=ctx.provenance_data_paths(include_blinded=False),
                command=ctx.command_str,
                status="planned",
            )
            ctx.emit_progress("Planning: committed RESEARCH_REQUESTS.yaml")
        if stop_after == "plan":
            ctx.emit_progress(
                "Planning: stopped after plan step. Review/edit RESEARCH_REQUESTS.yaml, then "
                "re-run with --resume to launch the sub-agents."
            )
            return False

        # Stage 2: gather step (scouts, archaeologists, profiler)
        expected_ready = not self._blockers(requests, has_datasets=has_visible_datasets)
        if resuming and gather_complete(ctx) and expected_ready:
            ctx.emit_progress("Planning: reusing research_briefs/ (skipping the gather step)")
        else:
            if resuming:
                ctx.emit_progress("Planning: running the sub-agent gather step")
            gather_evidence(
                ctx,
                roles,
                goal,
                requests,
                repo_states,
                analysis_input=analysis_input,
                reuse_finished=resuming,
            )
            # Every expected brief + DATA_PROFILE.md must exist and not be BLOCKED.
            if not self._blockers(requests, has_datasets=has_visible_datasets):
                mark_gather_complete(ctx)
        report_wishlist(ctx)
        self._check_blocked_inputs(
            requests, has_datasets=has_visible_datasets, allow_blocked=allow_blocked
        )
        if stop_after == "gather":
            ctx.emit_progress(
                "Planning: stopped after the sub-agent gather step. Review research_briefs/, then "
                "re-run with --resume to synthesize the spec and plan."
            )
            return False

        # Stage 3: synthesis step (architect writes METHODOLOGY_SPEC.md + DAG_PLAN.yaml)
        synthesize(ctx, roles, goal, prepare_files, requests=requests)
        return True

    def _archive_stale_artifacts(self) -> Path | None:
        """Move outputs of an earlier Planning aside so a fresh run cannot silently reuse them."""
        ws = self.ctx.workspace_dir
        stale = [ws / name for name in STALE_ARTIFACTS if (ws / name).exists()]
        if not stale:
            return None
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = ws / ".invalidated" / f"{stamp}_planning_rerun"
        dest.mkdir(parents=True, exist_ok=True)
        for path in stale:
            shutil.move(str(path), str(dest / path.name))
        self.ctx.emit_progress(
            f"Planning: archived {len(stale)} artifact(s) from an earlier run to "
            f"{dest.relative_to(ws)}"
        )
        return dest

    def _blockers(self, requests: ResearchRequests, *, has_datasets: bool) -> list[str]:
        """Missing, empty, or BLOCKED Planning gather outputs."""
        ws = self.ctx.workspace_dir
        expected = expected_gather_outputs(self.ctx, requests, has_datasets=has_datasets)
        expected_set = set(expected)
        blockers: list[str] = []
        for path in expected:
            rel = path.relative_to(ws)
            if not path.is_file() or path.stat().st_size == 0:
                blockers.append(f"{rel}: Status: BLOCKED — missing expected output")
            else:
                marker = brief_is_blocked(path)
                if marker:
                    blockers.append(f"{rel}: {marker}")
        for path in list_briefs(self.ctx):
            if path in expected_set:
                continue
            marker = brief_is_blocked(path)
            if marker:
                blockers.append(f"{path.relative_to(ws)}: {marker}")
        return blockers

    def _check_blocked_inputs(
        self, requests: ResearchRequests, *, has_datasets: bool, allow_blocked: bool
    ) -> None:
        """Refuse to synthesize or finish gather while an output is missing or BLOCKED."""
        blockers = self._blockers(requests, has_datasets=has_datasets)
        if blockers and not allow_blocked:
            self.ctx.emit_progress(
                f"Planning blocked: {len(blockers)} sub-agent output(s) missing or BLOCKED."
            )
            raise PlanningBlockedError(blockers)
