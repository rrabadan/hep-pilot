"""Phase 0: prepare, Pass 1, fan-out, Pass 2. Stage code lives in the sibling modules."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.schemas import AnalysisInput, load_research_requests
from orchestrator.state_machine.context import RunContext
from orchestrator.state_machine.prepare import prepare, write_library_catalog
from orchestrator.state_machine.research import (
    fanout,
    fanout_complete,
    list_briefs,
    pass1,
    report_wishlist,
)
from orchestrator.state_machine.roles import RoleRunner
from orchestrator.state_machine.synthesis import synthesize

# Outputs of an earlier Phase 0 that a fresh run moves aside instead of silently reusing.
STALE_ARTIFACTS = (
    "RESEARCH_REQUESTS.yaml",
    "research_briefs",
    "DATA_PROFILE.md",
    "METHODOLOGY_SPEC.md",
    "DAG_PLAN.yaml",
)


class Phase0BlockedError(RuntimeError):
    """Phase 0 cannot produce a trustworthy plan because required inputs are missing."""

    def __init__(self, blockers: list[str]) -> None:
        self.blockers = blockers
        super().__init__("Phase 0 blocked:\n" + "\n".join(f"- {b}" for b in blockers))


class Phase0Runner:
    """Sequences the Phase 0 stages; the work of each stage is a function in its own module."""

    def __init__(self, ctx: RunContext, roles: RoleRunner) -> None:
        self.ctx = ctx
        self.roles = roles

    def run(
        self,
        goal: str,
        *,
        analysis_input: AnalysisInput | None = None,
        allow_blocked: bool = False,
        reuse_research: bool = False,
        stop_after: str | None = None,
    ) -> bool:
        """Run Phase 0. Returns False if it stopped early at `stop_after` (pass1 | fanout)."""
        ctx, roles = self.ctx, self.roles
        has_datasets = bool(analysis_input is not None and analysis_input.datasets)
        if not has_datasets:
            ctx.emit_progress(
                "Phase 0: no datasets declared; DATA_PROFILE.md will be empty and "
                "data-dependent items stay TBD."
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
            prepare_files, repo_states = prepare(ctx, analysis_input, catalog_names)
        if catalog is not None:
            prepare_files.append(catalog)

        req_path = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        resuming = reuse_research and req_path.exists()

        # Stage 1: Pass 1 (architect plans the research)
        if resuming:
            requests = load_research_requests(req_path)  # validates hand edits before any spend
            ctx.emit_progress("Phase 0: reusing existing RESEARCH_REQUESTS.yaml (skipping Pass 1)")
        else:
            self._archive_stale_artifacts()
            requests = pass1(ctx, roles, goal, prepare_files)
        for p in requests.data_profile_request.data_paths:
            ctx.register_data_target(p)
        if stop_after == "pass1":
            ctx.emit_progress(
                "Phase 0: stopped after Pass 1. Review/edit RESEARCH_REQUESTS.yaml, then "
                "re-run with --resume to launch the sub-agents."
            )
            return False

        # Stage 2: fan-out (scouts, archaeologists, profiler)
        if resuming and fanout_complete(ctx):
            ctx.emit_progress("Phase 0: reusing research_briefs/ (skipping the fan-out)")
        else:
            if resuming:
                ctx.emit_progress("Phase 0: running the sub-agent fan-out")
            fanout(ctx, roles, goal, requests, repo_states)
        report_wishlist(ctx)
        if stop_after == "fanout":
            ctx.emit_progress(
                "Phase 0: stopped after the sub-agent fan-out. Review research_briefs/, then "
                "re-run with --resume to synthesize the spec and plan."
            )
            return False

        # Stage 3: Pass 2 (architect writes METHODOLOGY_SPEC.md + DAG_PLAN.yaml)
        self._check_blocked_inputs(has_datasets=has_datasets, allow_blocked=allow_blocked)
        synthesize(ctx, roles, goal, prepare_files)
        return True

    def _archive_stale_artifacts(self) -> Path | None:
        """Move outputs of an earlier Phase 0 aside so a fresh run cannot silently reuse them."""
        ws = self.ctx.workspace_dir
        stale = [ws / name for name in STALE_ARTIFACTS if (ws / name).exists()]
        if not stale:
            return None
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = ws / ".invalidated" / f"{stamp}_phase0_rerun"
        dest.mkdir(parents=True, exist_ok=True)
        for path in stale:
            shutil.move(str(path), str(dest / path.name))
        self.ctx.emit_progress(
            f"Phase 0: archived {len(stale)} artifact(s) from an earlier run to "
            f"{dest.relative_to(ws)}"
        )
        return dest

    def _check_blocked_inputs(self, *, has_datasets: bool, allow_blocked: bool) -> None:
        """Refuse to synthesize while a sub-agent output is marked BLOCKED."""
        ws = self.ctx.workspace_dir
        scanned = list_briefs(self.ctx)
        if has_datasets:  # an empty profile is expected, not a blocker, without datasets
            scanned.append(ws / "DATA_PROFILE.md")
        blockers = []
        for path in scanned:
            marker = brief_is_blocked(path) if path.exists() else None
            if marker:
                blockers.append(f"{path.relative_to(ws)}: {marker}")
        if blockers and not allow_blocked:
            self.ctx.emit_progress(
                f"Phase 0 blocked: {len(blockers)} sub-agent output(s) marked BLOCKED; "
                "skipping Lead Architect Pass 2."
            )
            raise Phase0BlockedError(blockers)
