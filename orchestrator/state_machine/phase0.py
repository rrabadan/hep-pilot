"""Phase 0 pre-flight, research fan-out/fan-in, and methodology synthesis."""

from __future__ import annotations

import base64
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.blocked import brief_is_blocked
from orchestrator.environment import EnvironmentManager
from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.mcp_client import McpToolClient
from orchestrator.repo_state import RepoState, capture_repo_state, resolve_local_repo
from orchestrator.schemas import (
    AnalysisInput,
    DecisionLogEntry,
    IndexedReference,
    IndexedReferences,
    IngestDocumentItem,
    IngestRequest,
    IngestResponse,
    IngestResultItem,
    McpServerConfig,
    ReferenceDocument,
    ResearchRequests,
    load_research_requests,
    save_analysis_input,
    save_indexed_references,
)
from orchestrator.telemetry import (
    sha256_file,
)


# `Status: BLOCKED ...` (any markdown decoration) or a heading/title ending `— BLOCKED`.
class Phase0BlockedError(RuntimeError):
    """Phase 0 cannot produce a trustworthy plan because required inputs are missing."""

    def __init__(self, blockers: list[str]) -> None:
        self.blockers = blockers
        super().__init__("Phase 0 blocked:\n" + "\n".join(f"- {b}" for b in blockers))


class Phase0Mixin:
    """Phase 0 pre-flight, research fan-out/fan-in, and methodology synthesis."""

    def _find_knowledgebase_ingestor(self) -> tuple[str, McpServerConfig] | None:
        for name, srv in self.mcp_config.mcpServers.items():
            if srv.enabled and srv.category == "knowledgebase" and srv.ingest_tool:
                return name, srv
        return None

    def _record_repo_states(self, analysis_input: AnalysisInput) -> None:
        """Snapshot commit/branch/dirty state of local reference repos (logged, not a new file)."""
        self._repo_states: dict[str, RepoState] = {}
        for repo in analysis_input.reference_repos:
            if repo.provider != "local":
                continue
            path = resolve_local_repo(repo.url, self.repo_root)
            state = capture_repo_state(path, repo.ref)
            self._repo_states[str(path)] = state
            for warning in state.warnings():
                self._emit_progress(f"Phase 0 pre-flight: repo {path.name}: {warning}")
        for state in self._repo_states.values():
            summary = f"{Path(state.path).name}: {state.summary()}"
            self._emit_progress(f"Phase 0 pre-flight: repo {summary}")
            self.decision_logger.log(
                DecisionLogEntry(
                    node_id="phase0_repo_state",
                    agent_role="orchestrator",
                    proposal=summary,
                    citations=[state.commit] if state.commit else [],
                )
            )

    def _repo_state_for(self, repo_url: str | None) -> RepoState | None:
        if not repo_url:
            return None
        states: dict[str, RepoState] = getattr(self, "_repo_states", {})
        return states.get(str(resolve_local_repo(repo_url, self.repo_root)))

    def _resolve_local_ref_path(self, source: str) -> Path | None:
        p = Path(source).expanduser()
        if p.is_file():
            return p.resolve()
        rel = (self.repo_root / source).resolve()
        if rel.is_file():
            return rel
        return None

    def _run_phase0_prepare(self, analysis_input: AnalysisInput) -> list[Path]:
        """Snapshot ANALYSIS_INPUT.yaml and invoke any configured knowledgebase ingest_tool."""
        written: list[Path] = []
        input_path = self.workspace_dir / "ANALYSIS_INPUT.yaml"
        save_analysis_input(analysis_input, input_path)
        written.append(input_path)

        env_mgr = EnvironmentManager(self.workspace_dir, analysis_input.environment)
        if env_mgr.enabled:
            self._emit_progress(
                f"Phase 0 pre-flight: bootstrapping {analysis_input.environment.manager} "
                f"environment in {self.workspace_dir}..."
            )
            env_mgr.bootstrap()
            written.extend(
                p
                for p in (env_mgr.manifest_path, self.workspace_dir / env_mgr.backend.lock)
                if p.exists()
            )

        for ds in analysis_input.datasets:
            self._register_data_target(ds.path)

        self._record_repo_states(analysis_input)

        tagged_refs: list[tuple[str, ReferenceDocument]] = [
            ("core", r) for r in analysis_input.references.core
        ] + [("broad", r) for r in analysis_input.references.broad]

        if not tagged_refs:
            return written

        self._emit_progress(f"Phase 0 pre-flight: preparing {len(tagged_refs)} reference(s)...")
        ingestor = self._find_knowledgebase_ingestor()
        should_call_mcp = ingestor is not None and (
            self.mcp_client is not None or self.override_adapter != "mock"
        )

        idx_entries: list[IndexedReference] = []
        server_name: str | None = None

        if should_call_mcp and ingestor is not None:
            server_name, srv = ingestor
            docs_items: list[IngestDocumentItem] = []
            local_hashes: list[str | None] = []
            for tier, ref in tagged_refs:
                tags = sorted({tier, *ref.tags})
                local_path = self._resolve_local_ref_path(ref.source)
                if local_path is not None:
                    local_hashes.append(sha256_file(local_path))
                    if srv.transport in ("streamable_http", "sse"):
                        docs_items.append(
                            IngestDocumentItem(
                                source=ref.source,
                                filename=ref.doc_id or local_path.name,
                                content_base64=base64.b64encode(local_path.read_bytes()).decode(
                                    "ascii"
                                ),
                                tags=tags,
                                kind=ref.kind,
                                force=ref.force,
                            )
                        )
                    else:
                        docs_items.append(
                            IngestDocumentItem(
                                source=str(local_path),
                                tags=tags,
                                kind=ref.kind,
                                force=ref.force,
                            )
                        )
                else:
                    local_hashes.append(None)
                    docs_items.append(
                        IngestDocumentItem(
                            source=ref.source,
                            tags=tags,
                            kind=ref.kind,
                            force=ref.force,
                        )
                    )

            payload = IngestRequest(documents=docs_items).model_dump(mode="json", exclude_none=True)
            client = self.mcp_client or McpToolClient(
                servers={server_name: srv},
                telemetry=self.telemetry,
                cwd=self.repo_root,
            )
            raw_resp = client.call_tool(
                server_name,
                srv.ingest_tool or "ingest_documents",
                payload,
                node_id="phase0_ingest",
            )
            if isinstance(raw_resp, str):
                raw_resp = json.loads(raw_resp)
            resp_results = (
                IngestResponse.model_validate(raw_resp).results
                if isinstance(raw_resp, dict)
                else []
            )

            for idx, (tier, ref) in enumerate(tagged_refs):
                rec = resp_results[idx] if idx < len(resp_results) else IngestResultItem()
                idx_entries.append(
                    IndexedReference(
                        source=ref.source,
                        tier=tier,  # type: ignore[arg-type]
                        doc_id=str(rec.doc_id or ref.doc_id or ref.source),
                        status=str(rec.status or "unknown"),
                        sha256=local_hashes[idx],
                        notes=ref.notes,
                        error=rec.error,
                    )
                )
        else:
            for tier, ref in tagged_refs:
                local_path = self._resolve_local_ref_path(ref.source)
                idx_entries.append(
                    IndexedReference(
                        source=ref.source,
                        tier=tier,  # type: ignore[arg-type]
                        doc_id=ref.doc_id or (local_path.name if local_path else ref.source),
                        status="pre_indexed",
                        sha256=sha256_file(local_path) if local_path else None,
                        notes=ref.notes,
                    )
                )

        refs_path = self.workspace_dir / "INDEXED_REFERENCES.yaml"
        save_indexed_references(
            IndexedReferences(server=server_name, references=idx_entries), refs_path
        )
        written.append(refs_path)
        self.decision_logger.log(
            DecisionLogEntry(
                node_id="phase0_ingest",
                agent_role="orchestrator",
                proposal=(
                    f"Prepared {len(idx_entries)} reference(s)"
                    + (f" via {server_name}" if server_name else " (pre-indexed)")
                ),
                citations=[e.doc_id for e in idx_entries],
            )
        )
        self._emit_progress(
            f"Phase 0 pre-flight: indexed {len(idx_entries)} reference(s)"
            + (f" via {server_name}" if server_name else " (pre-indexed)")
        )
        return written

    def _write_library_catalog(self) -> Path | None:
        """List what the knowledgebase holds so the Lead Architect can plan beyond the manifest."""
        found = self._find_knowledgebase_catalog()
        if found is None or (self.mcp_client is None and self.override_adapter == "mock"):
            return None
        server_name, srv = found
        client = self.mcp_client or McpToolClient(
            servers={server_name: srv}, telemetry=self.telemetry, cwd=self.repo_root
        )
        try:
            raw = client.call_tool(server_name, "list_documents", {}, node_id="phase0_catalog")
        except Exception as exc:  # the catalog is advisory; never fail Phase 0 over it
            self._emit_progress(f"Phase 0: library catalog unavailable ({exc.__class__.__name__})")
            return None
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        docs = raw.get("documents", []) if isinstance(raw, dict) else []
        lines = [
            "# LIBRARY_CATALOG",
            "",
            f"Documents available in knowledgebase `{server_name}` "
            f"({len(docs)} total; showing up to 200). Scouts can search all of them, not only "
            "the ones pinned in the manifest.",
            "",
        ]
        for d in docs[:200]:
            meta = d.get("metadata") or {}
            bits = [str(meta[k]) for k in ("kind", "year", "experiment") if meta.get(k)]
            if d.get("pages"):
                bits.append(f"{d['pages']} pp")
            desc = " ".join(str(d.get("description") or "").split())[:160]
            lines.append(
                f"- `{d.get('name')}` — {d.get('title') or ''} ({', '.join(bits)}) {desc}".rstrip()
            )
        path = self.workspace_dir / "LIBRARY_CATALOG.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def _find_knowledgebase_catalog(self) -> tuple[str, McpServerConfig] | None:
        for name, srv in self.mcp_config.mcpServers.items():
            if (
                srv.enabled
                and srv.category == "knowledgebase"
                and "list_documents" in (srv.read_only_tools or srv.allowed_tools)
            ):
                return name, srv
        return None

    def _write_missing_sources(self, requests: object) -> None:
        missing = getattr(requests, "missing_sources", [])
        if not missing:
            return
        lines = [
            "# MISSING_SOURCES",
            "",
            "Needed by the plan but not in the knowledgebase "
            "(identifiers are the architect's unverified hints; index them yourself):",
            "",
        ]
        for m in missing:
            hint = f" — hint: {m.hint}" if m.hint else ""
            lines.append(f"- {m.description}{hint}" + (f" (why: {m.reason})" if m.reason else ""))
        (self.workspace_dir / "MISSING_SOURCES.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        self._emit_progress(
            f"Phase 0: architect reports {len(missing)} missing source(s); see MISSING_SOURCES.md"
        )

    _STALE_PHASE0_ARTIFACTS = (
        "RESEARCH_REQUESTS.yaml",
        "research_briefs",
        "DATA_PROFILE.md",
        "METHODOLOGY_SPEC.md",
        "DAG_PLAN.yaml",
        "MISSING_SOURCES.md",
        "PHASE0_BLOCKERS.md",
    )

    def _archive_stale_phase0_artifacts(self) -> Path | None:
        """Move outputs of an earlier Phase 0 aside so a fresh run cannot silently reuse them."""
        stale = [
            self.workspace_dir / name
            for name in self._STALE_PHASE0_ARTIFACTS
            if (self.workspace_dir / name).exists()
        ]
        if not stale:
            return None
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = self.workspace_dir / ".invalidated" / f"{stamp}_phase0_rerun"
        dest.mkdir(parents=True, exist_ok=True)
        for path in stale:
            shutil.move(str(path), str(dest / path.name))
        self._emit_progress(
            f"Phase 0: archived {len(stale)} artifact(s) from an earlier run to "
            f"{dest.relative_to(self.workspace_dir)}"
        )
        return dest

    def _write_empty_data_profile(self, notes: str) -> None:
        body = (
            "Status: BLOCKED — no dataset paths were declared, so nothing was profiled.\n\n"
            "Branch names, event counts and the software stack are unknown. Every item that "
            "depends on them stays `TBD(data)` until a dataset is provided.\n"
        )
        if notes.strip():
            body += f"\nArchitect's notes on the data request:\n\n{notes.strip()}\n"
        (self.workspace_dir / "DATA_PROFILE.md").write_text(body, encoding="utf-8")

    def _write_blockers(self, blockers: list[str]) -> None:
        text = "# PHASE0_BLOCKERS\n\nPhase 0 stopped before synthesis. Fix these, then re-run:\n\n"
        text += "\n".join(f"- {b}" for b in blockers) + "\n"
        (self.workspace_dir / "PHASE0_BLOCKERS.md").write_text(text, encoding="utf-8")

    _FANOUT_MARKER = "research_briefs/.fanout_complete"

    def _fanout_complete(self) -> bool:
        """True if a previous run finished the sub-agent fan-out (marker, or legacy briefs)."""
        if (self.workspace_dir / self._FANOUT_MARKER).exists():
            return True
        briefs = self.workspace_dir / "research_briefs"
        return (
            briefs.is_dir()
            and any(briefs.glob("*.md"))
            and (self.workspace_dir / "DATA_PROFILE.md").exists()
        )

    def _phase0_pass1(self, goal: str, prepare_files: list[Path]) -> ResearchRequests:
        """Pass 1: Lead Architect -> RESEARCH_REQUESTS.yaml."""
        pass1_ctx = WorkspaceContext(
            goal=goal,
            workspace_dir=self.workspace_dir,
            repo_root=self.repo_root,
            role_name="lead_architect",
            node_id="phase0_pass1",
            pass_name="pass1",
            task_prompt=(
                "Decompose the goal into scoped Literature, Code-Archaeology, "
                "and Data Profile requests."
            ),
            relevant_files=prepare_files,
        )
        p1_res = self._invoke_role("lead_architect", pass1_ctx)
        if not p1_res.success:
            raise RuntimeError(f"Lead Architect Pass 1 failed: {p1_res.error or p1_res.summary}")
        self._check_budget()

        req_path = self.workspace_dir / "RESEARCH_REQUESTS.yaml"
        requests = load_research_requests(req_path)
        for p in requests.data_profile_request.data_paths:
            self._register_data_target(p)
        self._write_missing_sources(requests)

        self.decision_logger.log(
            DecisionLogEntry(
                node_id="phase0_pass1",
                agent_role="lead_architect",
                proposal=p1_res.summary,
                alternatives_rejected=p1_res.alternatives_rejected,
                citations=p1_res.citations,
            )
        )
        return requests

    def _phase0_fanout(self, goal: str, requests: ResearchRequests) -> list[Path]:
        """Parallel fan-out: Literature Scouts, Code-Archaeologists, Data Profiler."""
        tasks: list[tuple[str, WorkspaceContext]] = []
        for lq in requests.literature_queries:
            tasks.append(
                (
                    "sub_literature_scout",
                    WorkspaceContext(
                        goal=goal,
                        workspace_dir=self.workspace_dir,
                        repo_root=self.repo_root,
                        role_name="sub_literature_scout",
                        node_id=f"phase0_lit_{lq.id}",
                        task_prompt=f"{lq.topic}: {lq.query} (pinned_refs={lq.pinned_refs})",
                        metadata={"query_id": lq.id, "pinned_refs": lq.pinned_refs},
                    ),
                )
            )
        for cq in requests.code_archaeology_queries:
            repo_suffix = f", repo={cq.repo_url}@{cq.ref or 'main'}" if cq.repo_url else ""
            repo_state = self._repo_state_for(cq.repo_url)
            if repo_state is not None:
                repo_suffix += f", repo_state=[{repo_state.summary()}]"
            tasks.append(
                (
                    "sub_code_archaeologist",
                    WorkspaceContext(
                        goal=goal,
                        workspace_dir=self.workspace_dir,
                        repo_root=self.repo_root,
                        role_name="sub_code_archaeologist",
                        node_id=f"phase0_rea_{cq.id}",
                        task_prompt=(
                            f"{cq.feature}: {cq.query} (hints={cq.target_hints}{repo_suffix})"
                        ),
                        metadata={
                            "query_id": cq.id,
                            "target_hints": cq.target_hints,
                            "repo_url": cq.repo_url,
                            "provider": cq.provider,
                            "ref": cq.ref,
                            "focus": cq.focus,
                        },
                    ),
                )
            )
        if requests.data_profile_request.data_paths:
            tasks.append(
                (
                    "sub_data_profiler",
                    WorkspaceContext(
                        goal=goal,
                        workspace_dir=self.workspace_dir,
                        repo_root=self.repo_root,
                        role_name="sub_data_profiler",
                        node_id="phase0_data_profile",
                        task_prompt=(
                            f"Inspect paths={requests.data_profile_request.data_paths}, "
                            f"trees={requests.data_profile_request.expected_trees}."
                        ),
                        metadata={"data_paths": requests.data_profile_request.data_paths},
                    ),
                )
            )
        else:
            # Nothing to inspect: do not spend a turn, and do not let the profiler
            # go looking for data on its own (it has local execution, no sandbox).
            self._write_empty_data_profile(requests.data_profile_request.notes)
            self._emit_progress("Phase 0: no data paths requested; skipping the data profiler")

        max_workers = max(1, self.thresholds_config.guardrails.max_parallel_subagents)
        self._emit_progress(
            f"Phase 0 fan-out: launching {len(tasks)} sub-agent(s) (max_parallel={max_workers})"
        )
        brief_files: list[Path] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self._invoke_role, role, ctx): (role, ctx) for role, ctx in tasks
            }
            for fut in as_completed(futures):
                role, ctx = futures[fut]
                res = fut.result()
                if not res.success:
                    raise RuntimeError(
                        f"Sub-agent {role} ({ctx.node_id}) failed: {res.error or res.summary}"
                    )
                brief_files.extend(res.output_files)
                self.decision_logger.log(
                    DecisionLogEntry(
                        node_id=ctx.node_id,
                        agent_role=role,
                        proposal=res.summary,
                        alternatives_rejected=res.alternatives_rejected,
                        citations=res.citations,
                    )
                )
        self._check_budget()
        marker = self.workspace_dir / self._FANOUT_MARKER
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("fan-out finished\n", encoding="utf-8")
        return brief_files

    def _run_phase0(
        self,
        goal: str,
        *,
        analysis_input: AnalysisInput | None = None,
        allow_blocked: bool = False,
        reuse_research: bool = False,
        stop_after: str | None = None,
    ) -> bool:
        """Run Phase 0. Returns False if it stopped early at `stop_after` (pass1 | fanout)."""
        has_datasets = bool(analysis_input is not None and analysis_input.datasets)
        if not has_datasets:
            self._emit_progress(
                "Phase 0: no datasets declared; DATA_PROFILE.md will be empty and "
                "data-dependent items stay TBD."
            )

        prepare_files: list[Path] = []
        if analysis_input is not None:
            prepare_files = self._run_phase0_prepare(analysis_input)
        catalog = self._write_library_catalog()
        if catalog is not None:
            prepare_files.append(catalog)

        req_path = self.workspace_dir / "RESEARCH_REQUESTS.yaml"
        if reuse_research and req_path.exists():
            requests = load_research_requests(req_path)  # validates hand edits before any spend
            for p in requests.data_profile_request.data_paths:
                self._register_data_target(p)
            if self._fanout_complete():
                self._emit_progress(
                    "Phase 0: reusing existing RESEARCH_REQUESTS.yaml and research_briefs/ "
                    "(skipping Pass 1 and the sub-agent fan-out)"
                )
            else:
                self._emit_progress(
                    "Phase 0: reusing RESEARCH_REQUESTS.yaml (skipping Pass 1); "
                    "running the sub-agent fan-out"
                )
                self._phase0_fanout(goal, requests)
        else:
            self._archive_stale_phase0_artifacts()
            requests = self._phase0_pass1(goal, prepare_files)
            if stop_after == "pass1":
                self._emit_progress(
                    "Phase 0: stopped after Pass 1. Review/edit RESEARCH_REQUESTS.yaml, then "
                    "re-run with --resume to launch the sub-agents."
                )
                return False
            self._phase0_fanout(goal, requests)
        if stop_after == "fanout":
            self._emit_progress(
                "Phase 0: stopped after the sub-agent fan-out. Review research_briefs/, then "
                "re-run with --resume to synthesize the spec and plan."
            )
            return False

        # Pass 2: Lead Architect synthesizes METHODOLOGY_SPEC.md + DAG_PLAN.yaml
        briefs_dir = self.workspace_dir / "research_briefs"
        discovered_briefs = sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []

        blockers = []
        scanned = [*discovered_briefs]
        if has_datasets:  # an empty profile is expected, not a blocker, without datasets
            scanned.append(self.workspace_dir / "DATA_PROFILE.md")
        for path in scanned:
            marker = brief_is_blocked(path) if path.exists() else None
            if marker:
                blockers.append(f"{path.relative_to(self.workspace_dir)}: {marker}")
        if blockers and not allow_blocked:
            self._write_blockers(blockers)
            self._emit_progress(
                f"Phase 0 blocked: {len(blockers)} sub-agent output(s) marked BLOCKED "
                "(see PHASE0_BLOCKERS.md); skipping Lead Architect Pass 2."
            )
            raise Phase0BlockedError(blockers)
        relevant = self._dedupe_existing_paths(
            [
                self.workspace_dir / "ANALYSIS_INPUT.yaml",
                self.workspace_dir / "INDEXED_REFERENCES.yaml",
                req_path,
                self.workspace_dir / "DATA_PROFILE.md",
                *discovered_briefs,
            ]
        )

        pass2_ctx = WorkspaceContext(
            goal=goal,
            workspace_dir=self.workspace_dir,
            repo_root=self.repo_root,
            role_name="lead_architect",
            node_id="phase0_pass2",
            pass_name="pass2",
            task_prompt=(
                "Synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml from all collected briefs."
            ),
            relevant_files=relevant,
        )
        p2_res = self._invoke_role("lead_architect", pass2_ctx)
        if not p2_res.success:
            raise RuntimeError(f"Lead Architect Pass 2 failed: {p2_res.error or p2_res.summary}")
        self._check_budget()

        self.decision_logger.log(
            DecisionLogEntry(
                node_id="phase0_pass2",
                agent_role="lead_architect",
                proposal=p2_res.summary,
                alternatives_rejected=p2_res.alternatives_rejected,
                citations=p2_res.citations,
            )
        )
        self.provenance.commit_phase(
            node_id="phase0",
            message="phase0: synthesize METHODOLOGY_SPEC.md and DAG_PLAN.yaml",
            artifact_paths=[
                *prepare_files,
                req_path,
                self.workspace_dir / "DATA_PROFILE.md",
                self.workspace_dir / "METHODOLOGY_SPEC.md",
                self.workspace_dir / "DAG_PLAN.yaml",
                *discovered_briefs,
            ],
            data_paths=self._data_paths,
            command=self.command_str,
            status="approved",
        )
        self._emit_progress("Phase 0 complete: committed METHODOLOGY_SPEC.md and DAG_PLAN.yaml")
        return True
