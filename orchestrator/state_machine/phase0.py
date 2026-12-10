"""Phase 0 pre-flight, research fan-out/fan-in, and methodology synthesis."""

from __future__ import annotations

import base64
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from orchestrator.environment import EnvironmentManager
from orchestrator.harness_adapter import (
    WorkspaceContext,
)
from orchestrator.mcp_client import McpToolClient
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
    load_research_requests,
    save_analysis_input,
    save_indexed_references,
)
from orchestrator.telemetry import (
    sha256_file,
)


class Phase0Mixin:
    """Phase 0 pre-flight, research fan-out/fan-in, and methodology synthesis."""

    def _find_knowledgebase_ingestor(self) -> tuple[str, McpServerConfig] | None:
        for name, srv in self.mcp_config.mcpServers.items():
            if srv.enabled and srv.category == "knowledgebase" and srv.ingest_tool:
                return name, srv
        return None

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

    def _run_phase0(self, goal: str, *, analysis_input: AnalysisInput | None = None) -> None:
        prepare_files: list[Path] = []
        if analysis_input is not None:
            prepare_files = self._run_phase0_prepare(analysis_input)

        # Pass 1: Lead Architect -> RESEARCH_REQUESTS.yaml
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

        self.decision_logger.log(
            DecisionLogEntry(
                node_id="phase0_pass1",
                agent_role="lead_architect",
                proposal=p1_res.summary,
                alternatives_rejected=p1_res.alternatives_rejected,
                citations=p1_res.citations,
            )
        )

        # Parallel fan-out: Literature Scouts, Code-Archaeologists, Data Profiler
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

        # Pass 2: Lead Architect synthesizes METHODOLOGY_SPEC.md + DAG_PLAN.yaml
        briefs_dir = self.workspace_dir / "research_briefs"
        discovered_briefs = sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []
        relevant = self._dedupe_existing_paths(
            [
                self.workspace_dir / "ANALYSIS_INPUT.yaml",
                self.workspace_dir / "INDEXED_REFERENCES.yaml",
                req_path,
                self.workspace_dir / "DATA_PROFILE.md",
                *brief_files,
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
