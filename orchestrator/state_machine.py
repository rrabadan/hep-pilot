"""Deterministic DAG state machine, Phase 0 fan-out/fan-in, and git provenance."""

from __future__ import annotations

import base64
import glob
import json
import shutil
import subprocess
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orchestrator.decision_gate import DecisionGate, GateDecision
from orchestrator.harness_adapter import (
    AgentResult,
    HarnessAdapter,
    MockHandler,
    WorkspaceContext,
    create_adapter,
)
from orchestrator.mcp_client import McpToolClient, resolve_role_mcp_servers
from orchestrator.schemas import (
    AnalysisInput,
    DagNode,
    DagPlan,
    DecisionLogEntry,
    HarnessesConfig,
    IndexedReference,
    IndexedReferences,
    IngestDocumentItem,
    IngestRequest,
    IngestResponse,
    IngestResultItem,
    McpServerConfig,
    McpServersConfig,
    NodeStatus,
    ProvenanceEntry,
    ReferenceDocument,
    RegressionTicket,
    ThresholdsConfig,
    load_dag_plan,
    load_research_requests,
    mark_tickets_resolved,
    parse_regression_tickets,
    parse_review_verdict,
    save_analysis_input,
    save_dag_plan,
    save_indexed_references,
)
from orchestrator.telemetry import (
    DEFAULT_MAX_FULL_HASH_BYTES,
    DecisionLogger,
    ProvenanceLogger,
    TelemetryManager,
    TranscriptLogger,
    hash_paths,
    is_remote_uri,
    sha256_file,
)

ROLE_CAPABILITIES: dict[str, dict[str, Any]] = {
    "lead_architect": {
        "categories": [],
        "max_access": "read_only",
        "skills": [],
    },
    "sub_literature_scout": {
        "categories": ["knowledgebase"],
        "max_access": "read_only",
        "skills": ["literature-synthesis"],
    },
    "sub_code_archaeologist": {
        "categories": ["code_archaeology"],
        "max_access": "read_only",
        "skills": ["repo-reverse-engineer"],
    },
    "sub_data_profiler": {
        "categories": ["compute"],
        "max_access": "read_only",
        "skills": [],
    },
    "implementer": {
        "categories": ["compute"],
        "max_access": "read_write",
        "skills": ["hep-stat-validation"],
    },
    "adversarial_reviewer": {
        "categories": ["knowledgebase", "code_archaeology"],
        "max_access": "read_only",
        "skills": ["plot-inspection"],
    },
}


def resolve_mcps_for_role(
    role_name: str,
    mcp_config: McpServersConfig,
    role_harness: Any = None,
) -> dict[str, Any]:
    """Resolve permitted MCP servers for a role using defaults + harnesses.yaml overrides."""
    caps = ROLE_CAPABILITIES.get(role_name, {})
    categories = list(caps.get("categories", []))
    max_access = str(caps.get("max_access", "read_only"))
    explicit_servers: list[str] | None = None

    if role_harness is not None:
        if getattr(role_harness, "mcp_categories", None) is not None:
            categories = list(role_harness.mcp_categories)
        if getattr(role_harness, "mcp_max_access", None) is not None:
            max_access = str(role_harness.mcp_max_access)
        if getattr(role_harness, "mcp_servers", None) is not None:
            explicit_servers = list(role_harness.mcp_servers)

    return resolve_role_mcp_servers(
        mcp_config,
        categories=categories,
        max_access=max_access,
        explicit_servers=explicit_servers,
    )


DEFAULT_WORKSPACE_GITIGNORE = "\n".join(
    [
        "# HEP binary datasets & serialization formats",
        "*.root",
        "*.parquet",
        "*.h5",
        "*.hdf5",
        "*.pkl",
        "*.pickle",
        "*.npz",
        "*.npy",
        "*.feather",
        "*.arrow",
        "*.hepmc",
        "*.lhe",
        "",
        "# Orchestrator transient/runtime state",
        "/.invalidated/",
        "/logs/",
        ".gemini/settings.json",
        "",
        "# Python caches",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        "",
    ]
)


class GitProvenanceManager:
    """Manages per-analysis git repository commits and provenance.jsonl records."""

    def __init__(
        self,
        workspace_dir: Path,
        logger: ProvenanceLogger,
        *,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.logger = logger
        self.max_full_hash_bytes = max_full_hash_bytes
        self._cached_data_key: tuple[str, ...] | None = None
        self._cached_data_hashes: dict[str, str] = {}

    def invalidate_data_cache(self) -> None:
        """Clear cached dataset provenance fingerprints."""
        self._cached_data_key = None
        self._cached_data_hashes = {}

    def ensure_repo(self) -> None:
        if not (self.workspace_dir / ".git").exists():
            subprocess.run(
                ["git", "init", str(self.workspace_dir)],
                capture_output=True,
                text=True,
                check=True,
            )
        gitignore = self.workspace_dir / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(DEFAULT_WORKSPACE_GITIGNORE, encoding="utf-8")
        # Keep raw agent transcripts (may echo secrets) out of provenance commits.
        exclude = self.workspace_dir / ".git" / "info" / "exclude"
        try:
            exclude.parent.mkdir(parents=True, exist_ok=True)
            existing = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
            if "/logs/" not in existing.splitlines():
                with exclude.open("a", encoding="utf-8") as fh:
                    if existing and not existing.endswith("\n"):
                        fh.write("\n")
                    fh.write("/logs/\n")
        except OSError:
            pass

    def commit_phase(
        self,
        *,
        node_id: str,
        message: str,
        artifact_paths: list[Path],
        data_paths: Sequence[str | Path] | None,
        command: str,
        status: str,
    ) -> str:
        self.ensure_repo()
        subprocess.run(
            ["git", "-C", str(self.workspace_dir), "add", "-A"],
            capture_output=True,
            text=True,
            check=True,
        )
        diff = subprocess.run(
            ["git", "-C", str(self.workspace_dir), "diff", "--cached", "--quiet"],
            capture_output=True,
            check=False,
        )
        if diff.returncode != 0:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self.workspace_dir),
                    "-c",
                    "user.name=hep-pilot",
                    "-c",
                    "user.email=hep-pilot@local",
                    "commit",
                    "-m",
                    message,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
        head = subprocess.run(
            ["git", "-C", str(self.workspace_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        commit_sha = head.stdout.strip() if head.returncode == 0 else "uncommitted"

        resolved_data = list(data_paths or [])
        # Cheap stat-only signature (no content reads) so changed/created data is re-hashed.
        cache_key = tuple(
            f"{k}={v}"
            for k, v in sorted(
                hash_paths(resolved_data, max_full_hash_bytes=0, record_missing=True).items()
            )
        )
        if self._cached_data_key != cache_key:
            self._cached_data_hashes = hash_paths(
                resolved_data,
                max_full_hash_bytes=self.max_full_hash_bytes,
                record_missing=True,
            )
            self._cached_data_key = cache_key

        entry = ProvenanceEntry(
            node_id=node_id,
            git_commit=commit_sha,
            data_hashes=dict(self._cached_data_hashes),
            artifact_hashes=hash_paths(
                artifact_paths,
                base_dir=self.workspace_dir,
                max_full_hash_bytes=self.max_full_hash_bytes,
            ),
            command=command,
            status=status,
        )
        self.logger.log(entry)
        return commit_sha


class OrchestratorEngine:
    """Deterministic control-plane state machine for HEP autonomous analyses."""

    def __init__(
        self,
        *,
        repo_root: Path,
        workspace_dir: Path,
        harnesses_config: HarnessesConfig,
        thresholds_config: ThresholdsConfig,
        mcp_config: McpServersConfig,
        mode: str = "autonomous",
        override_adapter: str | None = None,
        mock_handlers: dict[str, MockHandler] | None = None,
        decision_gate: DecisionGate | None = None,
        mcp_client: McpToolClient | None = None,
        benchmark_defect: bool = False,
        command_str: str = "hep-pilot run",
        progress_callback: Callable[[str], None] | None = None,
        max_full_hash_bytes: int = DEFAULT_MAX_FULL_HASH_BYTES,
    ) -> None:
        self.repo_root = repo_root
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.harnesses_config = harnesses_config
        self.thresholds_config = thresholds_config
        self.mcp_config = mcp_config
        self.mode = mode
        self.override_adapter = override_adapter
        self.mock_handlers = mock_handlers or {}
        self.mcp_client = mcp_client
        self.benchmark_defect = benchmark_defect
        self.command_str = command_str

        self.telemetry = TelemetryManager(self.workspace_dir)
        self.decision_logger = DecisionLogger(self.workspace_dir)
        self.provenance = GitProvenanceManager(
            self.workspace_dir,
            ProvenanceLogger(self.workspace_dir),
            max_full_hash_bytes=max_full_hash_bytes,
        )
        self.transcript_logger = TranscriptLogger(self.workspace_dir)
        self.decision_gate = decision_gate or DecisionGate(
            thresholds_config.tier1, telemetry=self.telemetry
        )

        self.progress_callback = progress_callback
        self._progress_lock = threading.Lock()
        self.total_cost_usd: float = 0.0
        self._cost_lock = threading.Lock()
        self._data_paths: list[str | Path] = []

    def _register_data_target(self, raw: str) -> None:
        cleaned = raw.strip()
        if not cleaned:
            return
        if is_remote_uri(cleaned):
            target: str | Path = cleaned
        elif glob.has_magic(cleaned):
            target = cleaned if Path(cleaned).is_absolute() else str(self.repo_root / cleaned)
        else:
            p = Path(cleaned)
            target = p if p.is_absolute() else (self.repo_root / p)
        if target not in self._data_paths:
            self._data_paths.append(target)
            self.provenance.invalidate_data_cache()

    def _total_cost_snapshot(self) -> float:
        with self._cost_lock:
            return self.total_cost_usd

    def _emit_progress(self, message: str) -> None:
        if self.progress_callback is None:
            return
        stamp = datetime.now(UTC).strftime("%H:%M:%SZ")
        line = f"[{stamp}] {message}"
        with self._progress_lock:
            try:
                self.progress_callback(line)
            except Exception:
                # Progress output is optional (e.g. BrokenPipeError on closed stderr).
                self.progress_callback = None

    @staticmethod
    def _truncate_inline(text: str, limit: int = 160) -> str:
        first = ""
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                first = " ".join(stripped.split())
                break
        if not first:
            return ""
        if len(first) <= limit:
            return first
        return first[: limit - 3] + "..."

    def _load_role_prompt(self, role_name: str) -> str:
        role_path = self.repo_root / "roles" / f"{role_name}.md"
        if role_path.exists():
            return role_path.read_text(encoding="utf-8")
        return f"You are {role_name} in the autonomous HEP analysis framework."

    def _allowed_skills_for(self, role_name: str) -> list[Path]:
        names = ROLE_CAPABILITIES.get(role_name, {}).get("skills", [])
        return [self.repo_root / "skills" / s / "SKILL.md" for s in names]

    def _mcp_for(self, role_name: str) -> dict[str, Any]:
        role_cfg = self.harnesses_config.roles.get(role_name)
        return resolve_mcps_for_role(role_name, self.mcp_config, role_cfg)

    def _adapter_for(self, role_name: str) -> HarnessAdapter:
        if role_name not in self.harnesses_config.roles:
            raise KeyError(f"Role '{role_name}' missing from harnesses.yaml")
        cfg = self.harnesses_config.roles[role_name]
        return create_adapter(
            role_name,
            cfg,
            override_adapter=self.override_adapter,
            mock_handler=self.mock_handlers.get(role_name),
            benchmark_defect=self.benchmark_defect,
        )

    def _write_transcript(self, **kwargs: Any) -> str:
        """Write a turn transcript; never let logging failures break or mask a turn."""
        try:
            log_path = self.transcript_logger.write_turn(**kwargs)
            return str(log_path.relative_to(self.workspace_dir))
        except Exception as exc:
            return f"<transcript unavailable: {exc.__class__.__name__}>"

    def _invoke_role(self, role_name: str, ctx: WorkspaceContext) -> AgentResult:
        adapter = self._adapter_for(role_name)
        adapter_name = self.override_adapter or adapter.config.adapter
        role_prompt = self._load_role_prompt(role_name)
        skills = self._allowed_skills_for(role_name)
        mcps = self._mcp_for(role_name)
        model = adapter.config.model

        self._emit_progress(f"[{ctx.node_id}] -> {role_name} ({adapter_name}/{model}) started")

        with self.telemetry.span_invoke_agent(
            agent_role=role_name,
            model=model,
            node_id=ctx.node_id,
        ) as span:
            try:
                res = adapter.run_agent(role_prompt, ctx, skills, mcps)
            except Exception as exc:
                rel_log = self._write_transcript(
                    node_id=ctx.node_id,
                    role_name=role_name,
                    adapter_name=adapter_name,
                    model=model,
                    success=False,
                    summary=f"Unhandled {exc.__class__.__name__}: {exc}",
                    error=f"{exc.__class__.__name__}: {exc}",
                    metadata={"exception_type": exc.__class__.__name__},
                )
                detail = self._truncate_inline(str(exc))
                self._emit_progress(
                    f"[{ctx.node_id}] <- {role_name} ERROR "
                    f"({exc.__class__.__name__}: {detail}) [log: {rel_log}]"
                )
                raise

            rel_log = self._write_transcript(
                node_id=ctx.node_id,
                role_name=role_name,
                adapter_name=adapter_name,
                model=model,
                success=res.success,
                summary=res.summary,
                raw_output=res.raw_output,
                raw_stderr=res.raw_stderr,
                error=res.error,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                cost_usd=res.cost_usd,
                duration_seconds=res.duration_seconds,
                metadata=res.metadata,
            )
            res.metadata.setdefault("transcript_path", rel_log)

            self.telemetry.record_usage(
                span,
                model=model,
                operation="invoke_agent",
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                duration_seconds=res.duration_seconds,
                extra_attributes={
                    "hep.agent.success": res.success,
                    "hep.agent.cost_usd": res.cost_usd,
                    "hep.agent.transcript": rel_log,
                },
            )

        with self._cost_lock:
            self.total_cost_usd += res.cost_usd
            running_total = self.total_cost_usd

        status_str = "ok" if res.success else "FAILED"
        done_msg = (
            f"[{ctx.node_id}] <- {role_name} {status_str} "
            f"({res.duration_seconds:.1f}s, in={res.input_tokens}, out={res.output_tokens}, "
            f"turn=${res.cost_usd:.4f}, total=${running_total:.4f})"
        )
        if not res.success:
            detail = self._truncate_inline(res.error or res.summary)
            done_msg += f" | {detail} [log: {rel_log}]"
        self._emit_progress(done_msg)
        return res

    @staticmethod
    def _dedupe_existing_paths(paths: list[Path]) -> list[Path]:
        seen: set[Path] = set()
        result: list[Path] = []
        for path in paths:
            if path.exists() and path not in seen:
                seen.add(path)
                result.append(path)
        return result

    def _collect_upstream_deliverables(self, plan: DagPlan, node: DagNode) -> list[Path]:
        collected: list[Path] = []
        for dep_id in node.depends_on:
            dep_dir = self.workspace_dir / "phases" / dep_id
            if not dep_dir.exists():
                continue
            dep_node = plan.get_node(dep_id)
            if dep_node.deliverables:
                for rel in dep_node.deliverables:
                    candidate = dep_dir / rel
                    if candidate.exists():
                        collected.append(candidate)
            else:
                collected.extend(
                    sorted(
                        p
                        for p in dep_dir.iterdir()
                        if p.is_file() and not p.name.startswith(".")
                    )
                )
        return collected

    def _check_budget(self) -> None:
        limit = self.thresholds_config.guardrails.max_total_cost_usd
        if self.total_cost_usd > limit:
            raise RuntimeError(
                f"Guardrail exceeded: total cost ${self.total_cost_usd:.4f} > limit ${limit:.4f}"
            )

    def run(
        self,
        *,
        goal: str,
        analysis_input: AnalysisInput | None = None,
        resume: bool = False,
        approved_gates: set[str] | None = None,
    ) -> DagPlan:
        """Execute Phase 0 (unless resuming an existing DAG) and the deterministic DAG loop."""
        approved_gate_set = approved_gates or set()
        dag_path = self.workspace_dir / "DAG_PLAN.yaml"
        spec_path = self.workspace_dir / "METHODOLOGY_SPEC.md"

        try:
            if not (resume and dag_path.exists() and spec_path.exists()):
                self._emit_progress(
                    f"Phase 0: starting (mode={self.mode}, workspace={self.workspace_dir})"
                )
                self._run_phase0(goal, analysis_input=analysis_input)
                plan = load_dag_plan(dag_path)
            else:
                plan = load_dag_plan(dag_path)
                approved_count = sum(1 for n in plan.nodes if n.status == NodeStatus.APPROVED)
                self._emit_progress(
                    f"Resuming DAG '{plan.analysis_name}' "
                    f"({approved_count}/{len(plan.nodes)} nodes approved)"
                )

            if resume and approved_gate_set:
                for node in plan.nodes:
                    if node.id in approved_gate_set and node.status == NodeStatus.HALTED_HUMAN_GATE:
                        node.status = NodeStatus.PENDING
                save_dag_plan(plan, dag_path)

            final_plan = self._run_dag_loop(plan, dag_path, approved_gate_set)
            self._emit_progress(
                f"Run finished: complete={final_plan.is_complete()}, "
                f"total_cost=${self._total_cost_snapshot():.4f}"
            )
            return final_plan
        finally:
            self.telemetry.shutdown()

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

        for ds in analysis_input.datasets:
            self._register_data_target(ds.path)

        tagged_refs: list[tuple[str, ReferenceDocument]] = [
            ("core", r) for r in analysis_input.references.core
        ] + [("broad", r) for r in analysis_input.references.broad]

        if not tagged_refs:
            return written

        self._emit_progress(
            f"Phase 0 pre-flight: preparing {len(tagged_refs)} reference(s)..."
        )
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
                                content_base64=base64.b64encode(
                                    local_path.read_bytes()
                                ).decode("ascii"),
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

            payload = IngestRequest(documents=docs_items).model_dump(
                mode="json", exclude_none=True
            )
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
                pool.submit(self._invoke_role, role, ctx): (role, ctx)
                for role, ctx in tasks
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

    def _run_dag_loop(
        self,
        plan: DagPlan,
        dag_path: Path,
        approved_gates: set[str],
    ) -> DagPlan:
        spec_path = self.workspace_dir / "METHODOLOGY_SPEC.md"
        methodology_text = spec_path.read_text(encoding="utf-8") if spec_path.exists() else ""
        tickets_path = self.workspace_dir / "REGRESSION_TICKETS.md"

        while not plan.is_complete():
            self._check_budget()
            ready = plan.ready_nodes()
            if not ready:
                halted = [n.id for n in plan.nodes if n.status == NodeStatus.HALTED_HUMAN_GATE]
                if halted:
                    return plan
                failed = [n.id for n in plan.nodes if n.status == NodeStatus.FAILED]
                raise RuntimeError(
                    f"DAG stalled with no ready nodes. Failed={failed}, Halted={halted}"
                )

            node = ready[0]
            if self.mode == "gated" and node.human_gate and node.id not in approved_gates:
                node.status = NodeStatus.HALTED_HUMAN_GATE
                save_dag_plan(plan, dag_path)
                self.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="orchestrator",
                        proposal=f"Paused at human_gate for node '{node.id}'",
                        tier2_verdict="halted_human_gate",
                    )
                )
                self._emit_progress(
                    f"[{node.id}] halted at human_gate "
                    f"(resume with --resume --approve-gate {node.id})"
                )
                return plan

            self._execute_single_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                spec_path=spec_path,
                methodology_text=methodology_text,
                tickets_path=tickets_path,
            )

        return plan

    def _execute_single_node(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        spec_path: Path,
        methodology_text: str,
        tickets_path: Path,
    ) -> None:
        phase_dir = self.workspace_dir / "phases" / node.id
        phase_dir.mkdir(parents=True, exist_ok=True)

        node.status = NodeStatus.RUNNING
        save_dag_plan(plan, dag_path)
        attempt = f" (attempt {node.retries + 1})" if node.retries > 0 else ""
        self._emit_progress(f"[{node.id}] starting node '{node.name}'{attempt}")

        open_tickets = [
            t
            for t in parse_regression_tickets(tickets_path)
            if t.status == "open" and t.target_node == node.id
        ]
        briefs_dir = self.workspace_dir / "research_briefs"
        relevant = self._dedupe_existing_paths(
            [
                spec_path,
                self.workspace_dir / "DATA_PROFILE.md",
                self.workspace_dir / "ANALYSIS_INPUT.yaml",
                self.workspace_dir / "INDEXED_REFERENCES.yaml",
                *(sorted(briefs_dir.glob("*.md")) if briefs_dir.exists() else []),
                *self._collect_upstream_deliverables(plan, node),
            ]
        )
        review_path = phase_dir / f"REVIEW_{node.id}.md"
        retry_feedback: str | None = None
        if node.retries > 0 or node.last_error:
            fb_lines = [
                f"Attempt {node.retries + 1}: previous attempt did not pass verification."
            ]
            if node.last_error:
                fb_lines.append(f"Failure reason: {node.last_error}")
            if review_path.exists():
                relevant = self._dedupe_existing_paths([*relevant, review_path])
                fb_lines.append(
                    f"Inspect the prior Tier-2 audit at {review_path} and address all findings."
                )
            retry_feedback = "\n".join(fb_lines)

        impl_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.workspace_dir,
            repo_root=self.repo_root,
            role_name="implementer",
            node_id=node.id,
            task_prompt=f"{node.name}: {node.description}\nDeliverables: {node.deliverables}",
            relevant_files=relevant,
            open_tickets=open_tickets,
            retry_feedback=retry_feedback,
        )
        impl_res = self._invoke_role("implementer", impl_ctx)
        self._check_budget()

        # TODO(async-compute): Support `JOB_HANDLE.yaml` handoff here—transition node to
        # `awaiting_job` and poll Slurm/HTCondor/PanDA/CRAB jobs via `McpToolClient`
        # before entering the Tier-1 gate, re-invoking `implementer` with logs on failure.

        # Tier-1 Gate
        node.status = NodeStatus.TIER1_GATE
        save_dag_plan(plan, dag_path)
        t1_eval = self.decision_gate.evaluate(
            node=node,
            agent_result=impl_res,
            phase_dir=phase_dir,
            methodology_excerpt=methodology_text,
            mode=self.mode,
        )
        node.last_confidence = t1_eval.confidence
        self._emit_progress(
            f"[{node.id}] Tier-1 gate: confidence={t1_eval.confidence:.2f} -> "
            f"{t1_eval.decision.value} ({self._truncate_inline(t1_eval.rationale, 120)})"
        )

        if t1_eval.decision == GateDecision.AUTO_APPROVE:
            self._approve_node(
                plan=plan,
                node=node,
                dag_path=dag_path,
                phase_dir=phase_dir,
                tickets_path=tickets_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                tier2_verdict="auto_approved_tier1",
            )
            return

        if t1_eval.decision in (GateDecision.RETRY, GateDecision.HALT_HUMAN_GATE):
            if t1_eval.decision == GateDecision.HALT_HUMAN_GATE:
                node.status = NodeStatus.HALTED_HUMAN_GATE
                node.last_error = t1_eval.rationale
                save_dag_plan(plan, dag_path)
                self.decision_logger.log(
                    DecisionLogEntry(
                        node_id=node.id,
                        agent_role="implementer",
                        proposal=impl_res.summary,
                        citations=impl_res.citations,
                        tier1_confidence=t1_eval.confidence,
                        tier2_verdict="halted_human_gate",
                    )
                )
                self._emit_progress(
                    f"[{node.id}] halted at human_gate after Tier-1 gate "
                    f"(confidence={t1_eval.confidence:.2f})"
                )
                return

            self._handle_retry(
                plan=plan,
                node=node,
                dag_path=dag_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                reason=t1_eval.rationale,
            )
            return

        # Escalate to Tier-2 Adversarial Reviewer
        node.status = NodeStatus.TIER2_REVIEW
        save_dag_plan(plan, dag_path)

        pre_open_ids = {
            t.ticket_id for t in parse_regression_tickets(tickets_path) if t.status == "open"
        }
        deliverable_paths = [
            phase_dir / rel for rel in node.deliverables if (phase_dir / rel).exists()
        ]
        reviewer_relevant = self._dedupe_existing_paths(
            [
                spec_path,
                self.workspace_dir / "DATA_PROFILE.md",
                self.workspace_dir / "INDEXED_REFERENCES.yaml",
                *deliverable_paths,
                phase_dir / "smoke_test.log",
                *self._collect_upstream_deliverables(plan, node),
            ]
        )
        t1_lines = [
            f"Tier-1 confidence: {t1_eval.confidence:.2f}",
            f"Tier-1 rationale: {t1_eval.rationale}",
        ]
        if t1_eval.findings:
            t1_lines.append(f"Tier-1 findings: {'; '.join(t1_eval.findings)}")
        rev_ctx = WorkspaceContext(
            goal=plan.goal,
            workspace_dir=self.workspace_dir,
            repo_root=self.repo_root,
            role_name="adversarial_reviewer",
            node_id=node.id,
            task_prompt=(
                f"Audit node '{node.id}' deliverables against METHODOLOGY_SPEC.md, "
                "citations, and plots. Emit REVIEW_<node>.md and append any upstream "
                "defects to REGRESSION_TICKETS.md.\n" + "\n".join(t1_lines)
            ),
            relevant_files=reviewer_relevant,
            metadata={
                "tier1_confidence": t1_eval.confidence,
                "tier1_rationale": t1_eval.rationale,
                "tier1_findings": list(t1_eval.findings),
            },
        )
        # Remove any stale review so a prior attempt's verdict can never be read as fresh.
        review_path.unlink(missing_ok=True)
        rev_res = self._invoke_role("adversarial_reviewer", rev_ctx)
        self._check_budget()

        post_tickets = parse_regression_tickets(tickets_path)
        new_tickets = [
            t for t in post_tickets if t.status == "open" and t.ticket_id not in pre_open_ids
        ]
        if new_tickets:
            self._handle_regression(
                plan=plan,
                source_node=node,
                tickets=new_tickets,
                dag_path=dag_path,
                confidence=t1_eval.confidence,
                rev_res=rev_res,
            )
            return

        file_verdict = parse_review_verdict(review_path)
        meta_verdict = str(rev_res.metadata.get("verdict", "")).strip().lower() or None
        # Fail closed: if either source is non-approved, that wins (file preferred).
        found = [v for v in (file_verdict, meta_verdict) if v]
        non_approved = [v for v in found if v != "approved"]
        verdict = non_approved[0] if non_approved else ("approved" if found else None)
        if not rev_res.success or verdict != "approved":
            if not rev_res.success:
                reason = f"Tier-2 reviewer failed: {rev_res.error or rev_res.summary}"
            elif verdict is None:
                reason = (
                    f"Tier-2 reviewer did not emit a valid Verdict in {review_path.name} "
                    f"(summary: {rev_res.summary})"
                )
            elif verdict == "regressed":
                reason = (
                    f"Tier-2 reviewer returned REGRESSED in {review_path.name} without appending "
                    f"a new open ticket to REGRESSION_TICKETS.md (summary: {rev_res.summary})"
                )
            else:
                reason = f"Tier-2 reviewer verdict '{verdict.upper()}': {rev_res.summary}"
            self._handle_retry(
                plan=plan,
                node=node,
                dag_path=dag_path,
                impl_res=impl_res,
                confidence=t1_eval.confidence,
                reason=reason,
            )
            return

        self._approve_node(
            plan=plan,
            node=node,
            dag_path=dag_path,
            phase_dir=phase_dir,
            tickets_path=tickets_path,
            impl_res=impl_res,
            confidence=t1_eval.confidence,
            tier2_verdict="approved",
        )

    def _approve_node(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        phase_dir: Path,
        tickets_path: Path,
        impl_res: AgentResult,
        confidence: float,
        tier2_verdict: str,
    ) -> None:
        node.status = NodeStatus.APPROVED
        node.last_error = None
        save_dag_plan(plan, dag_path)
        mark_tickets_resolved(node.id, tickets_path)

        self.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role="implementer",
                proposal=impl_res.summary,
                alternatives_rejected=impl_res.alternatives_rejected,
                citations=impl_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=tier2_verdict,
            )
        )
        artifact_paths = sorted(p for p in phase_dir.rglob("*") if p.is_file())
        self.provenance.commit_phase(
            node_id=node.id,
            message=f"phase({node.id}): approved ({tier2_verdict})",
            artifact_paths=artifact_paths,
            data_paths=self._data_paths,
            command=self.command_str,
            status="approved",
        )
        self._emit_progress(
            f"[{node.id}] APPROVED ({tier2_verdict}, confidence={confidence:.2f}, "
            f"total=${self._total_cost_snapshot():.4f})"
        )

    def _handle_retry(
        self,
        *,
        plan: DagPlan,
        node: DagNode,
        dag_path: Path,
        impl_res: AgentResult,
        confidence: float,
        reason: str,
    ) -> None:
        node.retries += 1
        node.last_error = reason
        max_retries = self.thresholds_config.guardrails.max_retries_per_node
        if node.retries > max_retries:
            node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            self.decision_logger.log(
                DecisionLogEntry(
                    node_id=node.id,
                    agent_role="implementer",
                    proposal=impl_res.summary,
                    citations=impl_res.citations,
                    tier1_confidence=confidence,
                    tier2_verdict="failed_max_retries",
                )
            )
            self._emit_progress(
                f"[{node.id}] FAILED (exceeded max_retries_per_node={max_retries}): "
                f"{self._truncate_inline(reason)}"
            )
            raise RuntimeError(
                f"Guardrail exceeded: node '{node.id}' exceeded "
                f"max_retries_per_node ({max_retries}). Last error: {reason}"
            )

        node.status = NodeStatus.PENDING
        save_dag_plan(plan, dag_path)
        self.decision_logger.log(
            DecisionLogEntry(
                node_id=node.id,
                agent_role="implementer",
                proposal=impl_res.summary,
                citations=impl_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=f"retry_{node.retries}",
            )
        )
        self._emit_progress(
            f"[{node.id}] retry {node.retries}/{max_retries} scheduled: "
            f"{self._truncate_inline(reason)}"
        )

    def _handle_regression(
        self,
        *,
        plan: DagPlan,
        source_node: DagNode,
        tickets: list[RegressionTicket],
        dag_path: Path,
        confidence: float,
        rev_res: AgentResult,
    ) -> None:
        # Target earliest upstream node in topological order
        topo = plan.topological_order()
        valid_targets = [t for t in tickets if t.target_node in topo]
        if not valid_targets:
            self._handle_retry(
                plan=plan,
                node=source_node,
                dag_path=dag_path,
                impl_res=rev_res,
                confidence=confidence,
                reason=(
                    f"Regression ticket targeted unknown node(s): "
                    f"{[t.target_node for t in tickets]}"
                ),
            )
            return

        primary = min(valid_targets, key=lambda t: topo.index(t.target_node))
        target_node = plan.get_node(primary.target_node)
        target_node.regression_count += 1
        max_reg = self.thresholds_config.guardrails.max_regressions_per_node
        if target_node.regression_count > max_reg:
            target_node.status = NodeStatus.FAILED
            save_dag_plan(plan, dag_path)
            raise RuntimeError(
                f"Guardrail exceeded: node '{target_node.id}' exceeded "
                f"max_regressions_per_node ({max_reg})."
            )

        # Invalidate target_node and all transitive downstream nodes (including source_node)
        affected_ids = [target_node.id, *plan.downstream_nodes(target_node.id)]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        archive_dir = self.workspace_dir / ".invalidated" / f"{stamp}_{primary.ticket_id}"
        archive_dir.mkdir(parents=True, exist_ok=True)

        for nid in affected_ids:
            phase_dir = self.workspace_dir / "phases" / nid
            if phase_dir.exists():
                dest = archive_dir / nid
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(phase_dir), str(dest))
            n = plan.get_node(nid)
            n.status = NodeStatus.REGRESSED
            n.last_error = f"Invalidated by {primary.ticket_id}: {primary.summary}"

        save_dag_plan(plan, dag_path)
        self.decision_logger.log(
            DecisionLogEntry(
                node_id=source_node.id,
                agent_role="adversarial_reviewer",
                proposal=rev_res.summary,
                citations=rev_res.citations,
                tier1_confidence=confidence,
                tier2_verdict=f"regressed->{target_node.id} ({primary.ticket_id})",
            )
        )

        # Reset invalidated nodes to pending so the deterministic loop re-executes them
        for nid in affected_ids:
            plan.get_node(nid).status = NodeStatus.PENDING
        save_dag_plan(plan, dag_path)
        self._emit_progress(
            f"[{source_node.id}] REGRESSED -> {target_node.id} "
            f"({primary.ticket_id}; invalidated {len(affected_ids)} node(s): "
            f"{', '.join(affected_ids)})"
        )
