"""Role capabilities, MCP resolution, and agent invocation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orchestrator.harness_adapter import (
    AgentResult,
    HarnessAdapter,
    WorkspaceContext,
    create_adapter,
)
from orchestrator.mcp_client import resolve_role_mcp_servers
from orchestrator.schemas import (
    McpServersConfig,
)
from orchestrator.state_machine.context import RunContext, truncate_inline

ROLE_CAPABILITIES: dict[str, dict[str, Any]] = {
    "lead_architect": {
        "categories": [],
        "max_access": "read_only",
        "skills": ["research-planning", "analysis-strategy", "final-report"],
    },
    "sub_literature_scout": {
        "categories": ["knowledgebase"],
        "max_access": "read_only",
        "skills": ["literature-synthesis", "final-report"],
    },
    "sub_code_archaeologist": {
        "categories": ["code_archaeology"],
        "max_access": "read_only",
        "skills": ["repo-reverse-engineer", "final-report"],
    },
    "sub_data_profiler": {
        "categories": ["compute"],
        "max_access": "read_only",
        "skills": ["final-report"],
    },
    "implementer": {
        "categories": ["compute"],
        "max_access": "read_write",
        "skills": ["hep-stat-validation", "final-report"],
    },
    "adversarial_reviewer": {
        "categories": ["knowledgebase", "code_archaeology"],
        "max_access": "read_only",
        "skills": ["plot-inspection", "final-report"],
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


# Roles that read the datasets: their sessions may open the data folders.
DATA_ROLES = frozenset({"sub_data_profiler", "implementer", "adversarial_reviewer"})


class RoleRunner:
    """Runs one agent turn: role prompt, skills, MCP servers, adapter, transcript and cost."""

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    def _load_role_prompt(self, role_name: str) -> str:
        role_path = self.ctx.repo_root / "roles" / f"{role_name}.md"
        if role_path.exists():
            return role_path.read_text(encoding="utf-8")
        return f"You are {role_name} in the autonomous HEP analysis framework."

    def _allowed_skills_for(self, role_name: str) -> list[Path]:
        names = ROLE_CAPABILITIES.get(role_name, {}).get("skills", [])
        return [self.ctx.repo_root / "skills" / s / "SKILL.md" for s in names]

    def mcp_for(self, role_name: str) -> dict[str, Any]:
        role_cfg = self.ctx.harnesses_config.roles.get(role_name)
        return resolve_mcps_for_role(role_name, self.ctx.mcp_config, role_cfg)

    def _adapter_for(self, role_name: str) -> HarnessAdapter:
        if role_name not in self.ctx.harnesses_config.roles:
            raise KeyError(f"Role '{role_name}' missing from harnesses.yaml")
        cfg = self.ctx.harnesses_config.roles[role_name]
        return create_adapter(
            role_name,
            cfg,
            override_adapter=self.ctx.override_adapter,
            mock_handler=self.ctx.mock_handlers.get(role_name),
            benchmark_defect=self.ctx.benchmark_defect,
        )

    def _write_transcript(self, **kwargs: Any) -> str:
        """Write a turn transcript; never let logging failures break or mask a turn."""
        try:
            log_path = self.ctx.transcript_logger.write_turn(**kwargs)
            return str(log_path.relative_to(self.ctx.workspace_dir))
        except Exception as exc:
            return f"<transcript unavailable: {exc.__class__.__name__}>"

    def invoke(self, role_name: str, ctx: WorkspaceContext) -> AgentResult:
        ctx.metadata.setdefault(
            "max_command_seconds",
            self.ctx.thresholds_config.guardrails.max_local_command_seconds,
        )
        include_blinded = bool(ctx.metadata.get("unblinded", False))
        if role_name in DATA_ROLES:
            ctx.metadata.setdefault(
                "data_dirs", self.ctx.data_dirs(include_blinded=include_blinded)
            )
        ctx.metadata.setdefault(
            "blinded_digests",
            [] if include_blinded else self.ctx.blinded_digests(),
        )
        adapter = self._adapter_for(role_name)
        adapter_name = self.ctx.override_adapter or adapter.config.adapter
        role_prompt = self._load_role_prompt(role_name)
        skills = self._allowed_skills_for(role_name)
        mcps = self.mcp_for(role_name)
        model = adapter.config.model

        self.ctx.emit_progress(f"[{ctx.node_id}] -> {role_name} ({adapter_name}/{model}) started")

        with self.ctx.telemetry.span_invoke_agent(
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
                detail = truncate_inline(str(exc))
                self.ctx.emit_progress(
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

            self.ctx.telemetry.record_usage(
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

        running_total = self.ctx.add_cost(res.cost_usd)

        status_str = "ok" if res.success else "FAILED"
        done_msg = (
            f"[{ctx.node_id}] <- {role_name} {status_str} "
            f"({res.duration_seconds:.1f}s, in={res.input_tokens}, out={res.output_tokens}, "
            f"turn=${res.cost_usd:.4f}, total=${running_total:.4f})"
        )
        if not res.success:
            detail = truncate_inline(res.error or res.summary)
            done_msg += f" | {detail} [log: {rel_log}]"
        self.ctx.emit_progress(done_msg)
        return res
