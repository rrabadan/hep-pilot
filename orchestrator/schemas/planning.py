"""Planning schemas (`ANALYSIS_INPUT.yaml`, `INDEXED_REFERENCES.yaml`, `RESEARCH_REQUESTS.yaml`)."""

from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

from orchestrator.paths import BLINDED_PATH_PLACEHOLDER, is_remote_uri, local_dataset_bounds

# ---------------------------------------------------------------------------
# Per-Analysis Input Manifest (`ANALYSIS_INPUT.yaml`) & Indexed Refs
# ---------------------------------------------------------------------------


class ReferenceDocument(BaseModel):
    """Single reference paper or internal note in `ANALYSIS_INPUT.yaml`."""

    source: str
    doc_id: str | None = None
    kind: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    force: bool = False


class ReferenceSpec(BaseModel):
    """Pinned core vs. broad literature references for an analysis."""

    core: list[ReferenceDocument] = Field(default_factory=list)
    broad: list[ReferenceDocument] = Field(default_factory=list)


class ReferenceRepo(BaseModel):
    """External reference repository (GitHub/GitLab/local) to inspect."""

    url: str
    provider: Literal["github", "gitlab", "local"] = "github"
    ref: str = "main"
    focus: list[str] = Field(default_factory=list)
    notes: str = ""


class DatasetInput(BaseModel):
    """Target dataset/ntuple specification."""

    path: str
    tree: str = "Events"
    notes: str = ""
    blinded: bool = False
    blinded_view: str | None = None
    aliases: list[str] = Field(default_factory=list)
    blinding_rules: str = ""

    @model_validator(mode="after")
    def _validate_blinded_view(self) -> DatasetInput:
        if self.blinded_view is not None:
            stripped = self.blinded_view.strip()
            self.blinded_view = stripped or None
        self.aliases = [a.strip() for a in self.aliases if a.strip()]
        if self.blinded_view is not None and not self.blinded:
            raise ValueError("DatasetInput.blinded_view is only valid when blinded=True.")
        if self.aliases and not self.blinded:
            raise ValueError("DatasetInput.aliases is only valid when blinded=True.")
        if self.blinded:
            for item, label in ((self.path, "path"), *(
                (alias, "alias") for alias in self.aliases
            )):
                cleaned = item.strip()
                if cleaned == BLINDED_PATH_PLACEHOLDER:
                    continue
                if is_remote_uri(cleaned):
                    if glob.has_magic(cleaned):
                        raise ValueError(
                            f"Blinded remote URI '{item}' must be a concrete URI prefix "
                            "without wildcards."
                        )
                elif not Path(cleaned).expanduser().is_absolute():
                    raise ValueError(
                        f"Blinded dataset {label} '{item}' must be an absolute path "
                        "(or remote URI)."
                    )
            if (
                self.blinded_view is not None
                and not is_remote_uri(self.blinded_view)
                and not Path(self.blinded_view).expanduser().is_absolute()
            ):
                raise ValueError(
                    f"Blinded view path '{self.blinded_view}' must be an absolute path "
                    "(or remote URI)."
                )
        return self


class EnvironmentSpec(BaseModel):
    """Per-analysis runtime environment (workspace root), bootstrapped before execution."""

    manager: Literal["auto", "pixi", "uv", "none"] = "auto"
    channels: list[str] = Field(default_factory=lambda: ["conda-forge"])
    dependencies: list[str] = Field(default_factory=lambda: ["python>=3.12,<3.14"])
    pypi_dependencies: list[str] = Field(default_factory=list)


class AnalysisInput(BaseModel):
    """Per-analysis input manifest (`ANALYSIS_INPUT.yaml`)."""

    analysis_name: str = "hep_analysis"
    goal: str
    novel_channel: bool = False  # True: no prior measurement/search of the signal exists
    references: ReferenceSpec = Field(default_factory=ReferenceSpec)
    reference_repos: list[ReferenceRepo] = Field(default_factory=list)
    datasets: list[DatasetInput] = Field(default_factory=list)
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)

    @model_validator(mode="after")
    def _validate_blinded_directories(self, info: ValidationInfo) -> AnalysisInput:
        base = (
            info.context.get("base_dir", Path.cwd())
            if isinstance(info.context, dict)
            else Path.cwd()
        )
        blinded: list[tuple[str, Path, Path]] = []
        visible: list[tuple[str, Path]] = []
        for ds in self.datasets:
            if ds.blinded:
                for raw_blind in (ds.path, *ds.aliases):
                    bounds = local_dataset_bounds(raw_blind, base)
                    if bounds is not None:
                        blinded.append((raw_blind, bounds[0], bounds[1]))
                if ds.blinded_view:
                    view_bounds = local_dataset_bounds(ds.blinded_view, base)
                    if view_bounds is not None:
                        visible.append((ds.blinded_view, view_bounds[1]))
            else:
                bounds = local_dataset_bounds(ds.path, base)
                if bounds is not None:
                    visible.append((ds.path, bounds[1]))

        for b_raw, b_target, b_dir in blinded:
            for v_raw, v_dir in visible:
                if b_dir == v_dir or b_target.is_relative_to(v_dir):
                    raise ValueError(
                        f"Blinded dataset '{b_raw}' shares directory '{v_dir}' with visible "
                        f"dataset/view '{v_raw}'. Place blinded data in a separate directory."
                    )
        return self


def redact_analysis_input(manifest: AnalysisInput) -> AnalysisInput:
    """Return a copy of `manifest` with blinded dataset paths/aliases replaced by `<blinded>`."""
    copy = manifest.model_copy(deep=True)
    for ds in copy.datasets:
        if ds.blinded:
            ds.path = BLINDED_PATH_PLACEHOLDER
            ds.aliases = [BLINDED_PATH_PLACEHOLDER for _ in ds.aliases]
    return copy


class IndexedReference(BaseModel):
    """Resolved knowledgebase reference recorded by Planning Pre-Flight."""

    source: str
    tier: Literal["core", "broad"]
    doc_id: str
    status: str
    sha256: str | None = None
    notes: str = ""
    error: str | None = None


class IndexedReferences(BaseModel):
    """Manifest of resolved/ingested references (`INDEXED_REFERENCES.yaml`)."""

    server: str | None = None
    references: list[IndexedReference] = Field(default_factory=list)


class IngestDocumentItem(BaseModel):
    """Wire schema for a single document sent to a knowledgebase `ingest_tool`."""

    source: str
    filename: str | None = None
    content_base64: str | None = None
    tags: list[str] = Field(default_factory=list)
    kind: str | None = None
    force: bool = False


class IngestRequest(BaseModel):
    """Wire payload sent by Planning Pre-Flight to a knowledgebase `ingest_tool`."""

    documents: list[IngestDocumentItem] = Field(default_factory=list)


class IngestResultItem(BaseModel):
    """Wire schema for a single document result returned by `ingest_tool`."""

    model_config = ConfigDict(extra="allow")

    doc_id: str | None = None
    status: str = "unknown"
    error: str | None = None


class IngestResponse(BaseModel):
    """Wire response parsed from a knowledgebase `ingest_tool` call."""

    model_config = ConfigDict(extra="allow")

    results: list[IngestResultItem] = Field(default_factory=list)


def load_analysis_input(path: Path) -> AnalysisInput:
    """Load and validate an `ANALYSIS_INPUT.yaml` manifest."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AnalysisInput.model_validate(raw, context={"base_dir": path.resolve().parent})


def save_analysis_input(manifest: AnalysisInput, path: Path) -> None:
    """Serialize `ANALYSIS_INPUT.yaml`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


def load_indexed_references(path: Path) -> IndexedReferences:
    """Load `INDEXED_REFERENCES.yaml`."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return IndexedReferences.model_validate(raw)


def save_indexed_references(refs: IndexedReferences, path: Path) -> None:
    """Serialize `INDEXED_REFERENCES.yaml`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(refs.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Planning: RESEARCH_REQUESTS.yaml
# ---------------------------------------------------------------------------


class LiteratureQuery(BaseModel):
    """Single query dispatched to a Literature Scout sub-agent."""

    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    topic: str
    query: str
    pinned_refs: list[str] = Field(default_factory=list)
    required_outputs: list[str] = Field(default_factory=list)


class CodeArchaeologyQuery(BaseModel):
    """Single query dispatched to a Code-Archaeologist sub-agent."""

    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    feature: str
    query: str
    target_hints: list[str] = Field(default_factory=list)
    repo_url: str | None = None
    provider: str | None = None
    ref: str | None = None
    focus: list[str] = Field(default_factory=list)


class DataProfileRequest(BaseModel):
    """Data profiling request dispatched to the Data Profiler sub-agent."""

    data_paths: list[str] = Field(default_factory=list)
    expected_trees: list[str] = Field(default_factory=list)
    notes: str = ""


class MissingSource(BaseModel):
    """A source the analysis needs that is not in the knowledgebase (reported, not fetched)."""

    description: str
    reason: str = ""
    hint: str = ""  # title, arXiv/INSPIRE id, or report number; unverified


class ResearchRequests(BaseModel):
    """Lead Architect plan step output schema (`RESEARCH_REQUESTS.yaml`)."""

    goal: str
    literature_queries: list[LiteratureQuery] = Field(default_factory=list)
    code_archaeology_queries: list[CodeArchaeologyQuery] = Field(default_factory=list)
    data_profile_request: DataProfileRequest = Field(default_factory=DataProfileRequest)
    missing_sources: list[MissingSource] = Field(default_factory=list)
    # Architect's own expectations; NOT given to scouts (keeps their queries neutral).
    architect_priors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_queries(self) -> ResearchRequests:
        if not self.goal.strip():
            raise ValueError("ResearchRequests.goal must be non-empty.")
        for label, items in (
            ("literature_queries", self.literature_queries),
            ("code_archaeology_queries", self.code_archaeology_queries),
        ):
            seen: set[str] = set()
            dups: list[str] = []
            for item in items:
                if item.id in seen and item.id not in dups:
                    dups.append(item.id)
                seen.add(item.id)
            if dups:
                raise ValueError(f"Duplicate id(s) in {label}: {', '.join(dups)}")
        return self


class ResearchRequestsError(ValueError):
    """RESEARCH_REQUESTS.yaml is not valid YAML or does not match the schema."""


_PLAIN_SCALAR_LINE = re.compile(r"^(\s*(?:-\s+)?[A-Za-z_][\w-]*:\s+)([^\s\"'\[{|>&*!%@`#].*)$")
# A bare list item that is prose, not a `key: value` mapping item.
_PLAIN_LIST_ITEM = re.compile(r"^(\s*-\s+)(?![A-Za-z_][\w-]*:\s)([^\s\"'\[{|>&*!%@`#-].*)$")


def _quote_ambiguous_scalars(text: str) -> str:
    """Double-quote single-line plain values containing `: ` or ` #` (invalid unquoted YAML).

    Agents often write free text such as `hint: PDG [expert-prior: verify]` (or a list item
    like `- Expect ~5 fb: [expert-prior: verify]`); the inner `: ` makes it a YAML syntax
    error. Only applied as a fallback after a failed parse.
    """
    out: list[str] = []
    for line in text.splitlines():
        m = _PLAIN_SCALAR_LINE.match(line) or _PLAIN_LIST_ITEM.match(line)
        if m and (": " in m.group(2) or " #" in m.group(2)):
            value = m.group(2).replace("\\", "\\\\").replace('"', '\\"')
            line = f'{m.group(1)}"{value}"'
        out.append(line)
    return "\n".join(out) + "\n"


def load_research_requests(path: Path, *, persist_repair: bool = False) -> ResearchRequests:
    """Load and validate RESEARCH_REQUESTS.yaml (repairing unquoted `: ` in free text)."""
    if not path.is_file():
        raise ResearchRequestsError(f"{path.name} not found at {path}")
    text = path.read_text(encoding="utf-8")
    repaired_text: str | None = None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError:
        repaired_text = _quote_ambiguous_scalars(text)
        try:
            raw = yaml.safe_load(repaired_text)
        except yaml.YAMLError as exc:
            raise ResearchRequestsError(f"{path.name} is not valid YAML: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ResearchRequestsError(
            f"{path.name} must be a YAML mapping, got {type(raw).__name__}."
        )
    try:
        parsed = ResearchRequests.model_validate(raw)
    except ValidationError as exc:
        raise ResearchRequestsError(f"{path.name} does not match the schema: {exc}") from exc
    if repaired_text is not None and persist_repair:
        path.write_text(repaired_text, encoding="utf-8")
    return parsed


def save_research_requests(req: ResearchRequests, path: Path) -> None:
    """Serialize RESEARCH_REQUESTS.yaml."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(req.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
