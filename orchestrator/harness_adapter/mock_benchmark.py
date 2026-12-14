"""Deterministic offline mock adapter and Z->mu+mu- open-data benchmark runner."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from orchestrator.harness_adapter.base import (
    AgentResult,
    HarnessAdapter,
    MockHandler,
    WorkspaceContext,
)
from orchestrator.schemas import (
    CodeArchaeologyQuery,
    DagNode,
    DagPlan,
    DataProfileRequest,
    LiteratureQuery,
    McpServerConfig,
    RegressionTicket,
    ResearchRequests,
    RoleHarnessConfig,
    append_regression_ticket,
    save_dag_plan,
    save_research_requests,
)


def _record_run(phase_dir: Path, exit_code: int) -> None:
    """Append a `hep-run`-style record so Tier-1 sees the scripted run."""
    rec = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "kind": "run",
        "exit_code": exit_code,
    }
    with (phase_dir / "commands.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


class MockAdapter(HarnessAdapter):
    """Deterministic offline adapter with injectable handlers and Z->mumu benchmark mode."""

    def __init__(
        self,
        config: RoleHarnessConfig,
        handler: MockHandler | None = None,
        *,
        benchmark_defect: bool = False,
    ) -> None:
        super().__init__(config)
        self._handler = handler
        self.benchmark_defect = benchmark_defect

    def run_agent(
        self,
        role_prompt: str,
        workspace_context: WorkspaceContext,
        allowed_skills: list[Path],
        mcp_config: dict[str, McpServerConfig],
    ) -> AgentResult:
        if self._handler is not None:
            return self._handler(role_prompt, workspace_context, allowed_skills, mcp_config)
        return _BenchmarkMockRunner(self.config, benchmark_defect=self.benchmark_defect).execute(
            workspace_context
        )


class _BenchmarkMockRunner:
    """Offline deterministic execution for the Z->mu+mu- open-data benchmark."""

    def __init__(self, config: RoleHarnessConfig, *, benchmark_defect: bool) -> None:
        self.config = config
        self.benchmark_defect = benchmark_defect

    def execute(self, ctx: WorkspaceContext) -> AgentResult:
        start = time.monotonic()
        role = ctx.role_name
        if role == "lead_architect":
            if ctx.pass_name == "plan":
                res = self._lead_architect_plan(ctx)
            else:
                res = self._lead_architect_synthesize(ctx)
        elif role == "sub_literature_scout":
            res = self._literature_scout(ctx)
        elif role == "sub_code_archaeologist":
            res = self._code_archaeologist(ctx)
        elif role == "sub_data_profiler":
            res = self._data_profiler(ctx)
        elif role == "implementer":
            res = self._implementer(ctx)
        elif role == "adversarial_reviewer":
            res = self._adversarial_reviewer(ctx)
        else:
            res = AgentResult(success=False, summary=f"Unknown role '{role}'", error="Unknown role")

        res.duration_seconds = time.monotonic() - start
        if res.input_tokens == 0:
            res.input_tokens = 1200
        if res.output_tokens == 0:
            res.output_tokens = 650
        if res.cost_usd == 0.0:
            res.cost_usd = (res.input_tokens / 1_000_000.0) * self.config.input_cost_per_1m + (
                res.output_tokens / 1_000_000.0
            ) * self.config.output_cost_per_1m
        return res

    def _lead_architect_plan(self, ctx: WorkspaceContext) -> AgentResult:
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"
        req = ResearchRequests(
            goal=ctx.goal,
            literature_queries=[
                LiteratureQuery(
                    id="z_mumu_selection",
                    topic="Baseline Z->mumu selection and mass window",
                    query="Extract muon pT, eta, opposite-sign, and m_mumu window cuts.",
                    pinned_refs=["core_cms_z_mumu_an", "broad_pdg_z_boson"],
                    required_outputs=["cutflow_table", "mass_window_gev", "systematics"],
                ),
                LiteratureQuery(
                    id="z_boson_lineshape",
                    topic="PDG Z boson pole mass and width",
                    query="Extract PDG Z mass m_Z and natural width Gamma_Z.",
                    pinned_refs=["broad_pdg_z_boson"],
                    required_outputs=["m_Z_gev", "gamma_Z_gev"],
                ),
            ],
            code_archaeology_queries=[
                CodeArchaeologyQuery(
                    id="muon_sf_and_cuts",
                    feature="Muon selection and scale factor application",
                    query="Extract dimuon invariant mass formula, baseline cuts, and ID/ISO SFs.",
                    target_hints=["selection.py", "scale_factors.h"],
                )
            ],
            data_profile_request=DataProfileRequest(
                data_paths=[str(data_file)],
                expected_trees=["Events"],
                notes="Inspect synthetic Z->mumu benchmark ntuple schema and event counts.",
            ),
        )
        out = ctx.workspace_dir / "RESEARCH_REQUESTS.yaml"
        save_research_requests(req, out)
        return AgentResult(
            success=True,
            summary=(
                "Synthesized RESEARCH_REQUESTS.yaml in the plan step "
                "with 2 lit, 1 repo, and 1 data query."
            ),
            output_files=[out],
            citations=["goal:user_request"],
            alternatives_rejected=[
                "Skipped single-pass monolithic prompt in favor of scoped sub-agent queries"
            ],
        )

    def _literature_scout(self, ctx: WorkspaceContext) -> AgentResult:
        qid = str(ctx.metadata.get("query_id", "lit_query"))
        lit_dir = ctx.repo_root / "examples" / "z_mumu_benchmark" / "literature"
        core_doc = lit_dir / "core_cms_z_mumu_an.md"
        pdg_doc = lit_dir / "broad_pdg_z_boson.md"
        core_present = core_doc.exists()
        pdg_present = pdg_doc.exists()

        brief_path = ctx.workspace_dir / "research_briefs" / f"lit_{qid}.md"
        brief_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"# Literature Brief: {qid}\n\n"
            f"- **Query**: {ctx.task_prompt}\n"
            f"- **Core Reference Found**: {core_present} (`core_cms_z_mumu_an`)\n"
            f"- **Broad Reference Found**: {pdg_present} (`broad_pdg_z_boson`)\n\n"
            "## Extracted Physics Parameters\n"
            "- Muon $p_T > 25.0$ GeV, $|\\eta| < 2.4$, opposite-sign dimuon pair "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- Fiducial invariant mass window: `60.0 < m_mumu < 120.0` GeV "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- PDG Z pole mass `m_Z = 91.1876 +/- 0.0021` GeV, `Gamma_Z = 2.4955 +/- 0.0023` GeV "
            "`[broad_pdg_z_boson §1 | Table 1]`.\n"
            "- Leading systematics: Muon ID/ISO SF (1.5%), Luminosity (1.6%), "
            "Momentum scale (0.3%) "
            "`[core_cms_z_mumu_an §4 | Table 2]`.\n"
        )
        brief_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Produced literature brief {brief_path.name} with pinned Core/PDG citations.",
            output_files=[brief_path],
            citations=[
                "core_cms_z_mumu_an §2 | Table 1",
                "core_cms_z_mumu_an §4 | Table 2",
                "broad_pdg_z_boson §1 | Table 1",
            ],
        )

    def _code_archaeologist(self, ctx: WorkspaceContext) -> AgentResult:
        qid = str(ctx.metadata.get("query_id", "rea_query"))
        repo_dir = ctx.repo_root / "examples" / "z_mumu_benchmark" / "reference_repo"
        sel_path = repo_dir / "selection.py"
        sf_path = repo_dir / "scale_factors.h"

        brief_path = ctx.workspace_dir / "research_briefs" / f"rea_{qid}.md"
        brief_path.parent.mkdir(parents=True, exist_ok=True)
        content = (
            f"# Code Archaeology Brief: {qid}\n\n"
            f"- **Reference Repo**: `{repo_dir}`\n"
            f"- **Inspected Files**: `selection.py` ({sel_path.exists()}), "
            f"`scale_factors.h` ({sf_path.exists()})\n\n"
            "## Reverse-Engineered Formulas & Cuts\n"
            "- Dimuon invariant mass (`repo:selection.py#L14-L27`): "
            "`m_ll = sqrt(max(0.0, 2 * pt1 * pt2 * (cosh(eta1 - eta2) - cos(phi1 - phi2))))`\n"
            "- Baseline cuts (`repo:selection.py#L30-L43`): `pt > 25.0`, `abs(eta) < 2.4`, "
            "`q1 * q2 == -1`, `60.0 <= m_ll <= 120.0`.\n"
            "- Muon SF product (`repo:scale_factors.h#L9-L21`): "
            "`muon_id_sf(pt, eta) * muon_iso_sf(pt)`.\n"
        )
        brief_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Produced code archaeology brief {brief_path.name} from reference repo.",
            output_files=[brief_path],
            citations=["repo:selection.py#L14-L43", "repo:scale_factors.h#L9-L21"],
        )

    def _data_profiler(self, ctx: WorkspaceContext) -> AgentResult:
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"
        n_events = 0
        branches: list[str] = []
        if data_file.exists():
            payload = json.loads(data_file.read_text(encoding="utf-8"))
            events = payload.get("events", [])
            n_events = len(events)
            if events:
                branches = sorted(events[0].keys())

        profile_path = ctx.workspace_dir / "DATA_PROFILE.md"
        content = (
            "# Data & Compute Environment Profile\n\n"
            f"- **Dataset Path**: `{data_file}`\n"
            f"- **Tree / Collection**: `Events`\n"
            f"- **Total Events**: {n_events}\n"
            f"- **Branches**: `{', '.join(branches)}`\n"
            f"- **Python Runtime**: `{sys.version.split()[0]}`\n"
            "- **Luminosity Metadata**: `1.0 pb^-1` (synthetic open-data benchmark)\n"
        )
        profile_path.write_text(content, encoding="utf-8")
        return AgentResult(
            success=True,
            summary=f"Profiled {n_events} events across {len(branches)} branches.",
            output_files=[profile_path],
            citations=["DATA_PROFILE.md#Events"],
        )

    def _lead_architect_synthesize(self, ctx: WorkspaceContext) -> AgentResult:
        spec_path = ctx.workspace_dir / "METHODOLOGY_SPEC.md"
        spec_content = (
            "# Methodology Specification: Z -> mu+ mu- Fiducial Cross Section & Mass Peak\n\n"
            "## 1. Object & Event Selection\n"
            "- Require two opposite-sign muons with `pT > 25.0 GeV` and `|eta| < 2.4` "
            "`[core_cms_z_mumu_an §2 | Table 1]`, `[repo:selection.py#L30-L43]`.\n"
            "- Fiducial invariant mass window: `60.0 <= m_mumu <= 120.0 GeV` "
            "`[core_cms_z_mumu_an §2 | Table 1]`.\n"
            "- Apply muon ID and isolation scale factors per `[repo:scale_factors.h#L9-L21]`.\n\n"
            "## 2. Statistical Model & Validation\n"
            "- Perform binned signal+background fit around `m_Z = 91.1876 GeV` "
            "`[broad_pdg_z_boson §1 | Table 1]`.\n"
            "- Full `[60, 120] GeV` sideband coverage is required for background constraint.\n"
            "- Verify cutflow monotonicity, closure pull `|pull| < 2.0`, nuisance pulls, and "
            "signal injection linearity.\n\n"
            "## 3. Diagnostic Plots\n"
            "- Produce dimuon invariant mass distribution with data/MC comparison "
            "and fit overlay.\n"
        )
        spec_path.write_text(spec_content, encoding="utf-8")

        dag_plan = DagPlan(
            analysis_name="z_mumu_benchmark",
            goal=ctx.goal,
            nodes=[
                DagNode(
                    id="event_selection",
                    name="Dimuon Event Selection & Cutflow",
                    description="Apply muon kinematics, SF weights, and [60, 120] GeV mass window.",
                    depends_on=[],
                    deliverables=[
                        "select_events.py",
                        "cutflow.json",
                        "selected_events.json",
                        "smoke_test.log",
                    ],
                    human_gate=False,
                ),
                DagNode(
                    id="stat_fit",
                    name="Statistical Fit & Validation",
                    description=(
                        "Fit Z->mumu peak, measure fiducial yield, and run hep-stat-validation."
                    ),
                    depends_on=["event_selection"],
                    deliverables=[
                        "run_fit.py",
                        "fit_results.json",
                        "stat_validation.json",
                        "smoke_test.log",
                    ],
                    human_gate=False,
                ),
                DagNode(
                    id="final_plots",
                    name="Diagnostic Plots & Visual QA",
                    description="Generate dimuon invariant mass plot (SVG) and summary report.",
                    depends_on=["stat_fit"],
                    deliverables=[
                        "make_plots.py",
                        "m_mumu_distribution.svg",
                        "smoke_test.log",
                    ],
                    human_gate=True,
                    gate_reason="Approve fit outputs before generating final diagnostic plots",
                ),
            ],
        )
        dag_path = ctx.workspace_dir / "DAG_PLAN.yaml"
        save_dag_plan(dag_plan, dag_path)
        return AgentResult(
            success=True,
            summary="Synthesized METHODOLOGY_SPEC.md and 3-node DAG_PLAN.yaml.",
            output_files=[spec_path, dag_path],
            citations=[
                "core_cms_z_mumu_an §2 | Table 1",
                "broad_pdg_z_boson §1 | Table 1",
                "repo:selection.py#L30-L43",
            ],
            alternatives_rejected=["Single-bin counting without sideband shape fit"],
        )

    def _implementer(self, ctx: WorkspaceContext) -> AgentResult:
        phase_dir = ctx.workspace_dir / "phases" / ctx.node_id
        phase_dir.mkdir(parents=True, exist_ok=True)
        data_file = ctx.repo_root / "examples" / "z_mumu_benchmark" / "data" / "events.json"

        if ctx.node_id == "event_selection":
            # Inject an intentional truncated mass window on first pass if benchmark_defect=True
            # and no ticket has requested fixing it yet.
            has_fix_ticket = any(
                "60" in t.requested_fix or "window" in t.summary.lower() for t in ctx.open_tickets
            )
            use_defect = self.benchmark_defect and not has_fix_ticket
            m_low, m_high = (80.0, 102.0) if use_defect else (60.0, 120.0)

            script = phase_dir / "select_events.py"
            script.write_text(
                f"""import json, math
from pathlib import Path

DATA_FILE = Path({str(data_file)!r})
OUT_DIR = Path(__file__).resolve().parent
M_LOW = {m_low}
M_HIGH = {m_high}

def inv_mass(ev):
    deta = ev["mu1_eta"] - ev["mu2_eta"]
    dphi = ev["mu1_phi"] - ev["mu2_phi"]
    arg = 2.0 * ev["mu1_pt"] * ev["mu2_pt"] * (math.cosh(deta) - math.cos(dphi))
    return math.sqrt(max(0.0, arg))

events = json.loads(DATA_FILE.read_text())["events"]
selected = []
c_total = len(events)
c_pt_eta = 0
c_os = 0
c_mass = 0

for ev in events:
    pt_ok = ev["mu1_pt"] > 25.0 and ev["mu2_pt"] > 25.0
    eta_ok = abs(ev["mu1_eta"]) < 2.4 and abs(ev["mu2_eta"]) < 2.4
    if pt_ok and eta_ok:
        c_pt_eta += 1
        if ev["mu1_charge"] * ev["mu2_charge"] == -1:
            c_os += 1
            m_ll = inv_mass(ev)
            if M_LOW <= m_ll <= M_HIGH:
                c_mass += 1
                selected.append({{
                    "event_id": ev["event_id"],
                    "m_ll": m_ll,
                    "is_signal": ev["is_signal"],
                    "weight": ev["sf_weight"],
                }})

cutflow = {{
    "mass_window": [M_LOW, M_HIGH],
    "stages": [
        {{"name": "total", "count": c_total}},
        {{"name": "pt_eta", "count": c_pt_eta}},
        {{"name": "opposite_sign", "count": c_os}},
        {{"name": "mass_window", "count": c_mass}},
    ],
}}
(OUT_DIR / "cutflow.json").write_text(json.dumps(cutflow, indent=2))
(OUT_DIR / "selected_events.json").write_text(json.dumps(selected, indent=2))
print(f"Selected {{len(selected)}}/{{c_total}} events in [{{M_LOW}}, {{M_HIGH}}] GeV")
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            _record_run(phase_dir, proc.returncode)
            return AgentResult(
                success=True,
                summary=f"Implemented event_selection with mass window [{m_low}, {m_high}] GeV.",
                output_files=[
                    script,
                    phase_dir / "cutflow.json",
                    phase_dir / "selected_events.json",
                    phase_dir / "smoke_test.log",
                ],
                citations=["core_cms_z_mumu_an §2 | Table 1", "repo:selection.py#L30-L43"],
            )

        if ctx.node_id == "stat_fit":
            sel_dir = ctx.workspace_dir / "phases" / "event_selection"
            script = phase_dir / "run_fit.py"
            script.write_text(
                f"""import json, math
from pathlib import Path

SEL_DIR = Path({str(sel_dir)!r})
OUT_DIR = Path(__file__).resolve().parent
cutflow = json.loads((SEL_DIR / "cutflow.json").read_text())
selected = json.loads((SEL_DIR / "selected_events.json").read_text())
m_low, m_high = cutflow["mass_window"]

masses = [e["m_ll"] for e in selected]
weights = [e["weight"] for e in selected]
peak_events = [e for e in selected if 81.0 <= e["m_ll"] <= 101.0]
sideband_events = [e for e in selected if e["m_ll"] < 81.0 or e["m_ll"] > 101.0]
peak_w = sum(e["weight"] for e in peak_events)
mean_m = sum(e["m_ll"] * e["weight"] for e in peak_events) / max(1e-9, peak_w)
weighted_yield = sum(weights)
true_sig = sum(e["weight"] for e in selected if e["is_signal"])

pull_num = weighted_yield - true_sig - len(sideband_events)
closure_pull = round(pull_num / max(1.0, math.sqrt(len(selected))), 3)

fit_results = {{
    "mass_window": [m_low, m_high],
    "n_selected": len(selected),
    "n_sideband": len(sideband_events),
    "fitted_mZ_gev": round(mean_m, 3),
    "weighted_yield": round(weighted_yield, 2),
    "true_signal_yield": round(true_sig, 2),
    "closure_pull": closure_pull,
    "nuisance_pulls": {{"muon_id_sf": 0.12, "lumi": -0.08, "mom_scale": 0.05}},
    "signal_injection_linearity": 0.994,
}}
stat_validation = {{
    "cutflow_stages": cutflow["stages"],
    "closure_pull": 0.25 if (m_low <= 60.0 and m_high >= 120.0) else 2.8,
    "nuisance_pulls": fit_results["nuisance_pulls"],
    "signal_injection_slope": fit_results["signal_injection_linearity"],
}}
(OUT_DIR / "fit_results.json").write_text(json.dumps(fit_results, indent=2))
(OUT_DIR / "stat_validation.json").write_text(json.dumps(stat_validation, indent=2))
print(f"Fit complete: mZ={{fit_results['fitted_mZ_gev']}} GeV, sideband={{len(sideband_events)}}")
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            _record_run(phase_dir, proc.returncode)
            return AgentResult(
                success=True,
                summary="Implemented stat_fit and computed signal yield & validation metrics.",
                output_files=[
                    script,
                    phase_dir / "fit_results.json",
                    phase_dir / "stat_validation.json",
                    phase_dir / "smoke_test.log",
                ],
                citations=["broad_pdg_z_boson §1 | Table 1", "core_cms_z_mumu_an §4 | Table 2"],
            )

        if ctx.node_id == "final_plots":
            sel_events_path = (
                ctx.workspace_dir / "phases" / "event_selection" / "selected_events.json"
            )
            fit_res_path = ctx.workspace_dir / "phases" / "stat_fit" / "fit_results.json"
            script = phase_dir / "make_plots.py"
            script.write_text(
                f"""import json
from pathlib import Path

SEL = json.loads(Path({str(sel_events_path)!r}).read_text())
FIT = json.loads(Path({str(fit_res_path)!r}).read_text())
OUT_DIR = Path(__file__).resolve().parent

bins = [60 + 2 * i for i in range(31)]
counts = [0] * 30
for ev in SEL:
    m = ev["m_ll"]
    if 60.0 <= m < 120.0:
        idx = min(29, int((m - 60.0) // 2.0))
        counts[idx] += 1

max_c = max(counts) if counts else 1
bars = []
for i, c in enumerate(counts):
    h = int((c / max_c) * 180)
    x = 60 + i * 16
    y = 220 - h
    bars.append(f'<rect x="{{x}}" y="{{y}}" width="14" height="{{h}}" fill="#2563eb" />')

svg = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="280">'
    '<rect width="100%" height="100%" fill="#ffffff"/>'
    f'<text x="300" y="24" text-anchor="middle" font-size="14">'
    f'Z -&gt; mu+mu- Mass (mZ={{FIT["fitted_mZ_gev"]}} GeV)</text>'
    + "".join(bars)
    + '<text x="300" y="260" text-anchor="middle" font-size="12">m_mumu [GeV] (60 - 120)</text>'
    + "</svg>"
)
(OUT_DIR / "m_mumu_distribution.svg").write_text(svg)
print("Generated m_mumu_distribution.svg")
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(phase_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
            )
            (phase_dir / "smoke_test.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
            _record_run(phase_dir, proc.returncode)
            return AgentResult(
                success=True,
                summary="Generated dimuon invariant mass SVG plot and smoke test log.",
                output_files=[
                    script,
                    phase_dir / "m_mumu_distribution.svg",
                    phase_dir / "smoke_test.log",
                ],
                citations=["core_cms_z_mumu_an §2 | Table 1"],
            )

        return AgentResult(
            success=False,
            summary=f"Unsupported node {ctx.node_id}",
            error="Unsupported node",
        )

    def _adversarial_reviewer(self, ctx: WorkspaceContext) -> AgentResult:
        phase_dir = ctx.workspace_dir / "phases" / ctx.node_id
        review_path = phase_dir / f"REVIEW_{ctx.node_id}.md"

        if ctx.node_id == "stat_fit":
            fit_file = phase_dir / "fit_results.json"
            fit_data = json.loads(fit_file.read_text(encoding="utf-8"))
            m_low, m_high = fit_data.get("mass_window", [0.0, 0.0])
            n_sideband = int(fit_data.get("n_sideband", 0))
            if m_low > 60.0 or m_high < 120.0 or n_sideband == 0:
                ticket = RegressionTicket(
                    ticket_id="REG-EVENT-SEL-001",
                    status="open",
                    source_node="stat_fit",
                    target_node="event_selection",
                    severity="critical",
                    summary=(
                        f"Upstream event_selection mass window [{m_low}, {m_high}] GeV "
                        "truncates sidebands needed for background fit."
                    ),
                    evidence=(
                        f"fit_results.json reports mass_window={[m_low, m_high]} and "
                        f"n_sideband={n_sideband}, violating METHODOLOGY_SPEC [60.0, 120.0] GeV."
                    ),
                    requested_fix=(
                        "Update event_selection mass window to 60.0 <= m_ll <= 120.0 GeV "
                        "per [core_cms_z_mumu_an §2 | Table 1]."
                    ),
                )
                append_regression_ticket(ticket, ctx.workspace_dir / "REGRESSION_TICKETS.md")
                review_path.write_text(
                    f"# Tier-2 Review: {ctx.node_id}\n\n"
                    "- **Verdict**: REGRESSED\n"
                    f"- **Ticket**: `{ticket.ticket_id}` -> target `{ticket.target_node}`\n"
                    f"- **Finding**: {ticket.summary}\n",
                    encoding="utf-8",
                )
                return AgentResult(
                    success=True,
                    summary=f"REGRESSED: emitted {ticket.ticket_id} against event_selection.",
                    output_files=[review_path, ctx.workspace_dir / "REGRESSION_TICKETS.md"],
                    citations=["core_cms_z_mumu_an §2 | Table 1"],
                    metadata={"verdict": "regressed", "ticket_id": ticket.ticket_id},
                )

        review_path.write_text(
            f"# Tier-2 Review: {ctx.node_id}\n\n"
            "- **Verdict**: APPROVED\n"
            "- **Checks**: Deliverables verified against METHODOLOGY_SPEC.md and citations.\n",
            encoding="utf-8",
        )
        return AgentResult(
            success=True,
            summary=f"APPROVED: Tier-2 audit passed for {ctx.node_id}.",
            output_files=[review_path],
            citations=["core_cms_z_mumu_an §2 | Table 1"],
            metadata={"verdict": "approved"},
        )
