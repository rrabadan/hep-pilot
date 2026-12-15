import json
import re
import subprocess
import sys
from pathlib import Path

import yaml


def test_agents_and_claude_symlink() -> None:
    root = Path(__file__).resolve().parent.parent
    agents = root / "AGENTS.md"
    claude = root / "CLAUDE.md"
    assert agents.is_file()
    assert claude.is_symlink()
    assert claude.resolve() == agents.resolve()


def test_all_roles_and_skills_present_and_valid() -> None:
    root = Path(__file__).resolve().parent.parent
    expected_roles = [
        "lead_architect.md",
        "sub_literature_scout.md",
        "sub_code_archaeologist.md",
        "sub_data_profiler.md",
        "implementer.md",
        "adversarial_reviewer.md",
    ]
    for r in expected_roles:
        p = root / "roles" / r
        assert p.is_file() and p.stat().st_size > 50, f"Role prompt missing/empty: {p}"
        assert not re.search(r"`workspace/[A-Za-z_.*<]", p.read_text(encoding="utf-8")), (
            f"Role prompt should use paths relative to workspace cwd: {p}"
        )

    expected_skills = [
        "data-profiling",
        "literature-synthesis",
        "repo-reverse-engineer",
        "hep-stat-validation",
        "plot-inspection",
        "hep-plotting",
        "mva-classification",
    ]
    for s in expected_skills:
        skill_md = root / "skills" / s / "SKILL.md"
        assert skill_md.is_file()
        text = skill_md.read_text(encoding="utf-8")
        assert not re.search(r"`workspace/[A-Za-z_.*<]", text), (
            f"Skill should use paths relative to workspace cwd: {skill_md}"
        )
        assert text.startswith("---\n")
        fm = yaml.safe_load(text.split("---\n", 2)[1])
        assert fm["name"] == s
        assert len(fm["description"]) > 10


def test_skill_scripts_execute_cleanly(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    extract_script = (
        root / "skills" / "repo-reverse-engineer" / "scripts" / "extract_hep_symbols.py"
    )
    ref_repo = root / "examples" / "z_mumu_benchmark" / "reference_repo"
    proc = subprocess.run(
        [sys.executable, str(extract_script), str(ref_repo)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert any(s["name"] == "dimuon_invariant_mass" for s in out["symbols"])
    assert any(s["name"] == "muon_id_sf" for s in out["symbols"])

    stat_script = root / "skills" / "hep-stat-validation" / "scripts" / "run_stat_checks.py"
    good_json = tmp_path / "good.json"
    good_json.write_text(
        json.dumps(
            {
                "cutflow_stages": [{"name": "all", "count": 400}, {"name": "sel", "count": 310}],
                "closure_pull": 0.4,
                "nuisance_pulls": {"muon_id": 0.1},
                "signal_injection_slope": 0.99,
            }
        ),
        encoding="utf-8",
    )
    proc_good = subprocess.run(
        [sys.executable, str(stat_script), str(good_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_good.stdout)["passed"] is True

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"closure_pull": 3.2}), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(stat_script), str(bad_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert json.loads(proc_bad.stdout)["passed"] is False
