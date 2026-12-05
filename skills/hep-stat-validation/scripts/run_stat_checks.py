#!/usr/bin/env python3
"""Standard statistical validation checks (cutflow, closure, nuisance pulls, signal injection)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def evaluate_stat_checks(data: dict[str, Any]) -> dict[str, Any]:
    """Validate HEP statistical diagnostics dictionary and return structured report."""
    failures: list[str] = []
    checks: dict[str, bool] = {}

    # 1. Cutflow monotonicity
    stages = data.get("cutflow_stages", [])
    monotonic = True
    prev = None
    for st in stages:
        cnt = float(st.get("count", -1))
        if cnt < 0 or (prev is not None and cnt > prev):
            monotonic = False
            failures.append(f"Cutflow non-monotonic or negative at stage '{st.get('name')}': {cnt}")
        prev = cnt
    checks["cutflow_monotonic"] = monotonic

    # 2. Closure pull
    closure_pull = abs(float(data.get("closure_pull", 0.0)))
    closure_ok = closure_pull < 2.0
    if not closure_ok:
        failures.append(f"Closure pull |{closure_pull:.3f}| >= 2.0")
    checks["closure_ok"] = closure_ok

    # 3. Nuisance parameter pulls
    nuisance_pulls = data.get("nuisance_pulls", {}) or {}
    pulls_ok = True
    for np_name, val in nuisance_pulls.items():
        if abs(float(val)) >= 2.0:
            pulls_ok = False
            failures.append(f"Nuisance '{np_name}' pull |{float(val):.3f}| >= 2.0")
    checks["nuisance_pulls_ok"] = pulls_ok

    # 4. Signal injection linearity
    slope = float(data.get("signal_injection_slope", 1.0))
    inj_ok = 0.90 <= slope <= 1.10
    if not inj_ok:
        failures.append(f"Signal injection slope {slope:.3f} outside [0.90, 1.10]")
    checks["signal_injection_ok"] = inj_ok

    return {
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("Usage: run_stat_checks.py <stat_validation.json>", file=sys.stderr)
        return 2
    target = Path(args[0])
    data = json.loads(target.read_text(encoding="utf-8"))
    report = evaluate_stat_checks(data)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
