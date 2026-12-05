#!/usr/bin/env python3
"""Extract Python AST and C++/ROOT physics symbols & cut constants from a reference repo."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

CPP_FUNC_RE = re.compile(
    r"^\s*(?:inline\s+|static\s+|virtual\s+)?(?:double|float|int|bool|void|auto)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"
)
CUT_CONST_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:PT|ETA|MASS|CUT|SF|WEIGHT|WINDOW|MIN|MAX)[A-Za-z0-9_]*)\s*=\s*([-+0-9.eE]+)"
)


def extract_repo_symbols(repo_dir: Path) -> dict[str, Any]:
    """Scan Python and C/C++ files in `repo_dir` for functions, classes, and cut constants."""
    symbols: list[dict[str, Any]] = []
    constants: list[dict[str, Any]] = []

    for path in sorted(repo_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(repo_dir))
        if path.suffix == ".py":
            src = path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(src, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        symbols.append(
                            {
                                "file": rel,
                                "kind": type(node).__name__,
                                "name": node.name,
                                "line": node.lineno,
                            }
                        )
            except SyntaxError:
                pass
            for lineno, line in enumerate(src.splitlines(), start=1):
                for m in CUT_CONST_RE.finditer(line):
                    constants.append(
                        {"file": rel, "name": m.group(1), "value": m.group(2), "line": lineno}
                    )
        elif path.suffix in {".h", ".hpp", ".C", ".cc", ".cpp", ".cxx"}:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for lineno, line in enumerate(lines, start=1):
                fmatch = CPP_FUNC_RE.match(line)
                if fmatch:
                    symbols.append(
                        {
                            "file": rel,
                            "kind": "CppFunction",
                            "name": fmatch.group(1),
                            "signature": fmatch.group(2).strip(),
                            "line": lineno,
                        }
                    )
                for m in CUT_CONST_RE.finditer(line):
                    constants.append(
                        {"file": rel, "name": m.group(1), "value": m.group(2), "line": lineno}
                    )

    return {"repo_root": str(repo_dir), "symbols": symbols, "constants": constants}


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("Usage: extract_hep_symbols.py <repo_dir>", file=sys.stderr)
        return 2
    target = Path(args[0]).resolve()
    if not target.is_dir():
        print(f"Not a directory: {target}", file=sys.stderr)
        return 2
    print(json.dumps(extract_repo_symbols(target), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
