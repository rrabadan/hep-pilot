"""Read-only Repo-Archaeology MCP server for inspecting legacy HEP repositories."""

from __future__ import annotations

import argparse
import importlib.util
import re
from pathlib import Path
from typing import Any

from mcp.server import MCPServer


def _load_extract_repo_symbols():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "skills"
        / "repo-reverse-engineer"
        / "scripts"
        / "extract_hep_symbols.py"
    )
    spec = importlib.util.spec_from_file_location("extract_hep_symbols", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load extract_hep_symbols from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_repo_symbols


extract_repo_symbols = _load_extract_repo_symbols()


class RepoArchaeologyStore:
    """Read-only repository inspector with strict path-traversal containment."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()

    def _safe_path(self, rel_path: str) -> Path:
        candidate = (self.repo_root / rel_path).resolve()
        if not candidate.is_relative_to(self.repo_root):
            raise ValueError(f"Path traversal rejected: '{rel_path}' escapes '{self.repo_root}'")
        if not candidate.is_file():
            raise FileNotFoundError(f"File not found in repo: '{rel_path}'")
        return candidate

    def search_symbols(self, query: str = "") -> dict[str, Any]:
        data = extract_repo_symbols(self.repo_root)
        q = query.strip().lower()
        if not q:
            return data
        return {
            "repo_root": data["repo_root"],
            "symbols": [s for s in data["symbols"] if q in s["name"].lower()],
            "constants": [c for c in data["constants"] if q in c["name"].lower()],
        }

    def grep_code(self, pattern: str, max_matches: int = 50) -> list[dict[str, Any]]:
        regex = re.compile(pattern)
        matches: list[dict[str, Any]] = []
        for path in sorted(self.repo_root.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(self.repo_root))
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if regex.search(line):
                    matches.append({"file": rel, "line": lineno, "text": line.strip()})
                    if len(matches) >= max_matches:
                        return matches
        return matches

    def read_file_slice(
        self, rel_path: str, start_line: int = 1, end_line: int = 100
    ) -> dict[str, Any]:
        target = self._safe_path(rel_path)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, start_line)
        e = min(len(lines), end_line)
        numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        return {
            "file": rel_path,
            "start_line": s,
            "end_line": e,
            "citation": f"[repo:{rel_path}#L{s}-L{e}]",
            "content": "\n".join(numbered),
        }

    def list_dependencies(self) -> dict[str, Any]:
        manifests = [
            "pyproject.toml",
            "requirements.txt",
            "environment.yml",
            "pixi.toml",
            "CMakeLists.txt",
        ]
        found: dict[str, str] = {}
        for name in manifests:
            p = self.repo_root / name
            if p.is_file():
                found[name] = p.read_text(encoding="utf-8", errors="replace")
        return {"repo_root": str(self.repo_root), "manifests": found}


def create_repo_archaeology_server(repo_root: Path) -> MCPServer:
    """Construct the `repo-archaeology-mcp` MCPServer instance."""
    store = RepoArchaeologyStore(repo_root)
    server = MCPServer("repo-archaeology-mcp")

    @server.tool()
    def search_symbols(query: str = "") -> dict[str, Any]:
        """Search Python and C++/ROOT functions, classes, and cut constants."""
        return store.search_symbols(query=query)

    @server.tool()
    def grep_code(pattern: str, max_matches: int = 50) -> dict[str, Any]:
        """Regex grep across files inside the read-only reference repository."""
        return {"matches": store.grep_code(pattern=pattern, max_matches=max_matches)}

    @server.tool()
    def read_file_slice(
        rel_path: str, start_line: int = 1, end_line: int = 100
    ) -> dict[str, Any]:
        """Read a line-numbered slice of a file inside the reference repository."""
        return store.read_file_slice(rel_path=rel_path, start_line=start_line, end_line=end_line)

    @server.tool()
    def list_dependencies() -> dict[str, Any]:
        """Inspect dependency manifests (requirements.txt, pyproject.toml, etc.)."""
        return store.list_dependencies()

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run repo-archaeology-mcp stdio server")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("examples/z_mumu_benchmark/reference_repo"),
    )
    args = parser.parse_args(argv)
    server = create_repo_archaeology_server(args.repo_root)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
