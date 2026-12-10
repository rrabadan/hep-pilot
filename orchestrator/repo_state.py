"""Deterministic provenance of local reference repositories (commit, branch, dirty state).

Agents cite reference code as ``[repo:path#Lstart-Lend]``; those line numbers only mean
something against a known commit. Capturing that state is a fact lookup, so the
orchestrator does it with read-only git commands instead of letting an agent run git.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

_GIT_TIMEOUT_S = 15
_MAX_DIRTY_FILES = 20


class RepoState(BaseModel):
    """Snapshot of one local reference repository."""

    path: str
    requested_ref: str | None = None
    commit: str | None = None
    branch: str | None = None  # None when HEAD is detached
    ref_matches: bool | None = None  # requested ref is the branch name or a commit prefix
    dirty: bool | None = None  # tracked files differ from HEAD
    dirty_files: list[str] = Field(default_factory=list)
    error: str | None = None

    def summary(self) -> str:
        """One line for agent prompts and progress output."""
        if self.error:
            return f"repo state unavailable: {self.error}"
        parts = [f"commit {(self.commit or '?')[:12]}", f"branch {self.branch or 'detached HEAD'}"]
        if self.requested_ref:
            parts.append(
                f"requested ref {self.requested_ref} "
                + ("matches HEAD" if self.ref_matches else "DOES NOT match HEAD")
            )
        if not self.dirty:
            parts.append("working tree clean")
        else:
            n = len(self.dirty_files)
            plus = "+" if n >= _MAX_DIRTY_FILES else ""
            parts.append(f"{n}{plus} tracked file(s) modified")
        return ", ".join(parts)

    def warnings(self) -> list[str]:
        out: list[str] = []
        if self.error:
            out.append(self.error)
            return out
        if self.ref_matches is False:
            out.append(
                f"requested ref '{self.requested_ref}' is not checked out ({self.summary()})"
            )
        if self.dirty:
            out.append("tracked files differ from the commit; line citations may not match it")
        return out


def resolve_local_repo(url: str, base: Path) -> Path:
    """Resolve a `reference_repos` url (absolute or relative to `base`) to a directory path."""
    p = Path(url).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def _git(repo: Path, *args: str, strip: bool = True) -> str:
    proc = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout.strip() if strip else proc.stdout


def capture_repo_state(path: Path, requested_ref: str | None = None) -> RepoState:
    """Read-only snapshot of `path`; never raises (problems land in `error`)."""
    state = RepoState(path=str(path), requested_ref=requested_ref)
    if not path.is_dir():
        state.error = "path is not a directory"
        return state
    try:
        state.commit = _git(path, "rev-parse", "HEAD")
        state.branch = _git(path, "branch", "--show-current") or None
        changed = _git(path, "status", "--porcelain", "--untracked-files=no", strip=False)
        state.dirty_files = [line[3:] for line in changed.splitlines()[:_MAX_DIRTY_FILES]]
        state.dirty = bool(changed.strip())
        if requested_ref:
            try:  # a branch, tag or other ref that points at HEAD
                resolved = _git(
                    path, "rev-parse", "--verify", "--quiet", f"{requested_ref}^{{commit}}"
                )
            except RuntimeError:
                resolved = ""
            state.ref_matches = (
                resolved == state.commit
                if resolved
                else requested_ref == state.branch or state.commit.startswith(requested_ref)
            )
    except FileNotFoundError:
        state.error = "git is not installed"
    except subprocess.TimeoutExpired:
        state.error = f"git timed out after {_GIT_TIMEOUT_S}s"
    except RuntimeError as exc:
        state.error = str(exc)
    return state
