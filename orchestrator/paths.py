"""Unified local dataset path and URI resolution."""

from __future__ import annotations

import glob
import itertools
import os
import posixpath
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

BLINDED_PATH_PLACEHOLDER = "<blinded>"
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def is_remote_uri(target: str | Path) -> bool:
    """Return True if `target` is a string with a URI scheme (e.g., `root://`, `s3://`)."""
    return isinstance(target, str) and bool(_URI_SCHEME_RE.match(target.strip()))


def normalize_remote_uri(raw: str) -> str | None:
    """Return canonical `scheme://netloc/path` (lowercase host, collapsed slashes), or None."""
    if not is_remote_uri(raw):
        return None
    parsed = urlsplit(raw.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    collapsed = re.sub(r"/+", "/", parsed.path or "/")
    if not collapsed.startswith("/"):
        collapsed = "/" + collapsed
    norm_path = posixpath.normpath(collapsed)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    return f"{scheme}://{netloc}{norm_path}"


def remote_uri_prefixes(raw: str) -> list[str]:
    """Return normalized remote URI and all ancestor path prefixes, most specific first."""
    norm = normalize_remote_uri(raw)
    if norm is None:
        return []
    parsed = urlsplit(norm)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    p = PurePosixPath(parsed.path)
    return [f"{origin}{part}" for part in (p, *p.parents)]


def resolve_local_target(raw: str | Path, base: Path) -> Path | None:
    """Resolve a local file, directory, or glob prefix against `base` (None for remote/blinded)."""
    if is_remote_uri(raw):
        return None
    if isinstance(raw, Path):
        expanded = raw.expanduser()
        return (expanded if expanded.is_absolute() else base / expanded).resolve()
    cleaned = raw.strip()
    if not cleaned or cleaned == BLINDED_PATH_PLACEHOLDER:
        return None
    expanded = Path(cleaned).expanduser()
    full = expanded if expanded.is_absolute() else base / expanded
    if glob.has_magic(cleaned):
        literal = list(itertools.takewhile(lambda part: not glob.has_magic(part), full.parts))
        return Path(*literal).resolve() if literal else None
    return full.resolve()


def local_dataset_bounds(raw: str | Path, base: Path) -> tuple[Path, Path] | None:
    """Return `(resolved_target, granted_directory)` for a local path/glob, or None."""
    resolved = resolve_local_target(raw, base)
    if resolved is None:
        return None
    text = raw.strip() if isinstance(raw, str) else ""
    if text and glob.has_magic(text):
        return resolved, resolved
    is_dir = text.endswith(("/", os.sep)) or resolved.is_dir()
    return resolved, (resolved if is_dir else resolved.parent)
