"""Detection of the `BLOCKED` marker that agents write when they cannot do their task."""

from __future__ import annotations

import re
from pathlib import Path

_BLOCKED_STATUS_RE = re.compile(r"status[\s*_:`-]*blocked\b", re.IGNORECASE)
# "BLOCKED: reason" or "... — BLOCKED"; not "blocked-region" or "unblocked".
_BLOCKED_TITLE_RE = re.compile(r"(?:^|[—–:-]\s*)blocked\b(?![-\w])", re.IGNORECASE)
_HEADER_BYTES = 2000


def brief_is_blocked(path: Path) -> str | None:
    """Return the BLOCKED marker line from a file's header, or None.

    Agents mark unfinished work with a heading or `Status:` line containing BLOCKED
    (see the `Blocked Work` section of their role prompts). Only the first bytes are read,
    since deliverables can be large binary files.
    """
    try:
        with path.open("rb") as fh:
            raw = fh.read(_HEADER_BYTES)
    except (OSError, IsADirectoryError):
        return None
    head = raw.decode("utf-8", errors="replace").splitlines()[:15]
    for line in head:
        stripped = line.strip()
        if _BLOCKED_STATUS_RE.search(stripped) or (
            stripped.startswith("#") and _BLOCKED_TITLE_RE.search(stripped.lstrip("# "))
        ):
            return stripped.lstrip("#*- ").strip()
    return None
