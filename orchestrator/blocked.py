"""Detection of the `BLOCKED` marker that agents write when they cannot do their task."""

from __future__ import annotations

import re
from pathlib import Path

_BLOCKED_STATUS_RE = re.compile(r"status[\s*_:`-]*blocked\b", re.IGNORECASE)
_BLOCKED_TITLE_RE = re.compile(r"[—–:-]\s*blocked\b", re.IGNORECASE)


def brief_is_blocked(path: Path) -> str | None:
    """Return the BLOCKED marker line from a file's header, or None.

    Agents mark unfinished work with a heading or `Status:` line containing BLOCKED
    (see the `Blocked Work` section of their role prompts).
    """
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:2000].splitlines()[:15]
    except (OSError, IsADirectoryError):
        return None
    for line in head:
        stripped = line.strip()
        if _BLOCKED_STATUS_RE.search(stripped) or (
            stripped.startswith("#") and _BLOCKED_TITLE_RE.search(stripped)
        ):
            return stripped.lstrip("#*- ").strip()
    return None
