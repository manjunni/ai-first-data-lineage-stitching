"""Shared helpers for reading "is this feed live?" statements from tables and documents."""
from __future__ import annotations

import re
from typing import Optional

# Checked first: "not live" must not be read as "live".
_INACTIVE = re.compile(
    r"\b(paused|inactive|not\s+(?:yet\s+)?live|not\s+active|onboarding|decommission\w*|"
    r"retired|disabled|suspended|on\s+hold|planned)\b", re.IGNORECASE)
_LIVE = re.compile(r"\b(live|active|in\s+production|ingested\s+nightly)\b", re.IGNORECASE)
_TABLE_REF = re.compile(r"^[A-Za-z_][\w]*\.[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)?$")
_COUNTRY = re.compile(r"^[A-Z]{2,3}$")


def classify_status(text: str) -> Optional[str]:
    """'live' | 'inactive' | None for a status cell / phrase."""
    t = (text or "").strip()
    if t in ("1", "true", "True", "yes", "Y"):
        return "live"
    if t in ("0", "false", "False", "no", "N"):
        return "inactive"
    if _INACTIVE.search(t):
        return "inactive"
    if _LIVE.search(t):
        return "live"
    return None


def classify_status_strict(text: str) -> Optional[str]:
    """Like classify_status but None when a reply states both ("live, not paused")."""
    t = text or ""
    inactive = bool(_INACTIVE.search(t))
    live = bool(_LIVE.search(_INACTIVE.sub(" ", t)))
    if inactive and live:
        return None
    return "inactive" if inactive else "live" if live else None


def feed_rows_from_text(text: str, artifact: str) -> list[dict]:
    """
    Deterministically read feed-status rows from pipe-delimited table text
    (how ``.docx`` tables are extracted): a row with a ``schema.table`` cell and
    a status cell such as ``AT | Live | 2026-05-04 | bronze.pos_at_transactions``.
    """
    out = []
    for line in (text or "").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3:
            continue
        table = next((c for c in cells if _TABLE_REF.match(c)), None)
        if not table:
            continue
        status_idx = next((i for i, c in enumerate(cells)
                           if c != table and classify_status(c) is not None), None)
        if status_idx is None:
            continue
        label = next((c for c in cells if _COUNTRY.match(c)), None)
        detail = " | ".join(c for c in cells if c and c != table)
        out.append({
            "artifact": artifact,
            "label": label or table,
            "row": {"country_code": label} if label else {},
            "source_system": None,
            "target_table": table,
            "status": classify_status(cells[status_idx]),
            "detail": detail,
        })
    return out
