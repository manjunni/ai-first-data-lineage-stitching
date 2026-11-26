"""
Accept lineage artifacts (scripts, notebooks, pipeline/model JSON) as SME replies.

A reply file is either *text* (a .txt/.docx/.xlsx/.pdf answer carrying
``[REF:gap-id]: answer`` markers) or an *artifact* the existing parsers can read
(.sql, .py, .ipynb, ADF/PBI/UC .json). Artifacts are only ever parsed (ast,
sqlglot, json, regex) — uploaded code is never executed.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Optional

from src.parsers.registry import find_parser

MAX_ARTIFACT_BYTES = 5 * 1024 * 1024
ARTIFACT_EXTENSIONS = (".py", ".sql", ".ipynb", ".json", ".bim", ".pbir", ".csv")
DOC_EXTENSIONS = (".txt", ".md", ".docx", ".pdf", ".xlsx")
_ALWAYS_ARTIFACT = (".py", ".sql", ".ipynb")

# "# REF: <gap-id>" / "-- REF: <gap-id>" / "[REF:<gap-id>]" anywhere in the first lines.
_REF_HINT = re.compile(r"(?:^|\s|\[)REF\s*:\s*([0-9a-fA-F-]{8,36})", re.IGNORECASE)


class ArtifactReplyError(ValueError):
    """The upload cannot be used as an artifact reply."""


def is_artifact_filename(filename: str) -> bool:
    return filename.lower().endswith(ARTIFACT_EXTENSIONS)


def build_artifact(filename: str, content: bytes, artifact_type: Optional[str] = None) -> dict:
    if len(content) > MAX_ARTIFACT_BYTES:
        raise ArtifactReplyError(
            f"'{filename}' is {len(content)} bytes; artifact replies are limited to {MAX_ARTIFACT_BYTES}."
        )
    if b"\x00" in content[:4096]:
        raise ArtifactReplyError(f"'{filename}' looks like a binary file, not a script or JSON.")
    return {
        "filename": PurePosixPath(filename.replace("\\", "/")).name,
        "content": content.decode("utf-8", errors="replace"),
        "artifact_type": artifact_type,
    }


def classify_upload(filename: str, content: bytes) -> tuple[str, Optional[dict]]:
    """
    Return ``("artifact", artifact_dict)`` or ``("text", None)`` (caller then uses
    the text handlers in ``file_handlers``).

    Scripts/notebooks are always artifacts. JSON is an artifact only when a
    parser recognises it; otherwise it stays a structured text reply.
    """
    lower = filename.lower()
    if lower.endswith(_ALWAYS_ARTIFACT):
        return "artifact", build_artifact(filename, content)
    if lower.endswith(ARTIFACT_EXTENSIONS):
        artifact = build_artifact(filename, content)
        if find_parser(artifact) is not None:
            return "artifact", artifact
        if lower.endswith(".json"):
            return "text", None
        raise ArtifactReplyError(
            f"'{filename}' is not a recognised Power BI / ADF / catalog definition or ETL control table."
        )
    return "text", None


def feed_table_artifact(filename: str, content: bytes) -> Optional[dict]:
    """
    A text reply (.docx/.txt/.pdf/.xlsx) that also carries a feed-status table
    (e.g. a runbook's "Feeds as of this version") is *additionally* an artifact:
    the rows are read deterministically as live/inactive claims. The text is still
    processed as an SME answer; this never uses the LLM.
    """
    if not filename.lower().endswith(DOC_EXTENSIONS):
        return None
    from src.parsers.feed_status import feed_rows_from_text
    from src.sme.file_handlers import extract_text_from_file, FileHandlerError
    try:
        text = extract_text_from_file(filename, content)
    except FileHandlerError:
        return None
    if not feed_rows_from_text(text, filename):
        return None
    return {"filename": PurePosixPath(filename.replace("\\", "/")).name, "content": text,
            "artifact_type": "feed_table"}


def gap_hints(artifact: dict, explicit: Optional[list[str]] = None) -> list[str]:
    """Gap ids the SME says this artifact answers (form field + header comment)."""
    ids = [g.strip() for g in (explicit or []) if g and g.strip()]
    head = "\n".join(artifact.get("content", "").splitlines()[:15])
    ids.extend(m.group(1) for m in _REF_HINT.finditer(head))
    return list(dict.fromkeys(ids))


def build_artifact_responses(
    artifact: dict, sme_email: Optional[str], run_id: Optional[str],
    explicit_gap_ids: Optional[list[str]] = None,
) -> list[dict]:
    """
    One response per named gap (or a single unattached one). ``artifact`` is
    carried on the first entry only so it is parsed once.
    """
    ids = gap_hints(artifact, explicit_gap_ids) or [None]
    out = []
    for i, gap_id in enumerate(ids):
        out.append({
            "gap_id": gap_id,
            "sme_email": sme_email,
            "run_id": run_id,
            "raw_answer": "",
            "kind": "artifact",
            "artifact_name": artifact["filename"],
            **({"artifact": artifact} if i == 0 else {}),
        })
    return out
