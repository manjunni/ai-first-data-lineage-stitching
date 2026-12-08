"""
ETL control-table export (CSV) → feed-status claims.

A control table such as ``etl_ctl.pos_feed_config`` drives a dynamic ADF ForEach:
each row is one feed (source system, landing country, target table, ``is_active``).
The parser is fully deterministic. It emits no edges itself: it records one
status claim per feed, and the stitcher turns the claim into a
``source system → landing path`` edge using the landing template the ADF
pipeline exposed (see ``stitcher._apply_feed_claims``).
"""
from __future__ import annotations

import csv
import io

from src.graph.models import LineageFragment
from src.llm_usage import make_usage_event
from src.parsers.base_parser import BaseParser
from src.parsers.feed_status import classify_status


def _header(content: str) -> set[str]:
    first = (content or "").lstrip("﻿").splitlines()[:1]
    return {c.strip().lower() for c in first[0].split(",")} if first else set()


class ControlTableParser(BaseParser):
    def can_parse(self, artifact: dict) -> bool:
        if not artifact.get("filename", "").lower().endswith(".csv"):
            return False
        cols = _header(artifact.get("content", ""))
        return {"source_system", "is_active"} <= cols and bool({"country_code", "target_table"} & cols)

    def parse(self, artifact: dict) -> LineageFragment:
        filename = artifact["filename"]
        fragment = LineageFragment(artifact_name=filename, artifact_type="control_table")
        feeds = []
        reader = csv.DictReader(io.StringIO(artifact["content"].lstrip("﻿")))
        for raw in reader:
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
            status = classify_status(row.get("is_active", ""))
            if status is None or not row.get("source_system"):
                continue
            detail = f"is_active={row['is_active']}"
            if row.get("go_live_date"):
                detail += f", go-live {row['go_live_date']}"
            if row.get("comment"):
                detail += f"; {row['comment']}"
            feeds.append({
                "artifact": filename,
                "label": row.get("country_code") or row["source_system"],
                "row": row,
                "source_system": row["source_system"],
                "target_table": row.get("target_table"),
                "status": status,
                "detail": detail,
            })
        fragment.raw_metadata["feed_status"] = feeds
        fragment.raw_metadata["usage_event"] = make_usage_event(
            "parse", "deterministic", "success", artifact=filename,
        )
        return fragment
