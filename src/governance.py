"""Governance evidence for a run: how much was AI vs deterministic vs human, and
what the publish gate let through. Computed from the graph and audit trail only,
so it is evidence of the controls actually applied to this run."""
from __future__ import annotations

from collections import Counter
from typing import Any

from src.auth import role_for_user
from src.catalog.publisher import publishable_edges, unpublished_edges
from src.graph.models import LineageGraph


def _evidence_class(edge) -> str:
    if edge.sme_approved_by:
        return "human_confirmed"
    if "llm" in (edge.evidence or "").lower():
        return "ai_inferred"
    return "deterministic"


def build_governance_summary(run_id: str, graph: LineageGraph | None,
                             audit_trail: list[dict], gaps: list | None = None) -> dict[str, Any]:
    usage = [e for e in audit_trail if e.get("step") == "usage"]
    llm_calls = [e for e in usage if e.get("llm_called")]

    llm = {
        "calls": len(llm_calls),
        "fallbacks_to_deterministic": sum(1 for e in usage if e.get("outcome") == "fallback"),
        "total_tokens": sum(e.get("total_tokens") or 0 for e in llm_calls),
        "models": sorted({e["model"] for e in llm_calls if e.get("model")}),
    }

    reviews = [e for e in audit_trail if e.get("step") == "lineage_review"]
    human = {
        "decisions": len(reviews),
        "by_role": dict(Counter(e.get("role") or "unknown" for e in reviews)),
        "by_decision": dict(Counter(e.get("decision") for e in reviews)),
        "sme_replies": sum(e.get("responses", 0) for e in audit_trail if e.get("step") == "sme_response"),
    }

    edges = graph.data_flow_edges() if graph else []
    evidence = Counter(_evidence_class(e) for e in edges)
    gate = {
        "total_edges": len(edges),
        "publishable": len(publishable_edges(graph)) if graph else 0,
        "withheld": len(unpublished_edges(graph)) if graph else 0,
        "withheld_pending": sum(1 for e in edges if e.review_status == "pending"),
        "withheld_rejected": sum(1 for e in edges if e.review_status == "rejected"),
        "stewardship_flagged": sum(1 for e in edges if e.stewardship_flag),
        "reviewed_by_data_owner": sum(
            1 for e in edges if e.reviewed_by and role_for_user(e.reviewed_by) == "Data Owner"
        ),
    }

    return {
        "run_id": run_id,
        "llm": llm,
        "evidence": {
            "ai_inferred": evidence.get("ai_inferred", 0),
            "deterministic": evidence.get("deterministic", 0),
            "human_confirmed": evidence.get("human_confirmed", 0),
        },
        "human_oversight": human,
        "publish_gate": gate,
        "open_gaps": sum(1 for g in (gaps or []) if not g.resolved),
        "audit_entries": len(audit_trail),
        "published": any(e.get("step") == "publish" and e.get("success") for e in audit_trail),
    }
