from unittest.mock import patch

from src.governance import build_governance_summary
from src.graph.models import LineageEdge, LineageGraph, LineageNode, SystemType


def _graph():
    g = LineageGraph(run_id="r")
    for i in "abcd":
        g.nodes[i] = LineageNode(id=i, name=i, full_path=i, system=SystemType.UNKNOWN)
    g.edges = [
        LineageEdge(source_id="a", target_id="b", evidence="sqlglot"),
        LineageEdge(source_id="b", target_id="c", evidence="llm"),
        LineageEdge(source_id="c", target_id="d", evidence="regex", sme_approved_by="owner",
                    review_status="approved", reviewed_by="owner"),
    ]
    return g


def test_summary_counts_evidence_llm_and_gate():
    audit = [
        {"step": "usage", "llm_called": True, "outcome": "success", "total_tokens": 30, "model": "m"},
        {"step": "usage", "llm_called": True, "outcome": "fallback", "total_tokens": None, "model": "m"},
        {"step": "usage", "llm_called": False, "outcome": "success"},
        {"step": "lineage_review", "role": "Analyst", "decision": "approve"},
        {"step": "lineage_review", "role": "Data Owner", "decision": "approve"},
        {"step": "sme_response", "responses": 2},
    ]
    with patch("src.governance.role_for_user", side_effect=lambda u: "Data Owner" if u == "owner" else None), \
         patch("src.catalog.publisher.role_for_user", side_effect=lambda u: "Data Owner" if u == "owner" else None):
        s = build_governance_summary("r", _graph(), audit)

    assert s["evidence"] == {"ai_inferred": 1, "deterministic": 1, "human_confirmed": 1}
    assert s["llm"] == {"calls": 2, "fallbacks_to_deterministic": 1, "total_tokens": 30, "models": ["m"]}
    assert s["human_oversight"]["by_role"] == {"Analyst": 1, "Data Owner": 1}
    assert s["human_oversight"]["sme_replies"] == 2
    assert s["publish_gate"]["publishable"] == 1
    assert s["publish_gate"]["withheld"] == 2
    assert s["publish_gate"]["withheld_pending"] == 2


def test_summary_without_graph():
    s = build_governance_summary("r", None, [])
    assert s["publish_gate"]["total_edges"] == 0 and s["llm"]["calls"] == 0
