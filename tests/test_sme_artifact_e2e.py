"""End-to-end: run pauses on a gap, SME replies with a script, gap closes."""
import io
from unittest.mock import patch

from langgraph.types import Command

from src.agents.lineage_agent import build_graph
from src.sme.artifact_replies import build_artifact_responses

BASE_SQL = "INSERT INTO gold.summary SELECT * FROM silver.orders"
REPLY_SQL = "INSERT INTO silver.orders SELECT * FROM raw.orders_landing"


def _run(graph, run_id):
    cfg = {"configurable": {"thread_id": run_id}}
    init = {
        "run_id": run_id, "fragments": [], "lineage_graph": None, "gaps": [],
        "sme_questions": [], "sme_responses": [], "iteration": 0,
        "confidence_scores": {}, "visuals": None, "audit_trail": [],
        "target_catalog": "dry_run", "status": "created", "catalog_published": False,
        "artifacts": [{"filename": "base.sql", "content": BASE_SQL, "artifact_type": None}],
    }
    with patch("src.sme.question_generator.create_chat_model", side_effect=RuntimeError("no llm"), create=True), \
         patch("src.sme.email_handler.send_sme_questions", side_effect=lambda qs: qs), \
         patch("src.agents.lineage_agent.send_sme_questions", side_effect=lambda qs: qs):
        graph.invoke(init, cfg)
        return cfg


def test_sql_reply_resumes_run_and_closes_gap():
    graph = build_graph()
    cfg = _run(graph, "run-e2e")
    state = graph.get_state(cfg).values
    open_before = [g for g in state["gaps"] if not g.resolved]
    assert any(g.gap_type == "missing_source" and
               state["lineage_graph"].nodes[g.node_id].full_path == "silver.orders" for g in open_before)

    resp = build_artifact_responses(
        {"filename": "load_orders.sql", "content": REPLY_SQL, "artifact_type": None}, "sme@x.com", "run-e2e")
    with patch("src.sme.question_generator.create_chat_model", side_effect=RuntimeError("no llm"), create=True), \
         patch("src.agents.lineage_agent.send_sme_questions", side_effect=lambda qs: qs):
        graph.invoke(Command(resume=resp), cfg)

    values = graph.get_state(cfg).values
    g = values["lineage_graph"]
    paths = {n.full_path for n in g.nodes.values()}
    assert {"raw.orders_landing", "silver.orders", "gold.summary"} <= paths
    assert not any(x.gap_type == "missing_source" and g.nodes[x.node_id].full_path == "silver.orders"
                   for x in values["gaps"] if not x.resolved)
    steps = [e["step"] for e in values["audit_trail"]]
    assert "merge_response_artifacts" in steps


def test_answered_questions_leave_pending_list():
    graph = build_graph()
    cfg = _run(graph, "run-q")
    before = graph.get_state(cfg).values["sme_questions"]
    target = next(q for q in before if q["gap_type"] == "missing_source")
    assert not target["answered"]

    resp = build_artifact_responses(
        {"filename": "load_orders.sql", "content": REPLY_SQL, "artifact_type": None}, "sme@x.com", "run-q")
    with patch("src.sme.question_generator.create_chat_model", side_effect=RuntimeError("no llm"), create=True), \
         patch("src.agents.lineage_agent.send_sme_questions", side_effect=lambda qs: qs):
        graph.invoke(Command(resume=resp), cfg)

    values = graph.get_state(cfg).values
    after = {q["question"]: q for q in values["sme_questions"]}
    assert after[target["question"]]["answered"] is True
    open_ids = {g.id for g in values["gaps"] if not g.resolved}
    # every still-pending question points at a current open gap
    assert all(q["gap_id"] in open_ids for q in values["sme_questions"] if not q["answered"])
    assert any(e["step"] == "questions_closed" for e in values["audit_trail"])
