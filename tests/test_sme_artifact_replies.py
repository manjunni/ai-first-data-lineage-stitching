"""SME replies that are lineage artifacts (scripts / JSON) instead of text."""
import io
import json
import pytest

from src.agents.lineage_agent import merge_response_artifacts_node
from src.graph.models import (
    Gap, LineageFragment, LineageNode, LineageEdge, SystemType, ConfidenceLevel,
)
from src.graph.stitcher import stitch_fragments, merge_fragments_into_graph
from src.graph.gap_detector import detect_gaps
from src.parsers.sql_parser import SqlParser
from src.sme.artifact_replies import (
    ArtifactReplyError, build_artifact_responses, classify_upload, gap_hints,
)


def _base_graph():
    """raw.orders (databricks) with no producer, feeding gold.summary."""
    f = LineageFragment(artifact_name="base.sql", artifact_type="sql")
    a = LineageNode(name="orders", system=SystemType.DATABRICKS, full_path="silver.orders")
    b = LineageNode(name="summary", system=SystemType.DATABRICKS, full_path="gold.summary")
    f.nodes += [a, b]
    f.edges.append(LineageEdge(source_id=a.id, target_id=b.id, confidence=0.9,
                               confidence_level=ConfidenceLevel.HIGH, evidence="sqlglot"))
    return stitch_fragments([f]), a, b


# --- classification ----------------------------------------------------------

@pytest.mark.parametrize("name", ["x.sql", "x.py", "x.ipynb"])
def test_scripts_are_artifacts(name):
    kind, art = classify_upload(name, b"select 1")
    assert kind == "artifact" and art["filename"] == name


def test_json_artifact_vs_text():
    adf = json.dumps({"name": "p", "properties": {"activities": []}}).encode()
    assert classify_upload("pipe.json", adf)[0] == "artifact"
    assert classify_upload("answers.json", b'{"gap": "answer"}') == ("text", None)


@pytest.mark.parametrize("name", ["a.txt", "a.docx", "a.xlsx", "a.pdf"])
def test_documents_stay_text(name):
    assert classify_upload(name, b"x") == ("text", None)


def test_rejects_oversize_and_binary():
    with pytest.raises(ArtifactReplyError):
        classify_upload("big.sql", b"a" * (5 * 1024 * 1024 + 1))
    with pytest.raises(ArtifactReplyError):
        classify_upload("bin.py", b"\x00\x01\x02")


def test_path_components_stripped():
    assert classify_upload("../../etc/x.sql", b"select 1")[1]["filename"] == "x.sql"


def test_gap_hints_from_header_and_form():
    art = {"filename": "a.sql", "content": "-- REF: 1234abcd-0000-1111\nselect 1"}
    assert gap_hints(art, ["ffff0000"]) == ["ffff0000", "1234abcd-0000-1111"]
    resp = build_artifact_responses(art, "sme@x.com", "run1")
    assert [bool(r.get("artifact")) for r in resp] == [True]


# --- stitcher merge ----------------------------------------------------------

def test_merge_is_noop_without_fragments():
    g, *_ = _base_graph()
    assert merge_fragments_into_graph(g, []) is g


def test_merge_keeps_ids_sme_edges_and_adds_lineage():
    g, a, b = _base_graph()
    sme = LineageEdge(source_id=a.id, target_id=b.id, confidence=0.95,
                      confidence_level=ConfidenceLevel.CONFIRMED, sme_approved_by="s@x.com")
    g.edges = [sme]
    frag = SqlParser().parse({"filename": "load.sql", "content":
        "INSERT INTO silver.orders SELECT * FROM raw.orders_landing"})
    merged = merge_fragments_into_graph(g, [frag])
    assert a.id in merged.nodes and b.id in merged.nodes           # canonical ids survive
    kept = next(e for e in merged.edges if e.source_id == a.id and e.target_id == b.id)
    assert kept.id == sme.id and kept.sme_approved_by == "s@x.com"
    new = next(e for e in merged.edges if e.target_id == a.id)
    assert new.produced_by == ["load.sql"]
    assert "__graph_snapshot__" not in [p for e in merged.edges for p in e.produced_by]


# --- agent node --------------------------------------------------------------

def _state(graph, gaps, responses):
    return {"lineage_graph": graph, "gaps": gaps, "sme_responses": responses,
            "fragments": [], "sme_questions": []}


def test_sql_artifact_closes_missing_source_gap():
    g, a, b = _base_graph()
    gaps = detect_gaps(g)
    gap = next(x for x in gaps if x.gap_type == "missing_source" and x.node_id == a.id)
    sql = "INSERT INTO silver.orders SELECT * FROM raw.orders_landing"
    resp = build_artifact_responses({"filename": "load.sql", "content": sql, "artifact_type": None},
                                    "sme@x.com", "r1")
    out = merge_response_artifacts_node(_state(g, gaps, resp))
    sigs = {(x.gap_type, x.node_id) for x in detect_gaps(out["lineage_graph"])}
    assert ("missing_source", a.id) not in sigs
    closed = next(e for e in out["audit_trail"] if e["step"] == "merge_response_artifacts")
    assert closed["gaps_closed"] >= 1
    parse = next(e for e in out["audit_trail"] if e["step"] == "parse_response_artifact" and e.get("parser"))
    assert parse["parser"] == "SqlParser"
    assert any(e.get("step") == "usage" and e["execution_mode"] == "deterministic" for e in out["audit_trail"])
    edge = next(e for e in out["lineage_graph"].edges if e.target_id == a.id)
    assert "supplied by SME sme@x.com" in edge.evidence


def test_artifact_that_does_not_cover_gap_keeps_it_open():
    g, a, b = _base_graph()
    gaps = detect_gaps(g)
    gap = next(x for x in gaps if x.gap_type == "missing_source" and x.node_id == a.id)
    sql = "INSERT INTO other.t SELECT * FROM other.s"
    resp = build_artifact_responses(
        {"filename": "unrelated.sql", "content": sql}, "sme@x.com", "r1", explicit_gap_ids=[gap.id])
    st = _state(g, gaps, resp)
    st["sme_questions"] = [{"gap_id": gap.id}]
    out = merge_response_artifacts_node(st)
    assert out["sme_questions"][0]["follow_up"].startswith("'unrelated.sql'")
    assert any(e["step"] == "artifact_gap_still_open" for e in out["audit_trail"])


def test_unparseable_artifact_is_reported_not_fatal():
    g, a, b = _base_graph()
    resp = build_artifact_responses({"filename": "notes.xyz", "content": "hello"}, None, "r1")
    out = merge_response_artifacts_node(_state(g, [], resp))
    assert "lineage_graph" not in out
    assert out["audit_trail"][0]["warning"] == "no parser found"


def test_no_artifacts_is_noop():
    g, *_ = _base_graph()
    assert merge_response_artifacts_node(_state(g, [], [{"gap_id": "x", "raw_answer": "hi"}])) == {}
