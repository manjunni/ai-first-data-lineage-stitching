"""Control-table CSV + runbook text → feed-status claims → conflicting_feed_status gap."""
import io
import os
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from src.graph.gap_detector import detect_gaps
from src.graph.models import (
    ConfidenceLevel, Gap, LineageEdge, LineageFragment, LineageNode, SystemType,
)
from src.graph.stitcher import merge_fragments_into_graph, stitch_fragments
from src.parsers.control_table_parser import ControlTableParser
from src.parsers.feed_status import classify_status, feed_rows_from_text
from src.parsers.registry import find_parser
from src.parsers.text_doc_parser import TextDocParser
from src.scoring.confidence import score_graph
from src.sme.artifact_replies import classify_upload, feed_table_artifact
from src.sme.question_generator import generate_questions
from src.auth import issue_token


def _H(user: str) -> dict:
    return {"Authorization": f"Bearer {issue_token(user)}"}
from src.sme.response_processor import apply_responses_to_graph

CSV = (
    "country_code,source_system,source_path,currency_code,store_id_scheme,target_table,is_active,go_live_date,comment\n"
    "NL,POS-Retail-NL,/export/pos/nl/daily,EUR,NL-4digit,bronze.pos_nl_transactions,1,2019-04-01,\n"
    "IT,POS-Retail-IT,/export/pos/it/daily,EUR,IT-4digit,bronze.pos_it_transactions,0,2024-09-01,Feed paused - re-platforming\n"
    "AT,POS-Retail-AT,/export/pos/at/daily,EUR,AT-4digit,bronze.pos_at_transactions,0,2026-09-14,Onboarding - not live\n"
)
RUNBOOK_TEXT = (
    "4. Feeds as of this version\n"
    "Country | Status | Go-live | Bronze table\n"
    "NL | Live | 2019-04-01 | bronze.pos_nl_transactions\n"
    "IT | Paused (re-platforming) | 2024-09-01 | bronze.pos_it_transactions\n"
    "AT | Live | 2026-05-04 | bronze.pos_at_transactions\n"
)
CSV_NAME = "etl_ctl_pos_feed_config_export.csv"
RB_NAME = "pos-feed-onboarding-runbook.docx"
TEMPLATE = "abfss://raw@lake.dfs.core.windows.net/pos/{country:upper}"


def _base_graph():
    """ADF-style copy into a templated landing path (what wave 1 gives the stitcher)."""
    f = LineageFragment(artifact_name="pl.json", artifact_type="adf")
    src = LineageNode(name="ds_sftp", system=SystemType.EXTERNAL, full_path="adf://ds_sftp")
    tgt = LineageNode(name="pos/{country}", system=SystemType.ADLS, full_path=TEMPLATE)
    f.nodes += [src, tgt]
    f.edges.append(LineageEdge(source_id=src.id, target_id=tgt.id, evidence="adf pipeline"))
    return stitch_fragments([f])


def _fragments():
    csv_f = ControlTableParser().parse({"filename": CSV_NAME, "content": CSV})
    rb = {"filename": RB_NAME, "content": RUNBOOK_TEXT, "artifact_type": "feed_table"}
    return csv_f, TextDocParser().parse(rb)


def _at_edge(g):
    [e] = [e for e in g.edges
           if g.nodes[e.source_id].name == "POS-Retail-AT" and g.nodes[e.target_id].full_path.endswith("/AT")]
    return e


# ---- parsers --------------------------------------------------------------

def test_classify_status_reads_negations_first():
    assert classify_status("Live") == "live"
    assert classify_status("Onboarding - not live") == "inactive"
    assert classify_status("Paused (re-platforming)") == "inactive"
    assert classify_status("1") == "live" and classify_status("0") == "inactive"
    assert classify_status("2019-04-01") is None


def test_control_table_parser_claims_per_feed_and_is_recognised():
    art = {"filename": CSV_NAME, "content": CSV}
    assert isinstance(find_parser(art), ControlTableParser)
    assert find_parser({"filename": "other.csv", "content": "a,b\n1,2\n"}) is None
    feeds = {c["label"]: c for c in ControlTableParser().parse(art).raw_metadata["feed_status"]}
    assert feeds["AT"]["status"] == "inactive" and "go-live 2026-09-14" in feeds["AT"]["detail"]
    assert feeds["NL"]["status"] == "live"


def test_text_doc_parser_reads_feed_table_without_llm():
    with patch("src.parsers.text_doc_parser.create_chat_model", side_effect=AssertionError("LLM used")):
        frag = TextDocParser().parse({"filename": RB_NAME, "content": RUNBOOK_TEXT, "artifact_type": "feed_table"})
    got = {c["label"]: c["status"] for c in frag.raw_metadata["feed_status"]}
    assert got == {"NL": "live", "IT": "inactive", "AT": "live"}


def test_text_doc_parser_llm_edges_are_ai_inferred():
    fake = type("R", (), {"content": '{"relationships":[{"source":{"name":"a","full_path":"raw.a","system":"adls"},'
                          '"target":{"name":"b","full_path":"c.s.b","system":"databricks"},"transformation":"load"}]}',
                          "usage_metadata": {}})()
    with patch("src.parsers.text_doc_parser.create_chat_model") as m:
        m.return_value.invoke.return_value = fake
        frag = TextDocParser().parse({"filename": "spec.docx", "content": "a is loaded into b", "artifact_type": None})
    [e] = frag.edges
    assert e.confidence == 0.60 and "LLM" in e.evidence


def test_text_doc_parser_llm_failure_is_empty_not_error():
    with patch("src.parsers.text_doc_parser.create_chat_model", side_effect=RuntimeError("down")):
        frag = TextDocParser().parse({"filename": "spec.txt", "content": "text", "artifact_type": None})
    assert frag.edges == [] and frag.raw_metadata["usage_event"]["outcome"] == "failed"


def test_code_and_json_still_win_over_text_parser():
    assert find_parser({"filename": "x.sql", "content": "select 1"}).__class__.__name__ == "SqlParser"
    assert isinstance(find_parser({"filename": "notes.md", "content": "hi"}), TextDocParser)


# ---- detection -------------------------------------------------------------

@pytest.mark.parametrize("order", ["together", "csv_then_doc", "doc_then_csv"])
def test_at_conflict_detected_regardless_of_upload_order(order):
    g = _base_graph()
    csv_f, doc_f = _fragments()
    if order == "together":
        g = merge_fragments_into_graph(g, [doc_f, csv_f])
    elif order == "csv_then_doc":
        g = merge_fragments_into_graph(g, [csv_f])
        g = merge_fragments_into_graph(g, [doc_f], prior_fragments=[csv_f])
    else:
        g = merge_fragments_into_graph(g, [doc_f])
        g = merge_fragments_into_graph(g, [csv_f], prior_fragments=[doc_f])
    score_graph(g)

    gaps = [x for x in detect_gaps(g) if x.gap_type == "conflicting_feed_status"]
    assert len(gaps) == 1                         # IT is paused in both sources: no conflict
    d = gaps[0].description
    assert "POS-Retail-AT" in d and "raw" not in d.split("→")[0]
    assert CSV_NAME in d and "INACTIVE" in d and RB_NAME in d and "LIVE" in d
    edge = _at_edge(g)
    assert {c.status for c in edge.status_claims} == {"live", "inactive"}
    assert edge.id in g.contested_edge_ids() and edge.confidence <= 0.60   # −0.20 penalty
    assert g.nodes[edge.target_id].full_path.endswith("/pos/AT")


def test_no_conflict_when_sources_agree():
    g = merge_fragments_into_graph(_base_graph(), list(_fragments()))
    nl = [e for e in g.edges if g.nodes[e.source_id].name == "POS-Retail-NL"][0]
    assert {c.status for c in nl.status_claims} == {"live"} and nl.id not in g.contested_edge_ids()


# ---- SME question + reply --------------------------------------------------

def _gap_graph():
    g = merge_fragments_into_graph(_base_graph(), list(_fragments()))
    gap = next(x for x in detect_gaps(g) if x.gap_type == "conflicting_feed_status")
    return g, gap


def test_question_names_both_sources():
    g, gap = _gap_graph()
    [q] = generate_questions([gap], g, enrich_with_llm=False)
    assert "POS-Retail-AT" in q["question"] and CSV_NAME in q["question"] and RB_NAME in q["question"]


@pytest.mark.parametrize("reply,status", [
    ("The control table is right - AT is still onboarding", "inactive"),
    ("the runbook is correct, AT went live in May", "live"),
    ("AT is not live yet", "inactive"),
    ("It is live", "live"),
    ("both are right, they describe different things", "both"),
])
def test_reply_settles_conflict_deterministically(reply, status):
    g, gap = _gap_graph()
    resp = [{"gap_id": gap.id, "raw_answer": reply, "sme_email": "sme@x.com"}]
    with patch("src.sme.response_processor._get_llm", side_effect=Exception("no llm")):
        gaps, g2 = apply_responses_to_graph(resp, [gap], g)
    assert gaps[0].resolved
    edge = _at_edge(g2)
    assert edge.status_resolved == status and edge.audit_trail[-1]["action"] == "feed_status_resolved"
    assert not [x for x in detect_gaps(g2) if x.gap_type == "conflicting_feed_status"]
    assert edge.id not in g2.contested_edge_ids()


def test_unclear_reply_leaves_conflict_open_and_agent_never_picks():
    g, gap = _gap_graph()
    with patch("src.sme.response_processor._get_llm", side_effect=Exception("no llm")):
        gaps, g2 = apply_responses_to_graph(
            [{"gap_id": gap.id, "raw_answer": "I will check with the team", "sme_email": "s@x"}], [gap], g)
    assert not gaps[0].resolved and _at_edge(g2).status_resolved is None


def test_settled_conflict_survives_remerge_and_reopens_on_new_disagreement():
    g, gap = _gap_graph()
    with patch("src.sme.response_processor._get_llm", side_effect=Exception("no llm")):
        _, g = apply_responses_to_graph([{"gap_id": gap.id, "raw_answer": "inactive", "sme_email": "s@x"}], [gap], g)
    csv_f, doc_f = _fragments()
    g = merge_fragments_into_graph(g, [doc_f], prior_fragments=[csv_f])   # same claims again
    assert _at_edge(g).status_resolved == "inactive"
    newer = TextDocParser().parse({"filename": "later-notice.txt", "artifact_type": "feed_table",
                                   "content": "AT | Paused | 2026-10-01 | bronze.pos_at_transactions"})
    g = merge_fragments_into_graph(g, [newer], prior_fragments=[csv_f, doc_f])  # agrees with 'inactive'
    assert _at_edge(g).status_resolved == "inactive"
    newer2 = TextDocParser().parse({"filename": "ops-update.txt", "artifact_type": "feed_table",
                                    "content": "AT | Live | 2026-10-05 | bronze.pos_at_transactions"})
    g = merge_fragments_into_graph(g, [newer2], prior_fragments=[csv_f, doc_f])
    assert _at_edge(g).status_resolved is None


# ---- upload paths ----------------------------------------------------------

def test_csv_reply_is_an_artifact_and_unrecognised_csv_is_rejected():
    kind, art = classify_upload(CSV_NAME, CSV.encode())
    assert kind == "artifact" and isinstance(find_parser(art), ControlTableParser)
    from src.sme.artifact_replies import ArtifactReplyError
    with pytest.raises(ArtifactReplyError):
        classify_upload("random.csv", b"a,b\n1,2\n")


def test_docx_reply_with_feed_table_also_yields_an_artifact():
    from docx import Document
    d = Document()
    t = d.add_table(rows=2, cols=4)
    for c, v in zip(t.rows[0].cells, ["Country", "Status", "Go-live", "Bronze table"]):
        c.text = v
    for c, v in zip(t.rows[1].cells, ["AT", "Live", "2026-05-04", "bronze.pos_at_transactions"]):
        c.text = v
    buf = io.BytesIO(); d.save(buf)
    art = feed_table_artifact(RB_NAME, buf.getvalue())
    assert art["artifact_type"] == "feed_table" and "bronze.pos_at_transactions" in art["content"]
    assert feed_table_artifact("answer.txt", b"[REF:abc]: yes") is None


def test_new_run_accepts_docx_and_extracts_text(monkeypatch):
    from docx import Document
    from src.api import main
    from src import auth
    monkeypatch.setattr(auth.settings, "lineage_users_json", '{"test@example.com":{"password":"test-password","role":"Analyst"}}')
    agent = MagicMock()
    agent.get_state.return_value = MagicMock(values={"run_id": "r", "status": "parsed", "iteration": 0,
                                                     "lineage_graph": None, "gaps": [], "sme_questions": [],
                                                     "sme_responses": [], "confidence_scores": {}, "audit_trail": []})
    d = Document(); d.add_paragraph("customer_raw is loaded into bronze.customers")
    buf = io.BytesIO(); d.save(buf)
    with patch.object(main, "_get_agent", return_value=agent):
        c = TestClient(main.app)
        r = c.post("/runs", files=[("files", ("design.docx", buf.getvalue(), "application/octet-stream"))], headers=_H("test@example.com"))
        assert r.status_code == 201, r.text
        sent = agent.invoke.call_args[0][0]["artifacts"][0]
        assert sent["filename"] == "design.docx" and "customer_raw is loaded into" in sent["content"]
        bad = c.post("/runs", files=[("files", ("broken.docx", b"not a docx", "application/octet-stream"))], headers=_H("test@example.com"))
        assert bad.status_code == 422


# ---- the real demo pack (skipped if absent) --------------------------------

DEMO = Path(__file__).resolve().parents[1] / "demo" / "artifacts (1)"


@pytest.mark.skipif(not DEMO.exists(), reason="demo pack not present")
def test_demo_pack_scenario_s3_pos_retail_at_conflict():
    import glob
    def art(p):
        return {"filename": os.path.basename(p), "content": open(p, encoding="utf-8").read(), "artifact_type": None}
    with patch("src.llm_client.create_chat_model", side_effect=RuntimeError("no llm")):
        frags = []
        for p in sorted(glob.glob(str(DEMO / "wave1_initial_upload" / "*"))):
            if p.endswith((".pdf", ".docx")):
                continue
            parser = find_parser(art(p))
            if parser:
                frags.append(parser.parse(art(p)))
        g = stitch_fragments(frags)
        rb = DEMO / "wave2_gap_closure" / "2026-11-18-pos-feed-onboarding-runbook.docx"
        a_rb = feed_table_artifact(rb.name, rb.read_bytes())
        _, a_csv = classify_upload("etl_ctl_pos_feed_config_export.csv",
                                   (DEMO / "wave2_gap_closure" / "etl_ctl_pos_feed_config_export.csv").read_bytes())
        g = merge_fragments_into_graph(
            g, [find_parser(a_rb).parse(a_rb), find_parser(a_csv).parse(a_csv)], prior_fragments=frags)
    gaps = [x for x in detect_gaps(g) if x.gap_type == "conflicting_feed_status"]
    assert len(gaps) == 1
    assert "POS-Retail-AT" in gaps[0].description and "raw/pos/AT" in gaps[0].description
