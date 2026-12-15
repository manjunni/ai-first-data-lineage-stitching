"""
Tests for the FastAPI layer.
The LangGraph agent is mocked throughout — we test routing, validation,
serialisation, and error handling, not the agent logic itself.
"""
import io
import json
import uuid
from unittest.mock import MagicMock, patch, AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.auth import issue_token


def _H(user: str) -> dict:
    return {"Authorization": f"Bearer {issue_token(user)}"}

from src.graph.models import (
    LineageGraph, LineageNode, LineageEdge,
    LineageFragment, SystemType, ConfidenceLevel, Gap,
)
from src.graph.stitcher import stitch_fragments
from src.catalog.publisher import PublishResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_graph() -> LineageGraph:
    f = LineageFragment(artifact_name="t", artifact_type="t")
    raw = LineageNode(name="raw", system=SystemType.ADLS,       full_path="adls://raw")
    silver = LineageNode(name="silver", system=SystemType.DATABRICKS, full_path="silver.orders")
    f.nodes.extend([raw, silver])
    f.edges.append(LineageEdge(
        source_id=raw.id, target_id=silver.id,
        confidence=0.90, confidence_level=ConfidenceLevel.HIGH,
        transformation="filter+cast", evidence="parsed via sqlglot",
    ))
    return stitch_fragments([f])


def _make_state(run_id: str, status: str = "published", graph: LineageGraph = None,
                gaps=None, questions=None, scores=None) -> dict:
    g = graph or _make_graph()
    return {
        "run_id": run_id,
        "status": status,
        "iteration": 0,
        "lineage_graph": g,
        "gaps": gaps or [],
        "sme_questions": questions or [],
        "sme_responses": [],
        "confidence_scores": scores or {},
        "visuals": {
            "mermaid": "flowchart LR\n    nA --> nB",
            "graphviz": 'digraph lineage { nA -> nB; }',
        },
        "audit_trail": [{"step": "ingest", "ts": "2026-01-01T00:00:00Z"}],
        "target_catalog": "dry_run",
        "catalog_published": False,
    }


@pytest.fixture
def mock_agent():
    """
    Patch _get_agent() so every call returns a configured agent mock.
    `patch(..., return_value=agent_mock)` makes _get_agent() return agent_mock.
    """
    run_id = str(uuid.uuid4())
    state_values = _make_state(run_id)

    agent_mock = MagicMock()
    agent_mock.invoke.return_value = None
    agent_mock.get_state.return_value = MagicMock(values=state_values)
    agent_mock.get_state_history.return_value = []

    with patch("src.api.main._get_agent", return_value=agent_mock):
        yield agent_mock, run_id, state_values


@pytest.fixture(autouse=True)
def mock_auth_config():
    with patch(
        "src.auth.settings.lineage_users_json",
        '{"test@example.com":{"password":"test-password","role":"Analyst"}}',
    ):
        yield


@pytest.fixture
def client(mock_agent):
    from src.api.main import app
    return TestClient(app), mock_agent


@pytest.fixture(autouse=True)
def reset_run_registry():
    import src.api.main as api_module
    api_module._run_registry.clear()
    yield
    api_module._run_registry.clear()


# ---------------------------------------------------------------------------
# Helper to build a minimal file upload
# ---------------------------------------------------------------------------

def _sql_file(content: str = "INSERT INTO silver.a SELECT * FROM bronze.b") -> tuple:
    return ("files", ("test.sql", io.BytesIO(content.encode()), "text/plain"))


# ===========================================================================
# Health
# ===========================================================================

def test_health_returns_ok():
    from src.api.main import app
    c = TestClient(app)
    resp = c.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "catalog_config" in data


def test_lineage_review_accepts_initial_authenticated_approval(client):
    c, (mock, run_id, state) = client
    edge = state["lineage_graph"].edges[0]
    with patch(
        "src.auth.settings.lineage_users_json",
        '{"analyst@company.com":{"password":"change-me","role":"Analyst"}}',
    ):
        resp = c.post(
            f"/runs/{run_id}/lineage/edges/{edge.id}/review",
            json={
                "decision": "approve",
                "reviewer": "analyst@company.com",
                "role": "Analyst",
            },
            headers=_H("analyst@company.com"),
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["review_status"] == "approved"


# ===========================================================================
# POST /runs — start a run
# ===========================================================================

class TestStartRun:

    def test_returns_201_with_run_id(self, client):
        c, (mock, run_id, state) = client
        resp = c.post("/runs", files=[_sql_file()], data={"catalog": "dry_run"}, headers=_H("test@example.com"))
        assert resp.status_code == 201
        assert "run_id" in resp.json()

    def test_agent_invoked_once(self, client):
        c, (mock, run_id, state) = client
        c.post("/runs", files=[_sql_file()], headers=_H("test@example.com"))
        mock.invoke.assert_called_once()

    def test_initial_state_contains_artifacts(self, client):
        c, (mock, run_id, state) = client
        c.post("/runs", files=[_sql_file("SELECT 1")], headers=_H("test@example.com"))
        call_args = mock.invoke.call_args[0]
        initial_state = call_args[0]
        assert len(initial_state["artifacts"]) == 1
        assert initial_state["artifacts"][0]["filename"] == "test.sql"

    def test_catalog_param_in_initial_state(self, client):
        c, (mock, run_id, state) = client
        c.post("/runs", files=[_sql_file()], data={"catalog": "alation"}, headers=_H("test@example.com"))
        initial_state = mock.invoke.call_args[0][0]
        assert initial_state["target_catalog"] == "alation"

    def test_artifact_type_hint_passed(self, client):
        c, (mock, run_id, state) = client
        c.post("/runs", files=[_sql_file()], data={"artifact_types": "sql"}, headers=_H("test@example.com"))
        initial_state = mock.invoke.call_args[0][0]
        assert initial_state["artifacts"][0]["artifact_type"] == "sql"

    def test_multiple_files_uploaded(self, client):
        c, (mock, run_id, state) = client
        c.post("/runs", files=[_sql_file(), _sql_file("SELECT 2")], headers=_H("test@example.com"))
        initial_state = mock.invoke.call_args[0][0]
        assert len(initial_state["artifacts"]) == 2

    def test_response_has_status(self, client):
        c, (mock, run_id, state) = client
        resp = c.post("/runs", files=[_sql_file()], headers=_H("test@example.com"))
        assert "status" in resp.json()


# ===========================================================================
# GET /runs/{run_id}
# ===========================================================================

class TestGetRun:

    def test_returns_run_summary(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == run_id
        assert "status" in data
        assert "node_count" in data
        assert "edge_count" in data

    def test_404_for_missing_run(self, client):
        c, (mock, run_id, state) = client
        mock.get_state.return_value = MagicMock(values=None)
        resp = c.get(f"/runs/{uuid.uuid4()}")
        assert resp.status_code == 404

    def test_gap_counts_correct(self, client):
        c, (mock, run_id, state) = client
        gap = Gap(gap_type="missing_source", description="test", resolved=False)
        state["gaps"] = [gap]
        resp = c.get(f"/runs/{run_id}")
        data = resp.json()
        assert data["gaps_open"] == 1
        assert data["gaps_total"] == 1


# ===========================================================================
# GET /runs/{run_id}/lineage
# ===========================================================================

class TestGetLineage:

    def test_returns_nodes_and_edges(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/lineage")
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data
        assert data["node_count"] == len(state["lineage_graph"].nodes)

    def test_node_has_required_fields(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/lineage")
        node = resp.json()["nodes"][0]
        for field in ("id", "name", "system", "full_path"):
            assert field in node

    def test_edge_has_confidence(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/lineage")
        edge = resp.json()["edges"][0]
        assert "confidence" in edge
        assert "confidence_level" in edge

    def test_404_when_no_graph(self, client):
        c, (mock, run_id, state) = client
        state["lineage_graph"] = None
        resp = c.get(f"/runs/{run_id}/lineage")
        assert resp.status_code == 404


# ===========================================================================
# GET /runs/{run_id}/gaps
# ===========================================================================

class TestGetGaps:

    def _gaps(self):
        return [
            Gap(gap_type="missing_source", description="no upstream", resolved=False),
            Gap(gap_type="low_confidence_edge", description="edge uncertain", resolved=True),
        ]

    def test_returns_all_gaps(self, client):
        c, (mock, run_id, state) = client
        state["gaps"] = self._gaps()
        resp = c.get(f"/runs/{run_id}/gaps")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["open"] == 1
        assert data["resolved"] == 1

    def test_filter_open_gaps(self, client):
        c, (mock, run_id, state) = client
        state["gaps"] = self._gaps()
        resp = c.get(f"/runs/{run_id}/gaps?resolved=false")
        data = resp.json()
        assert all(not g["resolved"] for g in data["gaps"])

    def test_filter_resolved_gaps(self, client):
        c, (mock, run_id, state) = client
        state["gaps"] = self._gaps()
        resp = c.get(f"/runs/{run_id}/gaps?resolved=true")
        data = resp.json()
        assert all(g["resolved"] for g in data["gaps"])

    def test_gap_has_required_fields(self, client):
        c, (mock, run_id, state) = client
        state["gaps"] = [Gap(gap_type="missing_source", description="d")]
        resp = c.get(f"/runs/{run_id}/gaps")
        gap = resp.json()["gaps"][0]
        for field in ("id", "gap_type", "description", "resolved"):
            assert field in gap


# ===========================================================================
# GET /runs/{run_id}/questions
# ===========================================================================

class TestGetQuestions:

    def _questions(self):
        return [
            {"gap_id": str(uuid.uuid4()), "gap_type": "missing_source",
             "question": "Where does it come from?", "sme_email": "sme@corp.com",
             "answered": False, "send_status": "sent"},
            {"gap_id": str(uuid.uuid4()), "gap_type": "unknown_system",
             "question": "Which system?", "sme_email": None,
             "answered": True, "send_status": "sent"},
        ]

    def test_returns_questions(self, client):
        c, (mock, run_id, state) = client
        state["sme_questions"] = self._questions()
        resp = c.get(f"/runs/{run_id}/questions")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert data["pending"] == 1

    def test_filter_pending(self, client):
        c, (mock, run_id, state) = client
        state["sme_questions"] = self._questions()
        resp = c.get(f"/runs/{run_id}/questions?answered=false")
        data = resp.json()
        assert all(not q["answered"] for q in data["questions"])


# ===========================================================================
# POST /runs/{run_id}/responses
# ===========================================================================

class TestSubmitResponses:

    def test_resumes_paused_run(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        resp = c.post(
            f"/runs/{run_id}/responses",
            json={"responses": [{"gap_id": "abc", "raw_answer": "ADLS"}]},
        )
        assert resp.status_code == 200
        mock.invoke.assert_called_once()

    def test_409_when_not_waiting(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "published"
        resp = c.post(
            f"/runs/{run_id}/responses",
            json={"responses": []},
        )
        assert resp.status_code == 409

    def test_404_for_missing_run(self, client):
        c, (mock, run_id, state) = client
        mock.get_state.return_value = MagicMock(values=None)
        resp = c.post(f"/runs/{uuid.uuid4()}/responses", json={"responses": []})
        assert resp.status_code == 404


class TestSubmitResponsesFiles:
    """Tests for the new file upload endpoint: POST /runs/{run_id}/responses/files"""

    def test_text_input_only(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        gap_id = str(uuid.uuid4())
        text_input = f"[REF:{gap_id}]: The source is sales_db.customer"

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            data={"text": text_input, "sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 200
        mock.invoke.assert_called_once()

    def test_file_upload_txt(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        gap_id = str(uuid.uuid4())
        file_content = f"[REF:{gap_id}]: Data flows to ADLS bronze layer"

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files={"files": ("response.txt", io.BytesIO(file_content.encode()), "text/plain")},
            data={"sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 200
        mock.invoke.assert_called_once()

    def test_multiple_files(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        gap_id_1 = str(uuid.uuid4())
        gap_id_2 = str(uuid.uuid4())
        file1_content = f"[REF:{gap_id_1}]: Source is sales_db"
        file2_content = f"[REF:{gap_id_2}]: Target is ADLS"

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files=[
                ("files", ("response1.txt", io.BytesIO(file1_content.encode()), "text/plain")),
                ("files", ("response2.txt", io.BytesIO(file2_content.encode()), "text/plain")),
            ],
            data={"sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 200

    def test_text_and_files_combined(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        gap_id_1 = str(uuid.uuid4())
        gap_id_2 = str(uuid.uuid4())
        file_content = f"[REF:{gap_id_1}]: From file"
        text_input = f"[REF:{gap_id_2}]: From text"

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files={"files": ("response.txt", io.BytesIO(file_content.encode()), "text/plain")},
            data={"text": text_input, "sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 200

    def test_no_input_returns_400(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            data={"sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 400
        assert "No gap responses found" in resp.json()["detail"]

    def test_409_when_not_waiting(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "published"
        resp = c.post(
            f"/runs/{run_id}/responses/files",
            data={"text": "[REF:gap-001]: answer"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 409

    def test_404_for_missing_run(self, client):
        c, (mock, run_id, state) = client
        mock.get_state.return_value = MagicMock(values=None)
        resp = c.post(
            f"/runs/{uuid.uuid4()}/responses/files",
            data={"text": "[REF:gap-001]: answer"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 404

    def test_invalid_file_format_returns_400(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        # Upload file with unsupported extension
        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files={"files": ("response.xyz", io.BytesIO(b"content"), "application/octet-stream")},
            data={"sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 400
        assert "Failed to process file" in resp.json()["detail"]

    def test_script_upload_resumes_with_artifact_response(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)

        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files=[
                ("files", ("load.sql", io.BytesIO(b"-- REF: 1234abcd-0000\nINSERT INTO a.b SELECT * FROM c.d"), "text/plain")),
                ("files", ("nb.py", io.BytesIO(b"df = spark.table('x.y')"), "text/plain")),
            ],
            data={"sme_email": "sme@corp.com"},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 200
        resumed = mock.invoke.call_args[0][0].resume
        arts = [r for r in resumed if r.get("artifact")]
        assert {r["artifact"]["filename"] for r in arts} == {"load.sql", "nb.py"}
        assert next(r for r in arts if r["artifact_name"] == "load.sql")["gap_id"] == "1234abcd-0000"
        assert all(r["sme_email"] == "sme@corp.com" for r in arts)

    def test_binary_script_returns_400(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        mock.get_state.return_value = MagicMock(values=state)
        resp = c.post(
            f"/runs/{run_id}/responses/files",
            files={"files": ("bad.py", io.BytesIO(b"\x00\x01"), "application/octet-stream")},
            headers=_H("test@example.com"),
        )
        assert resp.status_code == 400



# ===========================================================================
# POST /webhooks/email-reply
# ===========================================================================

class TestEmailWebhook:

    def test_accepts_structured_reply(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        gap_id = str(uuid.uuid4())
        payload = {
            "from": "sme@corp.com",
            "subject": f"Re: [Lineage Agent] Run {run_id} — Input needed",
            "body": f"[REF:{gap_id}]: The source is ADLS",
        }
        resp = c.post("/webhooks/email-reply", json=payload)
        assert resp.status_code == 202
        assert resp.json()["accepted"] is True

    def test_returns_202_even_when_run_not_found(self, client):
        c, (mock, run_id, state) = client
        mock.get_state.return_value = MagicMock(values=None)
        payload = {
            "from": "sme@corp.com",
            "subject": f"Re: [Lineage Agent] Run {uuid.uuid4()} — Input needed",
            "body": "Some answer",
        }
        resp = c.post("/webhooks/email-reply", json=payload)
        assert resp.status_code == 202

    def test_no_run_id_in_email_returns_accepted(self, client):
        c, (mock, run_id, state) = client
        payload = {"from": "sme@corp.com", "subject": "Hi there", "body": "No reference"}
        resp = c.post("/webhooks/email-reply", json=payload)
        assert resp.status_code == 202
        assert resp.json()["matched_run"] is None


# ===========================================================================
# GET /runs/{run_id}/visuals
# ===========================================================================

class TestGetVisuals:

    def test_returns_stored_visuals(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/visuals")
        assert resp.status_code == 200
        data = resp.json()
        assert "mermaid" in data
        assert "graphviz" in data

    def test_regenerates_when_not_stored(self, client):
        c, (mock, run_id, state) = client
        state["visuals"] = None
        resp = c.get(f"/runs/{run_id}/visuals")
        assert resp.status_code == 200
        assert "mermaid" in resp.json()

    def test_404_when_no_graph_and_no_visuals(self, client):
        c, (mock, run_id, state) = client
        state["visuals"] = None
        state["lineage_graph"] = None
        resp = c.get(f"/runs/{run_id}/visuals")
        assert resp.status_code == 404

    def test_summary_html_included(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/visuals")
        data = resp.json()
        assert "summary_html" in data
        assert data["summary_html"] is not None


# ===========================================================================
# GET /runs/{run_id}/confidence
# ===========================================================================

class TestGetConfidence:

    def test_returns_confidence_summary(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/confidence")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_edges" in data
        assert "by_level" in data

    def test_404_when_no_graph(self, client):
        c, (mock, run_id, state) = client
        state["lineage_graph"] = None
        resp = c.get(f"/runs/{run_id}/confidence")
        assert resp.status_code == 404


# ===========================================================================
# GET /runs/{run_id}/audit
# ===========================================================================

def test_audit_trail_returned(client):
    c, (mock, run_id, state) = client
    state["audit_trail"] = [{
        "step": "usage",
        "stage": "parse",
        "execution_mode": "llm",
        "input_tokens": 12,
        "output_tokens": 4,
    }]
    resp = c.get(f"/runs/{run_id}/audit")
    assert resp.status_code == 200
    data = resp.json()
    assert "audit_trail" in data
    assert isinstance(data["audit_trail"], list)
    assert data["audit_trail"][0]["execution_mode"] == "llm"
    assert data["audit_trail"][0]["input_tokens"] == 12


# ===========================================================================
# Catalog publish
# ===========================================================================

class TestPublishEndpoints:

    def test_preview_returns_dry_run_result(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/publish-preview?catalog=alation")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "dry_run"
        assert data["success"] is True
        assert "payload_summary" in data

    def test_preview_collibra_format(self, client):
        c, (mock, run_id, state) = client
        resp = c.get(f"/runs/{run_id}/publish-preview?catalog=collibra")
        data = resp.json()
        # payload_summary now contains the full payload (assets + relations keys)
        assert "assets" in data["payload_summary"]

    def test_publish_endpoint_calls_publisher(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "finalized"
        edge = state["lineage_graph"].edges[0]
        edge.review_status = "approved"
        edge.reviewed_by = "owner@company.com"

        with patch(
            "src.auth.settings.lineage_users_json",
            '{"owner@company.com":{"password":"change-me","role":"Data Owner"}}',
        ), patch("src.api.main.get_publisher") as mock_get_pub:
            mock_pub = MagicMock()
            mock_pub.publish.return_value = PublishResult(
                status="dry_run", catalog="dry_run:alation", run_id=run_id,
                nodes_published=2, edges_published=1,
            )
            mock_get_pub.return_value = mock_pub
            resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner@company.com"))

        assert resp.status_code == 200
        mock_pub.publish.assert_called_once()

    def test_publish_records_acting_user_in_audit_trail(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "finalized"
        edge = state["lineage_graph"].edges[0]
        edge.review_status = "approved"
        edge.reviewed_by = "owner@company.com"

        with patch(
            "src.auth.settings.lineage_users_json",
            '{"owner@company.com":{"password":"change-me","role":"Data Owner"}}',
        ), patch("src.api.main.get_publisher") as mock_get_pub:
            mock_pub = MagicMock()
            mock_pub.publish.return_value = PublishResult(
                status="dry_run", catalog="dry_run", run_id=run_id,
                nodes_published=2, edges_published=1,
            )
            mock_get_pub.return_value = mock_pub
            resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner@company.com"))

        assert resp.status_code == 200
        # Verify that update_state was called with an audit entry containing published_by
        mock.update_state.assert_called_once()
        audit_update = mock.update_state.call_args[0][1]
        audit_entries = audit_update.get("audit_trail", [])
        assert len(audit_entries) == 1
        assert audit_entries[0]["step"] == "publish"
        assert audit_entries[0]["published_by"] == "owner@company.com"
        assert audit_entries[0]["role"] == "Data Owner"
        assert audit_entries[0]["catalog"] == "dry_run"

    def test_publish_rejected_without_data_owner_approval(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "finalized"
        edge = state["lineage_graph"].edges[0]
        edge.review_status = "approved"
        edge.reviewed_by = "analyst@company.com"

        with patch(
            "src.auth.settings.lineage_users_json",
            '{"analyst@company.com":{"password":"change-me","role":"Analyst"}}',
        ):
            resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("analyst@company.com"))

        assert resp.status_code == 403
        assert "Data Owner" in resp.json()["detail"]

    def test_data_owner_approval_is_read_only(self, client):
        c, (mock, run_id, state) = client
        edge = state["lineage_graph"].edges[0]
        edge.review_status = "approved"
        edge.reviewed_by = "owner@company.com"

        with patch(
            "src.auth.settings.lineage_users_json",
            '{"owner@company.com":{"password":"change-me","role":"Data Owner"}}',
        ):
            resp = c.post(
                f"/runs/{run_id}/lineage/edges/{edge.id}/review",
                json={
                    "decision": "reject",
                    "reviewer": "owner@company.com",
                    "role": "Data Owner",
                    "reason": "Attempted change",
                },
                headers=_H("owner@company.com"),
            )

        assert resp.status_code == 403
        assert "read-only" in resp.json()["detail"]

    def test_publish_409_when_not_finalized(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "emails_sent"
        with patch(
            "src.auth.settings.lineage_users_json",
            '{"owner@company.com":{"password":"x","role":"Data Owner"}}',
        ):
            resp = c.post(
                f"/runs/{run_id}/publish", json={"catalog": "dry_run"},
                headers=_H("owner@company.com"),
            )
        assert resp.status_code == 409

    def test_preview_404_when_no_graph(self, client):
        c, (mock, run_id, state) = client
        state["lineage_graph"] = None
        resp = c.get(f"/runs/{run_id}/publish-preview")
        assert resp.status_code == 404

    def test_publish_result_has_required_fields(self, client):
        c, (mock, run_id, state) = client
        state["status"] = "finalized"
        resp = c.get(f"/runs/{run_id}/publish-preview")
        data = resp.json()
        for field in ("catalog", "status", "success", "nodes_published", "edges_published", "errors"):
            assert field in data


# --- Approval scenarios S5-S7: stewardship flag and the publish gate --------

_USERS = (
    '{"analyst":{"password":"x","role":"Analyst"},'
    '"steward":{"password":"x","role":"Domain Steward"},'
    '"owner":{"password":"x","role":"Data Owner"}}'
)


def _review(c, run_id, edge, who, role, decision, reason=None):
    return c.post(
        f"/runs/{run_id}/lineage/edges/{edge.id}/review",
        json={"decision": decision, "reason": reason, "role": role},
        headers=_H(who),
    )


def test_stewardship_flag_survives_owner_approval_and_is_published(client):
    c, (mock, run_id, state) = client
    state["status"] = "finalized"
    edge = state["lineage_graph"].edges[0]
    with patch("src.auth.settings.lineage_users_json", _USERS):
        assert _review(c, run_id, edge, "analyst", "Analyst", "approve").status_code == 200
        r = _review(c, run_id, edge, "steward", "Domain Steward", "flag_stewardship")
        assert r.status_code == 200 and r.json()["stewardship_flag"] is True
        assert r.json()["review_status"] == "pending"
        assert _review(c, run_id, edge, "owner", "Data Owner", "approve").status_code == 200
        assert _review(c, run_id, edge, "steward", "Domain Steward", "reject", "x").status_code == 403
        resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner"))
    assert resp.status_code == 200
    assert edge.stewardship_flag is True
    assert resp.json()["payload_summary"]["lineage"][0]["stewardship_status"] == "required"


def test_analyst_cannot_flag_stewardship(client):
    c, (mock, run_id, state) = client
    edge = state["lineage_graph"].edges[0]
    with patch("src.auth.settings.lineage_users_json", _USERS):
        r = _review(c, run_id, edge, "analyst", "Analyst", "flag_stewardship")
    assert r.status_code == 403 and not edge.stewardship_flag


def test_publish_skips_pending_edges_and_reports_them(client):
    c, (mock, run_id, state) = client
    state["status"] = "finalized"
    graph = state["lineage_graph"]
    approved = graph.edges[0]
    pending = approved.model_copy(update={"id": "pending-edge", "review_status": "pending", "reviewed_by": None})
    graph.edges.append(pending)
    with patch("src.auth.settings.lineage_users_json", _USERS):
        _review(c, run_id, approved, "owner", "Data Owner", "approve")
        resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner"))
        # S7: once the owner approves the rest, it is published too
        _review(c, run_id, pending, "owner", "Data Owner", "approve")
        resp2 = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner"))
    body = resp.json()
    assert resp.status_code == 200 and body["edges_published"] == 1
    assert [e["edge_id"] for e in body["edges_not_published"]] == ["pending-edge"]
    assert resp2.json()["edges_published"] == 2 and resp2.json()["edges_not_published"] == []


def test_owner_rejected_edge_does_not_block_publish_of_others(client):
    c, (mock, run_id, state) = client
    state["status"] = "finalized"
    graph = state["lineage_graph"]
    ok = graph.edges[0]
    bad = ok.model_copy(update={"id": "bad-edge"})
    graph.edges.append(bad)
    with patch("src.auth.settings.lineage_users_json", _USERS):
        _review(c, run_id, ok, "owner", "Data Owner", "approve")
        _review(c, run_id, bad, "owner", "Data Owner", "reject", "stale")
        resp = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("owner"))
        locked = _review(c, run_id, bad, "owner", "Data Owner", "approve")
    assert resp.status_code == 200 and resp.json()["edges_published"] == 1
    assert locked.status_code == 403  # owner rejection is read-only too


# --- Verified identity and approval confidence ------------------------------

def test_review_and_publish_require_a_token(client):
    c, (mock, run_id, state) = client
    state["status"] = "finalized"
    edge = state["lineage_graph"].edges[0]
    with patch("src.auth.settings.lineage_users_json", _USERS):
        r = c.post(f"/runs/{run_id}/lineage/edges/{edge.id}/review", json={"decision": "approve"})
        p = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"})
        forged = c.post(
            f"/runs/{run_id}/lineage/edges/{edge.id}/review", json={"decision": "approve"},
            headers={"Authorization": "Bearer eyJ1Ijoib3duZXIifQ.bogus"},
        )
    assert (r.status_code, p.status_code, forged.status_code) == (401, 401, 401)
    assert edge.review_status == "pending"


def test_claiming_another_identity_or_role_is_rejected(client):
    c, (mock, run_id, state) = client
    edge = state["lineage_graph"].edges[0]
    with patch("src.auth.settings.lineage_users_json", _USERS):
        r = c.post(
            f"/runs/{run_id}/lineage/edges/{edge.id}/review",
            json={"decision": "approve", "reviewer": "owner", "role": "Data Owner"},
            headers=_H("analyst"),
        )
    assert r.status_code == 403 and edge.review_status == "pending"


def test_only_data_owner_can_publish(client):
    c, (mock, run_id, state) = client
    state["status"] = "finalized"
    with patch("src.auth.settings.lineage_users_json", _USERS):
        r = c.post(f"/runs/{run_id}/publish", json={"catalog": "dry_run"}, headers=_H("steward"))
    assert r.status_code == 403


def test_only_data_owner_approval_locks_confidence(client):
    c, (mock, run_id, state) = client
    edge = state["lineage_graph"].edges[0]
    edge.confidence = 0.6
    with patch("src.auth.settings.lineage_users_json", _USERS):
        _review(c, run_id, edge, "analyst", "Analyst", "approve")
        assert edge.review_status == "approved" and edge.confidence == 0.6
        assert edge.sme_approved_by is None
        _review(c, run_id, edge, "owner", "Data Owner", "approve")
    assert edge.confidence == 0.95 and edge.sme_approved_by == "owner"


def test_token_expiry_and_tampering():
    from src import auth
    with patch("src.auth.settings.lineage_users_json", _USERS):
        t = auth.issue_token("owner", now=1_000)
        assert auth.verify_token(t, now=1_100).role == "Data Owner"
        assert auth.verify_token(t, now=1_000 + auth.TOKEN_TTL_SECONDS + 1) is None
        body, sig = t.split(".")
        assert auth.verify_token(body + "." + sig[:-2] + "xx", now=1_100) is None
        assert auth.verify_token(auth.issue_token("ghost", now=1_000), now=1_100) is None


# ===========================================================================
# List Runs — registry-based GET /runs
# ===========================================================================

class TestListRuns:

    def test_empty_before_any_run(self, client):
        c, _ = client
        resp = c.get("/runs")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_get_state_history_never_called(self, client):
        c, (agent_mock, run_id, state) = client
        c.get("/runs")
        agent_mock.get_state_history.assert_not_called()

    def test_returns_run_after_start(self, client):
        c, (agent_mock, run_id, state) = client
        c.post("/runs", files=[_sql_file()], headers=_H("test@example.com"))
        resp = c.get("/runs")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["run_id"] == agent_mock.get_state.call_args[0][0]["configurable"]["thread_id"]
        assert "status" in data[0]
        assert "node_count" in data[0]

    def test_status_filter_excludes_non_matching(self, client):
        c, _ = client
        c.post("/runs", files=[_sql_file()], headers=_H("test@example.com"))
        resp = c.get("/runs?status=never_matches_this")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_status_filter_includes_matching(self, client):
        c, (agent_mock, run_id, state) = client
        c.post("/runs", files=[_sql_file()], headers=_H("test@example.com"))
        run_status = state.get("status", "unknown")
        resp = c.get(f"/runs?status={run_status}")
        assert resp.status_code == 200
        assert len(resp.json()) == 1
