from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, UploadFile, File, Form, Header, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command

from src.agents.lineage_agent import build_graph
from src.api.models import (
    RunSummary, RunListItem,
    LineageGraphResponse, NodeResponse, EdgeResponse,
    GapListResponse, GapResponse,
    QuestionListResponse, QuestionResponse,
    SmeResponsePayload, SmeFileUploadPayload, EmailWebhookPayload,
    ConfidenceSummaryResponse,
    LineageReviewRequest, LineageReviewResponse,
    LoginRequest, LoginResponse,
    VisualsResponse,
    PublishRequest, PublishResponse,
    HealthResponse,
)
from src.catalog.publisher import get_publisher, publishable_edges, unpublished_edges
from src.scoring.confidence import score_graph, graph_confidence_summary
from src.visualization.diagram_generator import (
    generate_mermaid, generate_graphviz_dot, generate_summary_html,
)
from src.sme.email_handler import parse_email_responses, parse_responses_from_text
from src.sme.file_handlers import extract_text_from_file, FileHandlerError
from src.sme.artifact_replies import (
    ArtifactReplyError, build_artifact_responses, classify_upload, feed_table_artifact,
    DOC_EXTENSIONS, MAX_ARTIFACT_BYTES,
)
from src.graph.models import ConfidenceLevel
from src.auth import (
    ROLE_RANK, AuthenticatedUser, authenticate, issue_token, role_can_publish,
    role_can_review, role_for_user, verify_token,
)
from config.settings import settings

# ---------------------------------------------------------------------------
# Application setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Data Lineage Stitching Agent",
    version="0.2.0",
    description="AI-powered cross-system data lineage extraction, stitching, and catalog publishing.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# LangGraph agent — lazy-initialised so tests can patch before first use.
# Swap MemorySaver for a CosmosDB checkpointer in production.
_agent = None

# In-memory run registry: run_id -> ISO created_at.
# Populated at start_run so list_runs can iterate known IDs without a wildcard query.
# Swap alongside MemorySaver for CosmosDB in production.
_run_registry: dict[str, str] = {}


def _get_agent():
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def _require_state(run_id: str) -> dict:
    """Fetch the LangGraph state for a run or raise 404."""
    state = _get_agent().get_state(_config(run_id))
    if not state or not state.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return state.values


def _require_status(values: dict, *allowed: str, run_id: str = "") -> None:
    """Raise 409 if the run is not in one of the allowed statuses."""
    status = values.get("status", "")
    if status not in allowed:
        raise HTTPException(
            status_code=409,
            detail=f"Run '{run_id}' has status '{status}'. Expected one of: {list(allowed)}",
        )


def _run_summary(run_id: str, values: dict) -> RunSummary:
    graph = values.get("lineage_graph")
    gaps = values.get("gaps", [])
    return RunSummary(
        run_id=run_id,
        status=values.get("status", "unknown"),
        iteration=values.get("iteration", 0),
        node_count=len(graph.nodes) if graph else 0,
        edge_count=len(graph.edges) if graph else 0,
        gaps_open=sum(1 for g in gaps if not g.resolved),
        gaps_total=len(gaps),
        sme_questions_pending=sum(
            1 for q in values.get("sme_questions", []) if not q.get("answered")
        ),
        catalog_published=values.get("catalog_published", False),
        target_catalog=values.get("target_catalog", "dry_run"),
    )


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["system"])
def health():
    """Liveness check. Also reports whether catalog credentials are configured."""
    from src.catalog.publisher import AlationPublisher, CollibraPublisher
    return HealthResponse(
        status="ok",
        version="0.2.0",
        catalog_config={
            "alation_ready":  not AlationPublisher().validate_config(),
            "collibra_ready": not CollibraPublisher().validate_config(),
        },
    )


@app.post("/auth/login", response_model=LoginResponse, tags=["auth"])
def login(payload: LoginRequest):
    user = authenticate(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return LoginResponse(username=user.username, role=user.role, token=issue_token(user.username))


def current_user(authorization: Optional[str] = Header(default=None)) -> AuthenticatedUser:
    """Resolve the caller from `Authorization: Bearer <token>` issued by /auth/login."""
    scheme, _, token = (authorization or "").partition(" ")
    user = verify_token(token) if scheme.lower() == "bearer" else None
    if not user:
        raise HTTPException(status_code=401, detail="Sign in required: missing or invalid token")
    return user


# ---------------------------------------------------------------------------
# Run lifecycle
# ---------------------------------------------------------------------------

@app.post("/runs", response_model=RunSummary, status_code=201, tags=["runs"])
async def start_run(
    files: list[UploadFile] = File(...),
    artifact_types: str = Form(default=""),
    catalog: str = Form(default="dry_run"),
    user: AuthenticatedUser = Depends(current_user),
):
    """
    Start a new lineage run by uploading one or more artifact files.

    Supported artifact types: `.sql`, `.ipynb`, `.py` (DLT), `.json` (ADF).
    Use `artifact_types` as a comma-separated list matching file order to
    hint the parser (e.g. `sql,notebook,dlt,adf`).

    The run is executed asynchronously. If gaps are found, the agent pauses
    and waits for SME responses; the status will be `"emails_sent"`.
    Poll `GET /runs/{run_id}` to track progress.
    """
    run_id = str(uuid.uuid4())
    _run_registry[run_id] = datetime.now(timezone.utc).isoformat()
    type_hints = [t.strip() for t in artifact_types.split(",")] if artifact_types else []

    total_size = 0
    artifacts = []
    for i, upload in enumerate(files):
        content = await upload.read()
        total_size += len(content)
        if total_size > settings.max_run_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Total upload size ({total_size} bytes) exceeds limit ({settings.max_run_upload_bytes} bytes)"
            )
        if upload.filename.lower().endswith(DOC_EXTENSIONS):
            # Text documents: convert to text up front (never executed); cap the size
            # because the LLM reads them.
            if len(content) > MAX_ARTIFACT_BYTES:
                raise HTTPException(status_code=413, detail=f"'{upload.filename}' is larger than {MAX_ARTIFACT_BYTES} bytes")
            try:
                text = extract_text_from_file(upload.filename, content)
            except FileHandlerError as exc:
                raise HTTPException(status_code=422, detail=f"Cannot read '{upload.filename}': {exc}")
        else:
            text = content.decode("utf-8", errors="replace")
        artifacts.append({
            "filename":      upload.filename,
            "content":       text,
            "artifact_type": type_hints[i] if i < len(type_hints) else None,
        })

    initial_state = {
        "run_id":          run_id,
        "artifacts":       artifacts,
        "fragments":       [],
        "lineage_graph":   None,
        "gaps":            [],
        "sme_questions":   [],
        "sme_responses":   [],
        "iteration":       0,
        "confidence_scores": {},
        "visuals":         None,
        "audit_trail":     [],
        "target_catalog":  catalog,
        "status":          "started",
        "catalog_published": False,
    }

    # Run agent in a thread to avoid blocking the event loop
    await asyncio.to_thread(_get_agent().invoke, initial_state, _config(run_id))

    return _run_summary(run_id, _require_state(run_id))


@app.get("/runs", response_model=list[RunListItem], tags=["runs"])
def list_runs(
    status: Optional[str] = Query(None, description="Filter by status"),
    limit: int = Query(50, ge=1, le=200),
):
    """
    List all runs created in this process lifetime.
    Use `status` to filter (e.g. `emails_sent`, `published`).
    """
    items = []
    for run_id in reversed(list(_run_registry)):  # newest first
        try:
            state = _get_agent().get_state(_config(run_id))
            values = state.values if state else {}
        except Exception:
            values = {}
        if not values:
            continue
        if status and values.get("status") != status:
            continue
        graph = values.get("lineage_graph")
        gaps  = values.get("gaps", [])
        items.append(RunListItem(
            run_id=run_id,
            status=values.get("status", "unknown"),
            node_count=len(graph.nodes) if graph else 0,
            edge_count=len(graph.edges) if graph else 0,
            gaps_open=sum(1 for g in gaps if not g.resolved),
        ))
        if len(items) >= limit:
            break
    return items


@app.get("/runs/{run_id}", response_model=RunSummary, tags=["runs"])
def get_run(run_id: str):
    """Get the current summary of a lineage run."""
    return _run_summary(run_id, _require_state(run_id))


# ---------------------------------------------------------------------------
# Lineage graph
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/lineage", response_model=LineageGraphResponse, tags=["lineage"])
def get_lineage(run_id: str):
    """Return the full stitched lineage graph (nodes and edges)."""
    values = _require_state(run_id)
    graph = values.get("lineage_graph")
    if not graph:
        raise HTTPException(status_code=404, detail="Lineage graph not yet built for this run")

    nodes = [
        NodeResponse(
            id=n.id, name=n.name, system=n.system.value,
            full_path=n.full_path, description=n.description, owner=n.owner,
        )
        for n in graph.nodes.values()
    ]
    edges = [
        EdgeResponse(
            id=e.id, source_id=e.source_id, target_id=e.target_id, kind=e.kind,
            opaque_calls=[c for c in e.opaque_calls if c not in e.opaque_resolved],
            transformation=e.transformation, system_boundary=e.system_boundary,
            confidence=e.confidence, confidence_level=e.confidence_level.value,
            evidence=e.evidence, sme_approved_by=e.sme_approved_by,
            column_mappings=[
                {
                    "source_column": m.source_column,
                    "target_column": m.target_column,
                    "transformation": m.transformation,
                    "confidence": m.confidence,
                    "confidence_level": m.confidence_level.value,
                    "evidence": m.evidence,
                    "sme_approved_by": m.sme_approved_by or e.sme_approved_by,
                }
                for m in e.column_mappings
            ],
            review_status=e.review_status,
            reviewed_by=e.reviewed_by,
            reviewed_at=e.reviewed_at,
            review_reason=e.review_reason,
            stewardship_flag=e.stewardship_flag,
        )
        for e in graph.edges
    ]
    return LineageGraphResponse(
        run_id=run_id, node_count=len(nodes), edge_count=len(edges),
        nodes=nodes, edges=edges,
    )


@app.post(
    "/runs/{run_id}/lineage/edges/{edge_id}/review",
    response_model=LineageReviewResponse,
    tags=["lineage"],
)
def review_lineage_edge(
    run_id: str,
    edge_id: str,
    payload: LineageReviewRequest,
    user: AuthenticatedUser = Depends(current_user),
):
    """Persist an owner approval or rejection for one lineage edge."""
    values = _require_state(run_id)
    graph = values.get("lineage_graph")
    if not graph:
        raise HTTPException(status_code=404, detail="Lineage graph not yet built")
    edge = next((item for item in graph.edges if item.id == edge_id), None)
    if not edge:
        raise HTTPException(status_code=404, detail=f"Lineage edge '{edge_id}' not found")
    if (payload.reviewer and payload.reviewer != user.username) or (
        payload.role and payload.role != user.role
    ):
        raise HTTPException(status_code=403, detail="Reviewer identity and role do not match")
    if role_for_user(edge.reviewed_by) == "Data Owner":
        raise HTTPException(
            status_code=403,
            detail="This lineage decision is read-only after Data Owner approval",
        )
    if not role_can_review(user.role, role_for_user(edge.reviewed_by)):
        raise HTTPException(
            status_code=403,
            detail="A lower-ranked role cannot override the existing lineage decision",
        )

    decision = payload.decision.strip().lower()
    if decision not in {"approve", "reject", "flag_stewardship"}:
        raise HTTPException(
            status_code=422,
            detail="Decision must be 'approve', 'reject' or 'flag_stewardship'",
        )
    if decision == "flag_stewardship" and ROLE_RANK.get(user.role, 0) < ROLE_RANK["Domain Steward"]:
        raise HTTPException(
            status_code=403,
            detail="Only a Data Steward or Data Owner can set 'stewardship required'",
        )
    if decision == "reject" and (not payload.reason or not payload.reason.strip()):
        raise HTTPException(status_code=422, detail="A rejection reason is required")

    reviewed_at = datetime.now(timezone.utc).isoformat()
    if decision == "flag_stewardship":
        # A flag is a steward decision, not an approval: the edge stays pending
        # until the Data Owner decides, and the flag survives that decision.
        edge.stewardship_flag = True
        edge.review_status = "pending"
    else:
        edge.review_status = "approved" if decision == "approve" else "rejected"
    edge.reviewed_by = user.username
    edge.reviewed_at = reviewed_at
    edge.review_reason = payload.reason
    if decision == "approve" and user.role == "Data Owner":
        # Only the Data Owner's approval is final, so only it locks the score.
        edge.sme_approved_by = user.username
        edge.confidence = 0.95
        edge.confidence_level = ConfidenceLevel.CONFIRMED

    audit = {
        "step": "lineage_review",
        "edge_id": edge_id,
        "decision": decision,
        "reviewer": user.username,
        "role": user.role,
        "reason": payload.reason,
        "ts": reviewed_at,
    }
    _get_agent().update_state(
        _config(run_id),
        {"lineage_graph": graph, "audit_trail": [audit]},
    )
    return LineageReviewResponse(
        run_id=run_id,
        edge_id=edge_id,
        review_status=edge.review_status,
        reviewed_by=edge.reviewed_by,
        reviewed_at=reviewed_at,
        review_reason=edge.review_reason,
        stewardship_flag=edge.stewardship_flag,
        confidence=edge.confidence,
        confidence_level=edge.confidence_level.value,
    )


# ---------------------------------------------------------------------------
# Gaps
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/gaps", response_model=GapListResponse, tags=["gaps"])
def get_gaps(
    run_id: str,
    resolved: Optional[bool] = Query(None, description="Filter: true=resolved, false=open"),
):
    """Return gaps detected in the lineage graph for this run."""
    values = _require_state(run_id)
    all_gaps = values.get("gaps", [])

    filtered = all_gaps
    if resolved is not None:
        filtered = [g for g in all_gaps if g.resolved == resolved]

    gap_responses = [
        GapResponse(
            id=g.id, gap_type=g.gap_type, description=g.description,
            node_id=g.node_id, edge_id=g.edge_id,
            sme_email=g.sme_email, resolved=g.resolved,
        )
        for g in filtered
    ]
    return GapListResponse(
        run_id=run_id,
        total=len(all_gaps),
        open=sum(1 for g in all_gaps if not g.resolved),
        resolved=sum(1 for g in all_gaps if g.resolved),
        gaps=gap_responses,
    )


# ---------------------------------------------------------------------------
# SME questions
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/questions", response_model=QuestionListResponse, tags=["sme"])
def get_questions(
    run_id: str,
    answered: Optional[bool] = Query(None, description="Filter: true=answered, false=pending"),
):
    """Return SME questions generated for gaps in this run."""
    values = _require_state(run_id)
    all_questions = values.get("sme_questions", [])

    filtered = all_questions
    if answered is not None:
        filtered = [q for q in all_questions if q.get("answered", False) == answered]

    q_responses = [
        QuestionResponse(
            gap_id=q.get("gap_id", ""),
            gap_type=q.get("gap_type", ""),
            question=q.get("question", ""),
            sme_email=q.get("sme_email"),
            answered=q.get("answered", False),
            send_status=q.get("send_status"),
        )
        for q in filtered
    ]
    return QuestionListResponse(
        run_id=run_id,
        total=len(all_questions),
        pending=sum(1 for q in all_questions if not q.get("answered", False)),
        questions=q_responses,
    )


# ---------------------------------------------------------------------------
# SME responses — resume the paused agent
# ---------------------------------------------------------------------------

@app.post("/runs/{run_id}/responses", response_model=RunSummary, tags=["sme"])
async def submit_sme_responses(run_id: str, payload: SmeResponsePayload):
    """
    Submit SME email responses to resume a paused run.

    The run must have status `emails_sent` (i.e. waiting for SME input).
    Pass the list of parsed reply dicts produced by `parse_email_responses()`,
    or structured dicts with at least `gap_id` and `raw_answer`.
    """
    values = _require_state(run_id)
    _require_status(values, "emails_sent", run_id=run_id)

    await asyncio.to_thread(
        _get_agent().invoke, Command(resume=payload.responses), _config(run_id)
    )
    return _run_summary(run_id, _require_state(run_id))


@app.post("/runs/{run_id}/responses/files", response_model=RunSummary, tags=["sme"])
async def submit_sme_responses_files(
    run_id: str,
    files: Optional[list[UploadFile]] = File(None, description="Reply files: text answers (.txt, .docx, .xlsx, .pdf, .json) or lineage artifacts (.sql, .py, .ipynb, ADF/PBI .json)"),
    text: Optional[str] = Form(None, description="Direct text input (alternative to files)"),
    sme_email: Optional[str] = Form(None, description="SME email address"),
    gap_ids: Optional[str] = Form(None, description="Optional comma-separated gap ids the uploaded artifact(s) answer"),
    user: AuthenticatedUser = Depends(current_user),
):
    """
    Submit SME gap-fixing responses via file upload or direct text.
    
    Supports multiple file formats:
    - .txt — Plain text with [REF:gap-id]: answer patterns
    - .docx — Word documents with structured responses
    - .xlsx — Excel spreadsheets (rows with gap IDs and answers)
    - .pdf — PDF documents (text extracted)
    - .json — Structured JSON data
    - .sql / .py / .ipynb — a script or notebook that supplies the missing lineage
    - ADF / Power BI / UC `.json` — pipeline, dataset or model definitions

    Scripts and definitions are *artifacts*: they are parsed (never executed) with
    the normal deterministic-first parsers, merged into the graph, and gaps are
    re-detected — a gap closes when the new lineage covers it. `gap_ids` (or a
    `# REF: <gap-id>` header line in the script) is optional and used for audit only.
    
    Can combine files and direct text input. All responses are merged and processed together.
    
    The run must have status `emails_sent` (i.e. waiting for SME input).
    """
    values = _require_state(run_id)
    _require_status(values, "emails_sent", run_id=run_id)

    all_responses: list[dict] = []

    # Process uploaded files
    if files:
        for file in files:
            try:
                file_bytes = await file.read()
                kind, artifact = classify_upload(file.filename, file_bytes)
                if kind == "artifact":
                    explicit = [g for g in (gap_ids or "").split(",") if g.strip()]
                    all_responses.extend(build_artifact_responses(
                        artifact, sme_email, run_id, explicit_gap_ids=explicit,
                    ))
                    continue
                extra = feed_table_artifact(file.filename, file_bytes)
                if extra:
                    all_responses.extend(build_artifact_responses(extra, sme_email, run_id))
                file_text = extract_text_from_file(file.filename, file_bytes)
                file_responses = parse_responses_from_text(
                    file_text,
                    sme_email=sme_email,
                    run_id=run_id
                )
                all_responses.extend(file_responses)
            except (FileHandlerError, ArtifactReplyError) as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to process file '{file.filename}': {str(e)}"
                )
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Error processing file '{file.filename}': {str(e)}"
                )

    # Process direct text input
    if text and text.strip():
        text_responses = parse_responses_from_text(
            text,
            sme_email=sme_email,
            run_id=run_id
        )
        all_responses.extend(text_responses)

    # Ensure we have at least some responses
    if not all_responses:
        raise HTTPException(
            status_code=400,
            detail="No gap responses found in files or text. Provide files with [REF:gap-id]: answer patterns, a lineage artifact (.sql/.py/.ipynb/ADF or PBI .json), or direct text input."
        )

    # Resume agent with all responses
    await asyncio.to_thread(
        _get_agent().invoke, Command(resume=all_responses), _config(run_id)
    )
    return _run_summary(run_id, _require_state(run_id))



@app.post("/webhooks/email-reply", status_code=202, tags=["sme"])
async def receive_email_reply(payload: EmailWebhookPayload):
    """
    Webhook endpoint for inbound SME email replies.

    Integrates with Azure Communication Services Event Grid or SendGrid
    inbound parse. Extracts the run_id from the email subject/body, parses
    structured [REF:gap_id] answers, and resumes the matching run.

    Returns 202 Accepted immediately — processing is best-effort.
    """
    raw = [{
        "from":    payload.sender,
        "subject": payload.subject,
        "body":    payload.body_text(),
    }]
    parsed = parse_email_responses(raw)
    if not parsed:
        return {"accepted": True, "matched_run": None}

    run_id = parsed[0].get("run_id")
    if not run_id:
        return {"accepted": True, "matched_run": None, "reason": "could not extract run_id"}

    try:
        values = _require_state(run_id)
        if values.get("status") == "emails_sent":
            await asyncio.to_thread(
                _get_agent().invoke, Command(resume=parsed), _config(run_id)
            )
            return {"accepted": True, "matched_run": run_id, "responses_parsed": len(parsed)}
    except HTTPException:
        pass

    return {"accepted": True, "matched_run": run_id, "reason": "run not in awaiting state"}


# ---------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/visuals", response_model=VisualsResponse, tags=["lineage"])
def get_visuals(run_id: str):
    """
    Return generated diagrams (Mermaid and Graphviz DOT) for a run.
    If the agent has not yet run the visualization step, regenerates on demand.
    """
    values = _require_state(run_id)
    stored = values.get("visuals")
    graph = values.get("lineage_graph")

    if stored:
        mermaid  = stored.get("mermaid", "")
        graphviz = stored.get("graphviz", "")
    elif graph:
        gaps = values.get("gaps", [])
        mermaid  = generate_mermaid(graph, gaps=gaps)
        graphviz = generate_graphviz_dot(graph, gaps=gaps)
    else:
        raise HTTPException(status_code=404, detail="No lineage graph available yet")

    # Build summary HTML on demand
    summary_html = None
    if graph:
        scores = values.get("confidence_scores", {})
        summary = graph_confidence_summary(graph, scores)
        gaps = values.get("gaps", [])
        summary_html = generate_summary_html(graph, summary, gaps=gaps)

    return VisualsResponse(
        run_id=run_id,
        mermaid=mermaid,
        graphviz=graphviz,
        summary_html=summary_html,
    )


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/confidence", response_model=ConfidenceSummaryResponse, tags=["lineage"])
def get_confidence(run_id: str):
    """Return confidence statistics for the lineage graph."""
    values = _require_state(run_id)
    graph = values.get("lineage_graph")
    if not graph:
        raise HTTPException(status_code=404, detail="Lineage graph not yet built")

    scores = values.get("confidence_scores") or score_graph(graph)
    summary = graph_confidence_summary(graph, scores)
    return ConfidenceSummaryResponse(run_id=run_id, **summary)


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/audit", tags=["runs"])
def get_audit(run_id: str):
    """Return the full ordered audit trail for a run."""
    values = _require_state(run_id)
    return {"run_id": run_id, "audit_trail": values.get("audit_trail", [])}


@app.get("/runs/{run_id}/governance", tags=["runs"])
def get_governance(run_id: str):
    """Evidence of the trust controls applied to this run (AI vs human, publish gate)."""
    from src.governance import build_governance_summary
    values = _require_state(run_id)
    return build_governance_summary(
        run_id, values.get("lineage_graph"), values.get("audit_trail", []), values.get("gaps", []),
    )


# ---------------------------------------------------------------------------
# Catalog publishing
# ---------------------------------------------------------------------------

@app.get("/runs/{run_id}/publish-preview", response_model=PublishResponse, tags=["catalog"])
def publish_preview(
    run_id: str,
    catalog: str = Query("alation", description="Target catalog format: alation | collibra"),
):
    """
    Dry-run preview: serialise the lineage graph into the catalog's API payload
    without making any HTTP calls. Use this to inspect the payload before
    configuring real catalog credentials.
    """
    values = _require_state(run_id)
    graph = values.get("lineage_graph")
    if not graph:
        raise HTTPException(status_code=404, detail="No lineage graph available for this run")

    from src.catalog.publisher import DryRunPublisher
    publisher = DryRunPublisher(target_catalog=catalog)
    result = publisher.publish(graph, run_id)

    return _publish_result_to_response(run_id, result, graph)


@app.post("/runs/{run_id}/publish", response_model=PublishResponse, tags=["catalog"])
async def publish_run(
    run_id: str,
    body: PublishRequest = PublishRequest(),
    user: AuthenticatedUser = Depends(current_user),
):
    """
    Publish the finalised lineage graph to the target catalog.

    The run must be in status `finalized`, `visuals_ready`, or `published`.
    Set `catalog` to `"alation"`, `"collibra"`, or `"dry_run"` (default).

    Returns the publish result including any errors and catalog URLs.
    """
    if not role_can_publish(user.role):
        raise HTTPException(status_code=403, detail="Only a Data Owner can publish lineage")
    values = _require_state(run_id)
    _require_status(
        values, "finalized", "visuals_ready", "published", "publish_failed",
        run_id=run_id,
    )

    graph = values.get("lineage_graph")
    if not graph:
        raise HTTPException(status_code=404, detail="No lineage graph to publish")
    # Only Data Owner-approved edges are published; the rest are skipped and
    # reported in `edges_not_published`.
    if not publishable_edges(graph):
        raise HTTPException(
            status_code=403,
            detail="No lineage edge has been approved by a Data Owner yet; nothing to publish",
        )

    publisher = get_publisher(body.catalog)
    result = await asyncio.to_thread(publisher.publish, graph, run_id)

    # Record the publish action in the audit trail with the acting user
    if result.success:
        audit_entry = {
            "step": "publish",
            "published_by": user.username,
            "role": user.role,
            "catalog": body.catalog,
            "nodes_published": result.nodes_published,
            "edges_published": result.edges_published,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        _get_agent().update_state(_config(run_id), {"audit_trail": [audit_entry]})

    return _publish_result_to_response(run_id, result, graph)


def _publish_result_to_response(run_id: str, result, graph=None) -> PublishResponse:
    # Return the full payload so the UI can display a meaningful preview.
    payload_summary = result.payload or None
    return PublishResponse(
        run_id=run_id,
        catalog=result.catalog,
        status=result.status,
        success=result.success,
        nodes_published=result.nodes_published,
        edges_published=result.edges_published,
        errors=result.errors,
        catalog_urls=result.catalog_urls,
        payload_summary=payload_summary,
        edges_not_published=unpublished_edges(graph) if graph is not None else [],
    )
