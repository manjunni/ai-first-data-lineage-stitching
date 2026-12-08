import re
from datetime import datetime, timezone
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from src.agents.state import LineageState
from src.parsers.registry import PARSERS as _REGISTRY_PARSERS, find_parser
from src.parsers.notebook_parser import _parse_python_file
from src.parsers.pyspark_ast import extract_helpers, helper_module_without_writes
from src.graph.stitcher import stitch_fragments, merge_fragments_into_graph
from src.graph.gap_detector import detect_gaps
from src.sme.question_generator import generate_questions
from src.sme.email_handler import send_sme_questions
from src.sme.response_processor import apply_responses_to_graph
from src.scoring.confidence import score_graph
from src.visualization.diagram_generator import generate_mermaid, generate_graphviz_dot
from src.catalog.publisher import get_publisher
from config.settings import settings
from src.llm_usage import make_usage_event

_PARSERS = _REGISTRY_PARSERS  # tests may patch this name


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def ingest_artifacts(state: LineageState) -> dict:
    _log = [{"step": "ingest", "count": len(state["artifacts"]), "ts": _now()}]
    return {
        "status": "ingested",
        "audit_trail": _log,
    }


def parse_artifacts(state: LineageState) -> dict:
    fragments = []
    audit = []
    for artifact in state["artifacts"]:
        parser = next((p for p in _PARSERS if p.can_parse(artifact)), None)
        if parser:
            fragment = parser.parse(artifact)
            fragments.append(fragment)
            audit.append({"step": "parse", "artifact": artifact["filename"], "parser": type(parser).__name__, "ts": _now()})
            usage_event = fragment.raw_metadata.get("usage_event") or make_usage_event(
                "parse", "deterministic", "success", artifact=artifact["filename"],
            )
            usage_event.setdefault("artifact", artifact["filename"])
            usage_event.setdefault("parser", type(parser).__name__)
            audit.append(usage_event)
        else:
            audit.append({"step": "parse", "artifact": artifact["filename"], "parser": None, "warning": "no parser found", "ts": _now()})

    return {
        "fragments": fragments,
        "status": "parsed",
        "audit_trail": audit,
    }


def stitch_graph_node(state: LineageState) -> dict:
    graph = stitch_fragments(state["fragments"])
    # Score immediately so edge.confidence is consistent with the confidence tab
    # from the first render — avoids the edge table showing raw parser values
    # while the confidence tab shows re-scored (lower) values.
    score_graph(graph)
    return {
        "lineage_graph": graph,
        "status": "stitched",
        "audit_trail": [
            {"step": "stitch", "nodes": len(graph.nodes), "edges": len(graph.edges), "ts": _now()},
            make_usage_event("stitch", "deterministic", "success"),
        ],
    }


def detect_gaps_node(state: LineageState) -> dict:
    gaps = detect_gaps(state["lineage_graph"])
    # Carry forward resolved status: gaps with the same (type, node, edge) that
    # were already resolved in a prior iteration should stay resolved rather than
    # being reset to False by fresh Gap objects produced by detect_gaps().
    resolved_signatures = {
        (g.gap_type, g.node_id, g.edge_id)
        for g in state.get("gaps", [])
        if g.resolved
    }
    for gap in gaps:
        if (gap.gap_type, gap.node_id, gap.edge_id) in resolved_signatures:
            gap.resolved = True
    open_count = sum(1 for g in gaps if not g.resolved)
    questions, closed = _sync_questions_with_gaps(state.get("sme_questions", []), gaps)
    audit = [{"step": "gap_detection", "gaps_found": len(gaps), "open": open_count, "ts": _now()}]
    if closed:
        audit.append({"step": "questions_closed", "count": closed, "ts": _now()})
    result = {"gaps": gaps, "status": "gaps_detected", "audit_trail": audit}
    if questions:
        result["sme_questions"] = questions
    return result


def _sync_questions_with_gaps(questions: list[dict], gaps: list) -> tuple[list[dict], int]:
    """
    Mark a question answered once its gap is gone (or resolved), and re-point
    questions whose gap is still open at that gap's fresh id (gap ids change on
    every detection pass, so replies must reference the current one).
    """
    open_by_sig = {_gap_signature(g): g for g in gaps if not g.resolved}
    synced, closed = [], 0
    for q in questions:
        q = dict(q)
        gap = open_by_sig.get((q.get("gap_type"), q.get("node_id"), q.get("edge_id")))
        if gap is None:
            if not q.get("answered"):
                closed += 1
            q["answered"] = True
        else:
            q["answered"] = False
            q["gap_id"] = gap.id
        synced.append(q)
    return synced, closed


def generate_sme_questions_node(state: LineageState) -> dict:
    existing = state.get("sme_questions", [])
    # Skip gaps already asked — gap IDs change each pass, so match by signature.
    asked_signatures = {
        (q.get("gap_type"), q.get("node_id"), q.get("edge_id"))
        for q in existing
    }
    open_gaps = [
        g for g in state["gaps"]
        if not g.resolved and (g.gap_type, g.node_id, g.edge_id) not in asked_signatures
    ]
    usage_events = []
    new_questions = generate_questions(
        open_gaps, state["lineage_graph"], usage_callback=usage_events.append,
    )
    return {
        "sme_questions": existing + new_questions,
        "status": "questions_generated",
        "audit_trail": [
            {"step": "question_gen", "questions": len(new_questions), "ts": _now()},
            *usage_events,
        ],
    }


def send_emails_node(state: LineageState) -> dict:
    existing = state.get("sme_questions", [])
    unanswered = [q for q in existing if not q.get("answered")]
    sent = send_sme_questions(unanswered)
    # Update send_status in-place — do NOT append, to avoid duplicating questions.
    sent_by_gap_id = {q.get("gap_id"): q for q in sent}
    updated = [sent_by_gap_id.get(q.get("gap_id"), q) for q in existing]
    return {
        "sme_questions": updated,
        "status": "emails_sent",
        "audit_trail": [{"step": "send_email", "sent": len(sent), "ts": _now()}],
    }


def await_sme_responses_node(state: LineageState) -> dict:
    """
    Interrupt the graph here and wait for SME email replies.
    The FastAPI layer resumes the graph by calling:
        graph.invoke(Command(resume=responses), config)
    where responses is a list of already-parsed reply dicts (gap_id, raw_answer, …).
    Both the /responses API endpoint and the email webhook pre-parse via
    parse_email_responses() before resuming, so we must NOT parse again here.
    """
    responses = interrupt("Waiting for SME email responses")
    parsed = responses if isinstance(responses, list) else []
    iteration = state.get("iteration", 0) + 1
    return {
        "sme_responses": parsed,
        "iteration": iteration,
        "status": "responses_received",
        "audit_trail": [{"step": "sme_response", "responses": len(parsed), "iteration": iteration, "ts": _now()}],
    }


def process_responses_node(state: LineageState) -> dict:
    """
    Apply SME answers back into the lineage graph.
    Uses LLM to extract structured answers from free-text replies,
    then updates nodes/edges in the graph accordingly.
    """
    usage_events = []
    updated_gaps, updated_graph = apply_responses_to_graph(
        responses=state["sme_responses"],
        gaps=state["gaps"],
        graph=state["lineage_graph"],
        usage_callback=usage_events.append,
    )
    resolved_count = sum(1 for g in updated_gaps if g.resolved)

    return {
        "gaps":          updated_gaps,
        "lineage_graph": updated_graph,
        "status":        "responses_processed",
        "audit_trail":   [
            {"step": "process_responses", "resolved": resolved_count, "ts": _now()},
            *usage_events,
        ],
    }


def _gap_signature(g) -> tuple:
    return (g.gap_type, g.node_id, g.edge_id)


def _is_helper_module(artifact: dict) -> bool:
    if not isinstance(artifact, dict):
        return False
    name = (artifact.get("filename") or "").lower()
    content = artifact.get("content")
    if not (name.endswith(".py") and isinstance(content, str)):
        return False
    try:
        return helper_module_without_writes(content)
    except SyntaxError:
        return False


def _reparse_with_helpers(state: LineageState, graph, audit: list[dict]) -> list:
    """Re-evaluate uploaded scripts that call helpers an SME has now supplied."""
    helpers: dict = {}
    for src in graph.helper_modules.values():
        helpers.update(extract_helpers(src))
    open_calls = {c.rsplit(".", 1)[-1] for e in graph.data_flow_edges() for c in graph.unresolved_opaque(e)}
    wanted = open_calls & set(helpers)
    out = []
    for art in state.get("artifacts", []):
        name = art.get("filename", "")
        content = art.get("content")
        if not (name.lower().endswith(".py") and isinstance(content, str)) or _is_helper_module(art):
            continue
        if not any(re.search(rf"\b{re.escape(h)}\b", content) for h in wanted):
            continue
        try:
            frag = _parse_python_file(content, name, helpers)
        except Exception as exc:
            audit.append({"step": "helper_module_resolved", "artifact": name,
                          "warning": f"re-parse failed: {type(exc).__name__}", "ts": _now()})
            continue
        if not frag.edges:
            continue
        for e in frag.edges:
            e.evidence = f"{e.evidence or name} (re-read with helper module(s) supplied by SME)"
        audit.append({"step": "helper_module_resolved", "artifact": name,
                      "functions": sorted(wanted), "edges": len(frag.edges), "ts": _now()})
        out.append(frag)
    return out


def merge_response_artifacts_node(state: LineageState) -> dict:
    """
    Parse lineage artifacts (scripts, notebooks, ADF/PBI JSON) that SMEs sent as
    their reply and merge them into the existing graph. Gaps are then re-detected
    by the next node: a gap closes only when the new lineage actually covers it.
    """
    responses = [r for r in state.get("sme_responses", []) if r.get("artifact")]
    if not responses:
        return {}

    graph = state["lineage_graph"]
    audit: list[dict] = []
    new_fragments = []
    new_helpers = False
    for r in responses:
        artifact, sme = r["artifact"], r.get("sme_email") or ""
        name = artifact.get("filename", "unknown")
        if _is_helper_module(artifact):
            # A shared helper module (functions, no writes): keep its source and
            # re-read the notebooks that call it, below.
            graph.helper_modules[name] = artifact.get("content", "")
            new_helpers = True
            audit.append({"step": "parse_response_artifact", "artifact": name,
                          "parser": "helper_module", "functions": sorted(extract_helpers(artifact["content"])),
                          "sme": sme, "ts": _now()})
            continue
        parser = find_parser(artifact) if isinstance(artifact, dict) else None
        if parser is None:
            audit.append({"step": "parse_response_artifact", "artifact": name, "parser": None,
                          "warning": "no parser found", "sme": sme, "ts": _now()})
            continue
        try:
            fragment = parser.parse(artifact)
        except Exception as exc:  # a malformed upload must not kill the run
            audit.append({"step": "parse_response_artifact", "artifact": name,
                          "parser": type(parser).__name__, "warning": f"parse failed: {type(exc).__name__}",
                          "sme": sme, "ts": _now()})
            continue
        fragment.raw_metadata["sme_supplied_by"] = sme
        fragment.raw_metadata["gap_ids"] = [x["gap_id"] for x in responses
                                             if x.get("gap_id") and x.get("artifact_name") == name]
        for e in fragment.edges:
            e.evidence = f"{e.evidence or name} (supplied by SME {sme or 'unknown'})"
        usage = fragment.raw_metadata.get("usage_event") or make_usage_event(
            "parse", "deterministic", "success", artifact=name,
        )
        usage.setdefault("artifact", name)
        usage.setdefault("parser", type(parser).__name__)
        audit.append({"step": "parse_response_artifact", "artifact": name,
                      "parser": type(parser).__name__, "nodes": len(fragment.nodes),
                      "edges": len(fragment.edges), "sme": sme, "ts": _now()})
        audit.append(usage)
        if not fragment.edges and not fragment.raw_metadata.get("feed_status"):
            audit.append({"step": "parse_response_artifact", "artifact": name,
                          "warning": "artifact yielded no lineage edges", "ts": _now()})
            continue
        new_fragments.append(fragment)

    if new_helpers:
        new_fragments.extend(_reparse_with_helpers(state, graph, audit))

    if not new_fragments:
        return {"audit_trail": audit}

    before = {_gap_signature(g) for g in state.get("gaps", []) if not g.resolved}
    merged = merge_fragments_into_graph(graph, new_fragments, prior_fragments=state.get("fragments", []))
    score_graph(merged)

    after_gaps = detect_gaps(merged)
    after = {_gap_signature(g) for g in after_gaps}
    closed = before - after
    audit.append({"step": "merge_response_artifacts", "artifacts": [f.artifact_name for f in new_fragments],
                  "nodes": len(merged.nodes), "edges": len(merged.edges),
                  "gaps_closed": len(closed), "ts": _now()})

    # Named gaps that survive the merge: tell the SME what happened on the re-ask.
    questions = [dict(q) for q in state.get("sme_questions", [])]
    named = {x["gap_id"]: x.get("artifact_name") for x in responses if x.get("gap_id")}
    gap_by_id = {g.id: g for g in state.get("gaps", [])}
    for gap_id, art in named.items():
        gap = gap_by_id.get(gap_id)
        if gap is None or _gap_signature(gap) not in after:
            continue
        for q in questions:
            if q.get("gap_id") == gap_id:
                q["follow_up"] = f"'{art}' was parsed but did not cover this gap."
        audit.append({"step": "artifact_gap_still_open", "gap_id": gap_id, "artifact": art, "ts": _now()})

    return {
        "lineage_graph": merged,
        "fragments": new_fragments,
        "sme_questions": questions,
        "status": "artifacts_merged",
        "audit_trail": audit,
    }


def score_and_finalize_node(state: LineageState) -> dict:
    scores = score_graph(state["lineage_graph"])
    return {
        "confidence_scores": scores,
        "status": "finalized",
        "audit_trail": [{"step": "scoring", "edges_scored": len(scores), "ts": _now()}],
    }


def generate_visuals_node(state: LineageState) -> dict:
    graph = state["lineage_graph"]
    visuals = {
        "mermaid": generate_mermaid(graph),
        "graphviz": generate_graphviz_dot(graph),
    }
    return {
        "visuals": visuals,
        "status": "visuals_ready",
        "audit_trail": [{"step": "visualize", "ts": _now()}],
    }


def publish_to_catalog_node(state: LineageState) -> dict:
    catalog = state.get("target_catalog", "dry_run")
    publisher = get_publisher(catalog)
    result = publisher.publish(state["lineage_graph"], state["run_id"])
    return {
        "catalog_published": result.success,
        "status": "published" if result.success else "publish_failed",
        "audit_trail": [{"step": "publish", "catalog": catalog, "success": result.success,
                         "errors": result.errors, "ts": _now()}],
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def _should_loop_to_sme(state: LineageState) -> str:
    open_gaps = [g for g in state.get("gaps", []) if not g.resolved]
    iteration = state.get("iteration", 0)
    if open_gaps and iteration < settings.max_sme_iterations:
        return "sme"
    return "finalize"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None):
    workflow = StateGraph(LineageState)

    workflow.add_node("ingest_artifacts", ingest_artifacts)
    workflow.add_node("parse_artifacts", parse_artifacts)
    workflow.add_node("stitch_graph", stitch_graph_node)
    workflow.add_node("detect_gaps", detect_gaps_node)
    workflow.add_node("generate_sme_questions", generate_sme_questions_node)
    workflow.add_node("send_emails", send_emails_node)
    workflow.add_node("await_sme_responses", await_sme_responses_node)
    workflow.add_node("process_responses", process_responses_node)
    workflow.add_node("merge_response_artifacts", merge_response_artifacts_node)
    workflow.add_node("score_and_finalize", score_and_finalize_node)
    workflow.add_node("generate_visuals", generate_visuals_node)
    workflow.add_node("publish_to_catalog", publish_to_catalog_node)

    workflow.set_entry_point("ingest_artifacts")
    workflow.add_edge("ingest_artifacts", "parse_artifacts")
    workflow.add_edge("parse_artifacts", "stitch_graph")
    workflow.add_edge("stitch_graph", "detect_gaps")

    workflow.add_conditional_edges(
        "detect_gaps",
        _should_loop_to_sme,
        {"sme": "generate_sme_questions", "finalize": "score_and_finalize"},
    )

    workflow.add_edge("generate_sme_questions", "send_emails")
    workflow.add_edge("send_emails", "await_sme_responses")
    workflow.add_edge("await_sme_responses", "process_responses")
    # No full re-stitch (it would drop SME-added edges): artifacts SMEs sent as
    # replies are merged incrementally, then gaps are re-detected.
    workflow.add_edge("process_responses", "merge_response_artifacts")
    workflow.add_edge("merge_response_artifacts", "detect_gaps")

    workflow.add_edge("score_and_finalize", "generate_visuals")
    workflow.add_edge("generate_visuals", END)
    # publish_to_catalog is intentionally NOT in the automatic workflow —
    # publishing is triggered explicitly via POST /runs/{id}/publish from the UI.

    return workflow.compile(checkpointer=checkpointer or MemorySaver())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
