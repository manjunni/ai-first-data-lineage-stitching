from __future__ import annotations

import concurrent.futures
from typing import Callable, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.graph.models import Gap, LineageGraph, LineageEdge
from src.graph.paths import adls_display_name
from src.graph.stewardship import stewardship_required
from config.settings import settings
from src.llm_client import create_chat_model
from src.llm_usage import make_usage_event

# ---------------------------------------------------------------------------
# Gap-type templates
# Templates are filled with graph context; LLM polishes them into natural
# questions only when the context is rich enough to warrant it.
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, str] = {
    "missing_source": (
        "Where does the data in '{node_name}' ({system}) come from? "
        "Please provide the source system (e.g. ADLS path, SQL table, Databricks table) "
        "that feeds into this table or file."
    ),
    "missing_target": (
        "Does '{node_name}' ({system}) feed data into any downstream system? "
        "(e.g. Power BI report, SQL Server table, another Databricks table) "
        "If so, what is the target, and how is the data loaded there?"
    ),
    "unknown_system": (
        "Which platform hosts '{node_name}' (documented path: {full_path})? "
        "Is it Azure Data Lake Storage, Databricks, Azure SQL, Power BI, "
        "or another system?"
    ),
    "unresolved_dataset_ref": (
        "The ADF pipeline references a dataset named '{dataset_name}'. "
        "What is its actual storage location? "
        "For example: an ADLS path (abfss://...), a SQL table (schema.table), "
        "or a Databricks Delta table (catalog.schema.table)."
    ),
    "low_confidence_edge": (
        "Can you confirm that data flows from '{source_name}' → '{target_name}'? "
        "The automated analysis found this link but was only {confidence:.0%} confident. "
        "Documented transformation: {transformation}. "
        "Is this correct? If not, please describe the actual relationship."
    ),
    "isolated_subgraph": (
        "These connected tables have no documented data origin: {node_names}. "
        "What system provides the raw data for this group? "
        "Please describe the original source (system type and path or table name)."
    ),
    "stewardship_required": (
        "No pipeline or code in the uploaded artifacts produces '{node_name}' ({location}), "
        "and no producer has been declared for it. {steward}"
        "Who delivers this data, and how (source system, team, manual upload)? "
        "Your answer will be recorded as the attested producer in the data catalog."
    ),
    "conflicting_producers": (
        "'{node_name}' is written by more than one piece of code: {claims}. "
        "{evidence}"
        "Which one is live in production? Please reply with the notebook/file name "
        "(or 'both' if they legitimately write different parts of the table)."
    ),
    "conflicting_feed_status": (
        "Our sources disagree about the feed '{source_name}' → '{target_name}': {claims}. "
        "Is this feed live in production? Please reply 'live' or 'inactive' (or name the "
        "document you trust, or 'both' if they describe different things)."
    ),
    "opaque_transformation": (
        "The code that builds '{node_name}' calls helper functions we cannot see: {helpers}. "
        "What tables or files do they read, and what do they do to the data (joins, filters, "
        "new columns)? You can reply with the helper module itself (.py upload) or list the "
        "inputs, e.g. 'strip_vat reads catalog.ref.vat_rate; to_eur reads catalog.ref.fx_rate_daily'."
    ),
    "contradictory_paths": (
        "There are conflicting records about how data flows from "
        "'{source_name}' to '{target_name}'. "
        "Which of these transformations is correct: {transforms}? "
        "Or please describe the actual transformation."
    ),
}

_LLM_SYSTEM_PROMPT = """\
You are a data governance assistant helping document enterprise data lineage.
You will receive a draft question for a subject matter expert (SME) and supporting context.
Rewrite the question to be clear, concise, and professional — suitable for a business analyst.
- Use plain English, avoid technical jargon where possible.
- Keep the answer to a single question (or numbered sub-questions if unavoidable).
- Do not add preamble or explanation — return ONLY the rewritten question text."""


def generate_questions(
    gaps: list[Gap],
    graph: LineageGraph,
    enrich_with_llm: bool = True,
    usage_callback: Optional[Callable[[dict], None]] = None,
) -> list[dict]:
    """
    Build one question dict per open gap.

    Each dict contains:
      gap_id, gap_type, question, sme_email, answered, context_summary

    If enrich_with_llm=True, all LLM calls run in parallel (ThreadPoolExecutor).
    If the LLM call fails for a gap, the template question is used as fallback.
    """
    open_gaps = [g for g in gaps if not g.resolved]
    if not open_gaps:
        return []

    # Build template questions (fast, no LLM)
    drafts: list[dict] = []
    for gap in open_gaps:
        template_q, context = _fill_template(gap, graph)
        sme_email = _resolve_sme_email(gap, graph)
        drafts.append({
            "gap_id":          gap.id,
            "gap_type":        gap.gap_type,
            "node_id":         gap.node_id,
            "edge_id":         gap.edge_id,
            "question":        template_q,
            "sme_email":       sme_email,
            "answered":        False,
            "context_summary": context,
        })

    if not enrich_with_llm:
        if usage_callback:
            for draft in drafts:
                usage_callback(make_usage_event(
                    "question_generation", "deterministic", "success",
                    gap_id=draft["gap_id"],
                ))
        return drafts

    # Enrich all drafts in parallel
    try:
        llm = _get_llm()
    except Exception as exc:
        if usage_callback:
            for draft in drafts:
                usage_callback(make_usage_event(
                    "question_generation", "deterministic", "fallback",
                    gap_id=draft["gap_id"], error_type=type(exc).__name__,
                ))
        return drafts
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_llm_enrich, llm, d["question"], d["context_summary"]): i
            for i, d in enumerate(drafts)
        }
        for future, idx in futures.items():
            try:
                enriched, response = future.result(timeout=30)
                drafts[idx]["question"] = enriched
                if usage_callback:
                    usage_callback(make_usage_event(
                        "question_generation", "llm", "success", response=response,
                        llm_called=True, gap_id=drafts[idx]["gap_id"],
                    ))
            except Exception as exc:
                if usage_callback:
                    usage_callback(make_usage_event(
                        "question_generation", "llm", "fallback", llm_called=True,
                        gap_id=drafts[idx]["gap_id"], error_type=type(exc).__name__,
                    ))
                pass  # keep template question as fallback

    return drafts


# ---------------------------------------------------------------------------
# Template filling
# ---------------------------------------------------------------------------

def _fill_template(gap: Gap, graph: LineageGraph) -> tuple[str, str]:
    """Return (filled_question, context_summary) for a gap."""
    tpl = _TEMPLATES.get(gap.gap_type, gap.description)
    context = gap.description

    try:
        if gap.gap_type == "missing_source":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                return tpl.format(node_name=node.name, system=node.system.value), context

        elif gap.gap_type == "missing_target":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                return tpl.format(node_name=node.name, system=node.system.value), context

        elif gap.gap_type == "unknown_system":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                return tpl.format(node_name=node.name, full_path=node.full_path), context

        elif gap.gap_type == "unresolved_dataset_ref":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                dataset_name = node.full_path.replace("adf://", "")
                return tpl.format(dataset_name=dataset_name), context

        elif gap.gap_type == "low_confidence_edge":
            edge = _find_edge(gap.edge_id, graph)
            if edge:
                src = graph.nodes.get(edge.source_id)
                tgt = graph.nodes.get(edge.target_id)
                return tpl.format(
                    source_name=src.name if src else "unknown",
                    target_name=tgt.name if tgt else "unknown",
                    confidence=edge.confidence,
                    transformation=edge.transformation or "undocumented",
                ), context

        elif gap.gap_type == "isolated_subgraph":
            names = _extract_names_from_description(gap.description)
            return tpl.format(node_names=names), context

        elif gap.gap_type == "stewardship_required":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                info = stewardship_required(graph).get(node.id, {})
                steward = (
                    f"Our records suggest {info['suggested_steward']} is responsible "
                    f"(from {info['steward_evidence']}). "
                ) if info.get("suggested_steward") else ""
                return tpl.format(
                    node_name=node.name,
                    location=adls_display_name(node.full_path),
                    steward=steward,
                ), context

        elif gap.gap_type == "conflicting_producers":
            node = graph.nodes.get(gap.node_id or "")
            conflict = next((c for c in graph.producer_conflicts if c.target_id == gap.node_id), None)
            if node and conflict:
                claims = ", ".join(
                    f"{c.artifact} ({c.notebook_path})" if c.notebook_path else c.artifact
                    for c in conflict.claims
                )
                ev = []
                for c in conflict.claims:
                    if c.orchestrated_by:
                        ev.append(f"ADF schedules {c.artifact}")
                    if c.matches_catalog_last_write:
                        ev.append(f"Unity Catalog shows {c.artifact} wrote the table last")
                evidence = (". ".join(ev) + ". ") if ev else ""
                return tpl.format(node_name=node.full_path, claims=claims, evidence=evidence), context

        elif gap.gap_type == "conflicting_feed_status":
            edge = _find_edge(gap.edge_id, graph)
            if edge:
                src, tgt = graph.nodes.get(edge.source_id), graph.nodes.get(edge.target_id)
                claims = "; ".join(
                    f"{c.artifact} says {c.status}" + (f" ({c.detail})" if c.detail else "")
                    for c in edge.status_claims
                )
                return tpl.format(
                    source_name=src.name if src else "unknown",
                    target_name=tgt.name if tgt else "unknown",
                    claims=claims,
                ), context

        elif gap.gap_type == "opaque_transformation":
            node = graph.nodes.get(gap.node_id or "")
            if node:
                calls: list[str] = []
                for e in graph.data_flow_edges():
                    if e.target_id == node.id:
                        calls += [c for c in graph.unresolved_opaque(e) if c not in calls]
                helpers = ", ".join(f"{c.rsplit('.', 1)[-1]} (from {c.rsplit('.', 1)[0]})"
                                    if "." in c else c for c in calls) or "unknown helpers"
                return tpl.format(node_name=node.name, helpers=helpers), context

        elif gap.gap_type == "contradictory_paths":
            edge = _find_edge(gap.edge_id, graph)
            if edge:
                src = graph.nodes.get(edge.source_id)
                tgt = graph.nodes.get(edge.target_id)
                transforms = _extract_transforms_from_description(gap.description)
                return tpl.format(
                    source_name=src.name if src else "unknown",
                    target_name=tgt.name if tgt else "unknown",
                    transforms=transforms,
                ), context

    except (KeyError, AttributeError):
        pass

    return gap.description, context


def _resolve_sme_email(gap: Gap, graph: LineageGraph) -> Optional[str]:
    """Find the best SME email: gap override → node owner → settings default."""
    if gap.sme_email:
        return gap.sme_email
    node = graph.nodes.get(gap.node_id or "")
    if node and node.owner and "@" in node.owner:
        return node.owner
    return getattr(settings, "default_sme_email", None)


# ---------------------------------------------------------------------------
# LLM enrichment
# ---------------------------------------------------------------------------

def _llm_enrich(llm: ChatOpenAI, draft: str, context: str) -> tuple[str, object]:
    response = llm.invoke([
        SystemMessage(content=_LLM_SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nDraft question:\n{draft}"),
    ])
    return response.content.strip(), response


def _get_llm() -> ChatOpenAI:
    return create_chat_model(temperature=0.2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_edge(edge_id: Optional[str], graph: LineageGraph) -> Optional[LineageEdge]:
    if not edge_id:
        return None
    return next((e for e in graph.edges if e.id == edge_id), None)


def _extract_names_from_description(desc: str) -> str:
    """Pull the quoted names list out of an isolated_subgraph description."""
    import re
    m = re.search(r"\(([^)]+)\)", desc)
    return m.group(1) if m else desc[:80]


def _extract_transforms_from_description(desc: str) -> str:
    """Pull the transforms list out of a contradictory_paths description."""
    import re
    m = re.search(r"\[([^\]]+)\]", desc)
    return m.group(1) if m else "see description"
