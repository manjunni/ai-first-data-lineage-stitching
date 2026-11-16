"""
Power BI JSON parser.

Handles three shapes, all deterministic (json + regex + sqlglot):

* TMSL / ``model.bim`` semantic models — each table's partition source (Power
  Query M or a DirectQuery SQL ``query``) yields source → table edges, and every
  table feeds a dataset node ``pbi://<dataset>``.
* PBIR / ``definition.pbir`` and legacy report JSON — a ``datasetReference``
  yields ``pbi://<dataset>`` → ``pbi://report/<name>``.

Falls back to the LLM only when a recognised file yields no edges.
Nodes are BI-system (``pbi://`` namespace); upstream sources use the same
``schema.table`` / ``abfss://`` paths as the SQL and notebook parsers so the
stitcher joins them.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import PurePosixPath

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from langchain_core.messages import HumanMessage, SystemMessage

from src.parsers.base_parser import BaseParser
from src.parsers.sql_parser import _normalise_llm_node
from src.graph.models import (
    LineageFragment, LineageNode, LineageEdge, SystemType, ConfidenceLevel,
)
from src.llm_client import create_chat_model
from src.llm_usage import make_usage_event

_PBI_NS = "pbi://"


class PbiParser(BaseParser):

    def can_parse(self, artifact: dict) -> bool:
        filename = artifact.get("filename", "").lower()
        if not filename.endswith((".json", ".bim", ".pbir")):
            return False
        if artifact.get("artifact_type") == "pbi":
            return True
        return _kind(_load(artifact.get("content", ""))) is not None

    def parse(self, artifact: dict) -> LineageFragment:
        filename = artifact.get("filename", "unknown.json")
        content = artifact.get("content", "")
        fragment = LineageFragment(artifact_name=filename, artifact_type="pbi")
        data = _load(content)
        kind = _kind(data)
        if data is None or kind is None:
            return _parse_with_llm(content, filename)

        registry: dict[str, LineageNode] = {}
        try:
            if kind == "model":
                _parse_model(data, filename, fragment, registry)
            else:
                _parse_report(data, filename, fragment, registry)
        except Exception:
            pass

        if not fragment.edges:
            return _parse_with_llm(content, filename)
        return fragment


# ---------------------------------------------------------------------------
# Shape detection
# ---------------------------------------------------------------------------

def _load(content):
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _model_of(data: dict) -> dict | None:
    if isinstance(data.get("model"), dict) and "tables" in data["model"]:
        return data["model"]
    create = data.get("createOrReplace") or data.get("create")
    if isinstance(create, dict):
        db = create.get("database") or {}
        if isinstance(db.get("model"), dict):
            return db["model"]
    if "tables" in data and ("compatibilityLevel" in data or any(
        isinstance(t, dict) and "partitions" in t for t in data["tables"] if isinstance(data["tables"], list)
    )):
        return data
    return None


def _kind(data: dict | None) -> str | None:
    if not data or "properties" in data:   # ADF artifacts carry "properties"
        return None
    if _model_of(data):
        return "model"
    if "datasetReference" in data:
        return "report"
    return None


# ---------------------------------------------------------------------------
# Semantic model
# ---------------------------------------------------------------------------

def _node(path: str, name: str, system: SystemType, fragment: LineageFragment,
          registry: dict[str, LineageNode]) -> LineageNode:
    if path in registry:
        return registry[path]
    node = LineageNode(id=str(uuid.uuid4()), name=name, system=system, full_path=path)
    registry[path] = node
    fragment.nodes.append(node)
    return node


def _edge(src: LineageNode, tgt: LineageNode, transformation: str, evidence: str,
          confidence: float, fragment: LineageFragment) -> None:
    fragment.edges.append(LineageEdge(
        source_id=src.id, target_id=tgt.id, transformation=transformation,
        confidence=confidence, confidence_level=ConfidenceLevel.HIGH,
        evidence=evidence,
    ))


def _dataset_name(data: dict, model: dict, filename: str) -> str:
    create = data.get("createOrReplace") or {}
    db = create.get("database") or {}
    return (data.get("name") or db.get("name") or model.get("name")
            or PurePosixPath(filename).stem)


def _parse_model(data: dict, filename: str, fragment: LineageFragment,
                 registry: dict[str, LineageNode]) -> None:
    model = _model_of(data)
    dataset = _dataset_name(data, model, filename)
    ds_node = _node(f"{_PBI_NS}{dataset}", dataset, SystemType.BI, fragment, registry)
    evidence = f"parsed from {filename} via pbi/json"

    for table in model.get("tables", []):
        tname = table.get("name")
        if not tname:
            continue
        t_node = _node(f"{_PBI_NS}{dataset}/{tname}", tname, SystemType.BI, fragment, registry)
        any_source = False
        for part in table.get("partitions", []):
            source = part.get("source") or {}
            for info in _sources_of(source):
                src_node = _node(info["full_path"], info["name"], info["system"], fragment, registry)
                _edge(src_node, t_node, f"Power BI import of {tname}", evidence, 0.85, fragment)
                any_source = True
        if any_source:
            _edge(t_node, ds_node, f"table in dataset {dataset}", evidence, 0.85, fragment)


def _sources_of(source: dict) -> list[dict]:
    if source.get("query"):                    # DirectQuery SQL
        return _sql_tables(_text(source["query"]))
    expr = source.get("expression")
    return _m_sources(_text(expr)) if expr else []


def _text(value) -> str:
    return "\n".join(value) if isinstance(value, list) else str(value)


# --- Power Query M -----------------------------------------------------------

_M_SQL_NAV = re.compile(r'Schema\s*=\s*"([^"]+)"\s*,\s*Item\s*=\s*"([^"]+)"', re.IGNORECASE)
_M_NATIVE = re.compile(
    r'Value\.NativeQuery\s*\(\s*[\w.#]+(?:\([^)]*\))?\s*,\s*"((?:[^"]|"")*)"', re.IGNORECASE)
_M_DATALAKE = re.compile(r'AzureStorage\.DataLake(?:Contents)?\s*\(\s*"([^"]+)"', re.IGNORECASE)
_M_DBX_NAV = re.compile(r'Name\s*=\s*"([^"]+)"\s*,\s*Kind\s*=\s*"(Database|Schema|Table|View)"', re.IGNORECASE)
_M_ABFSS = re.compile(r'"((?:abfss?|wasbs?)://[^"]+)"', re.IGNORECASE)
_DFS_URL = re.compile(r"^https://([^./]+)\.dfs\.core\.windows\.net/([^/]+)/?(.*)$", re.IGNORECASE)


def _m_sources(m: str) -> list[dict]:
    out: list[dict] = []
    if re.search(r"\bDatabricks\.(Catalogs|Contents|Query)\b", m):
        names = {kind.lower(): name for name, kind in _M_DBX_NAV.findall(m)}
        if names.get("table") or names.get("view"):
            table = names.get("table") or names["view"]
            parts = [p for p in (names.get("database"), names.get("schema"), table) if p]
            out.append({"name": table, "full_path": ".".join(parts), "system": SystemType.DATABRICKS})
    for q in _M_NATIVE.findall(m):
        out.extend(_sql_tables(q.replace('""', '"').replace("#(lf)", "\n").replace("#(tab)", " ")))
    if not out:
        out.extend({"name": t, "full_path": f"{s}.{t}", "system": SystemType.SQL}
                   for s, t in _M_SQL_NAV.findall(m))
    for url in _M_DATALAKE.findall(m):
        d = _DFS_URL.match(url)
        if d:
            acct, container, rest = d.groups()
            out.append({"name": (rest.rstrip("/").split("/")[-1] or container),
                        "full_path": f"abfss://{container}@{acct}.dfs.core.windows.net/{rest.rstrip('/')}",
                        "system": SystemType.ADLS})
    for url in _M_ABFSS.findall(m):
        out.append({"name": url.rstrip("/").split("/")[-1], "full_path": url.rstrip("/"),
                    "system": SystemType.ADLS})
    seen, deduped = set(), []
    for s in out:
        if s["full_path"] not in seen:
            seen.add(s["full_path"])
            deduped.append(s)
    return deduped


def _sql_tables(sql: str) -> list[dict]:
    """Read-side tables of a SQL string (no code is executed — sqlglot AST only)."""
    for dialect in ("tsql", "spark", None):
        try:
            stmts = sqlglot.parse(sql, dialect=dialect)
            break
        except SqlglotError:
            stmts = None
    out, seen = [], set()
    for stmt in stmts or []:
        if stmt is None:
            continue
        ctes = {c.alias for c in stmt.find_all(exp.CTE)}
        for t in stmt.find_all(exp.Table):
            if not t.name or (not t.args.get("db") and t.name in ctes):
                continue
            db = t.args.get("db")
            cat = t.args.get("catalog")
            if cat and db:
                path, system = f"{cat.name}.{db.name}.{t.name}", SystemType.DATABRICKS
            elif db:
                path, system = f"{db.name}.{t.name}", SystemType.SQL
            else:
                path, system = t.name, SystemType.SQL
            if path not in seen:
                seen.add(path)
                out.append({"name": t.name, "full_path": path, "system": system})
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _parse_report(data: dict, filename: str, fragment: LineageFragment,
                  registry: dict[str, LineageNode]) -> None:
    ref = data.get("datasetReference") or {}
    dataset = None
    by_path = ref.get("byPath") or {}
    if by_path.get("path"):
        dataset = re.sub(r"\.(Dataset|SemanticModel)$", "", PurePosixPath(by_path["path"]).name)
    by_conn = ref.get("byConnection") or {}
    if not dataset and by_conn:
        m = re.search(r"Initial Catalog\s*=\s*([^;\"]+)", by_conn.get("connectionString", ""))
        dataset = (m.group(1).strip() if m else None) or by_conn.get("pbiModelDatabaseName")
    if not dataset:
        return
    report = data.get("name") or data.get("displayName") or PurePosixPath(filename).stem
    ds_node = _node(f"{_PBI_NS}{dataset}", dataset, SystemType.BI, fragment, registry)
    rp_node = _node(f"{_PBI_NS}report/{report}", report, SystemType.BI, fragment, registry)
    _edge(ds_node, rp_node, f"report {report} reads dataset {dataset}",
          f"parsed from {filename} via pbi/json", 0.85, fragment)


# ---------------------------------------------------------------------------
# LLM fallback
# ---------------------------------------------------------------------------

_FALLBACK_PROMPT = """\
You are a data lineage extraction assistant.
Given a Power BI JSON artifact (semantic model / TMSL / report definition), extract every
source→target lineage relationship (upstream tables or ADLS paths → dataset tables → reports).
Return ONLY valid JSON in this exact shape:
{"relationships": [
  {"source": {"name": "...", "full_path": "schema.table | abfss://... | pbi://dataset/table",
              "system": "databricks|adls|sql|bi|unknown"},
   "target": {"name": "...", "full_path": "...", "system": "..."},
   "transformation": "brief description"}]}
If you find nothing, return {"relationships": []}."""


def _parse_with_llm(content: str, filename: str) -> LineageFragment:
    fragment = LineageFragment(artifact_name=filename, artifact_type="pbi")
    registry: dict[str, LineageNode] = {}
    response, llm_called = None, False
    try:
        llm = create_chat_model()
        llm_called = True
        response = llm.invoke([
            SystemMessage(content=_FALLBACK_PROMPT),
            HumanMessage(content=f"File: {filename}\n\n{content}"),
        ])
        text = response.content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        data = json.loads(text)
    except Exception:
        fragment.raw_metadata["usage_event"] = make_usage_event(
            "parse", "llm", "failed", response=response, llm_called=llm_called, artifact=filename,
        )
        return fragment
    fragment.raw_metadata["usage_event"] = make_usage_event(
        "parse", "llm", "success", response=response, llm_called=True, artifact=filename,
    )
    for rel in data.get("relationships", []):
        s, t = _normalise_llm_node(rel.get("source", {})), _normalise_llm_node(rel.get("target", {}))
        if not s or not t:
            continue
        src = _node(s["full_path"], s["name"], s["system"], fragment, registry)
        tgt = _node(t["full_path"], t["name"], t["system"], fragment, registry)
        fragment.edges.append(LineageEdge(
            source_id=src.id, target_id=tgt.id, transformation=rel.get("transformation"),
            confidence=0.60, confidence_level=ConfidenceLevel.MEDIUM,
            evidence=f"LLM fallback from {filename}",
        ))
    return fragment
