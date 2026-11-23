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
          registry: dict[str, LineageNode], description: str | None = None,
          owner: str | None = None) -> LineageNode:
    if path in registry:
        node = registry[path]
        node.description = node.description or description
        node.owner = node.owner or owner
        return node
    node = LineageNode(id=str(uuid.uuid4()), name=name, system=system, full_path=path,
                       description=description, owner=owner)
    registry[path] = node
    fragment.nodes.append(node)
    return node


def _edge(src: LineageNode, tgt: LineageNode, transformation: str, evidence: str,
          confidence: float, fragment: LineageFragment, kind: str = "data_flow") -> None:
    fragment.edges.append(LineageEdge(
        source_id=src.id, target_id=tgt.id, transformation=transformation, kind=kind,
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
    meta = {**data, **model}
    ws = (meta.get("workspace") or {}).get("name") if isinstance(meta.get("workspace"), dict) else None
    description = ", ".join(x for x in (
        f"workspace {ws}" if ws else None,
        meta.get("endorsement") and f"{meta['endorsement']}",
        meta.get("refresh") and isinstance(meta["refresh"], dict) and meta["refresh"].get("schedule")
        and f"refresh {meta['refresh']['schedule']}",
    ) if x) or None
    ds_node = _node(f"{_PBI_NS}{dataset}", dataset, SystemType.BI, fragment, registry,
                    description=description, owner=meta.get("owner"))
    evidence = f"parsed from {filename} via pbi/json"
    tables = [t for t in model.get("tables", []) if t.get("name")]
    table_names = {t["name"] for t in tables}

    def table_node(name: str) -> LineageNode:
        return _node(f"{_PBI_NS}{dataset}/{name}", name, SystemType.BI, fragment, registry)

    for table in tables:
        tname = table["name"]
        t_node = table_node(tname)
        any_source = False
        for part in table.get("partitions", []):
            source = part.get("source") or {}
            for info in _sources_of(source):
                src_node = _node(info["full_path"], info["name"], info["system"], fragment, registry)
                _edge(src_node, t_node, f"Power BI import of {tname}", evidence, 0.85, fragment)
                any_source = True
            # Derived table: its query reads other tables of the same model.
            m_text = _text(source.get("expression") or source.get("query") or "")
            for ref in _table_refs(m_text, table_names - {tname}):
                funcs = list(dict.fromkeys(re.findall(r"\b(Table\.\w+)", m_text)))
                how = f" ({', '.join(funcs)})" if funcs else ""
                _edge(table_node(ref), t_node, f"derived from {ref}{how}", evidence, 0.85, fragment)
                any_source = True
        if any_source:
            _edge(t_node, ds_node, f"table in dataset {dataset}", evidence, 0.85, fragment)

        for measure in table.get("measures", []):
            mname = measure.get("name")
            if not mname:
                continue
            m_node = _node(f"{_PBI_NS}{dataset}/{tname}[{mname}]", mname, SystemType.BI, fragment,
                           registry, description=measure.get("description"))
            dax = " ".join(str(measure.get("expression", "")).split())
            refs = _dax_table_refs(dax, table_names) or [tname]
            for ref in refs:
                _edge(table_node(ref), m_node, f"DAX: {dax[:200]}" if dax else "measure",
                      evidence, 0.85, fragment)

    _parse_relationships(meta, table_names, dataset, evidence, fragment, table_node)
    _parse_report_list(meta, dataset, ds_node, evidence, fragment, registry)


_TABLE_COL = re.compile(r"^\s*'?(.+?)'?\s*\[(.+?)\]\s*$")


def _split_ref(value) -> tuple[str | None, str | None]:
    """'KPI Net Sales[store_key]' / "'Dim Store'[store_key]" → (table, column)."""
    m = _TABLE_COL.match(str(value or ""))
    return (m.group(1), m.group(2)) if m else (None, None)


def _parse_relationships(meta: dict, table_names: set[str], dataset: str, evidence: str,
                         fragment: LineageFragment, table_node) -> None:
    """
    Model relationships become ``kind="relationship"`` edges (drawn dashed, no
    arrowhead, ignored by gap detection/scoring/publishing): they say two tables
    join on a key, not that data flows between them.
    """
    for rel in meta.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        ftable, fcol = _split_ref(rel.get("from"))
        ttable, tcol = _split_ref(rel.get("to"))
        ftable = ftable or rel.get("fromTable")
        fcol = fcol or rel.get("fromColumn")
        ttable = ttable or rel.get("toTable")
        tcol = tcol or rel.get("toColumn")
        if ftable not in table_names or ttable not in table_names or ftable == ttable:
            continue
        card = rel.get("cardinality") or (
            f"{rel['fromCardinality']}To{str(rel.get('toCardinality', 'one')).capitalize()}"
            if rel.get("fromCardinality") else "manyToOne")
        inactive = " (inactive)" if rel.get("isActive") is False else ""
        cols = fcol if fcol == tcol else f"{fcol} ↔ {tcol}"
        _edge(table_node(ftable), table_node(ttable), f"relationship: {cols} ({card}){inactive}",
              evidence, 0.85, fragment, kind="relationship")


def _parse_report_list(meta: dict, dataset: str, ds_node: LineageNode, evidence: str,
                       fragment: LineageFragment, registry: dict[str, LineageNode]) -> None:
    for rp in meta.get("reports") or []:
        name = rp.get("name") if isinstance(rp, dict) else None
        if not name:
            continue
        desc = ", ".join(x for x in (
            rp.get("audience") and f"audience: {rp['audience']}",
            rp.get("pages") and f"pages: {', '.join(map(str, rp['pages']))}",
        ) if x) or None
        rp_node = _node(f"{_PBI_NS}report/{name}", name, SystemType.BI, fragment, registry,
                        description=desc)
        _edge(ds_node, rp_node, f"report {name} reads dataset {dataset}", evidence, 0.85, fragment)


def _table_refs(m: str, names: set[str]) -> list[str]:
    """Other model tables an M query reads: ``#"Table Name"`` or a bare identifier."""
    found = [n for n in re.findall(r'#"([^"]+)"', m) if n in names]
    for n in names:
        if re.fullmatch(r"[A-Za-z_]\w*", n) and re.search(
                rf'(?<![\w".#]){re.escape(n)}(?![\w"(])', m):
            found.append(n)
    return list(dict.fromkeys(found))


_DAX_TABLE = re.compile(r"'([^']+)'\s*\[|\b([A-Za-z_]\w*)\s*\[")


def _dax_table_refs(dax: str, names: set[str]) -> list[str]:
    found = [a or b for a, b in _DAX_TABLE.findall(dax)]
    return list(dict.fromkeys(n for n in found if n in names))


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
_M_DBX_CATALOG = re.compile(r'\bCatalog\s*=\s*"([^"]+)"', re.IGNORECASE)
_M_ABFSS = re.compile(r'"((?:abfss?|wasbs?)://[^"]+)"', re.IGNORECASE)
_DFS_URL = re.compile(r"^https://([^./]+)\.dfs\.core\.windows\.net/([^/]+)/?(.*)$", re.IGNORECASE)


def _m_sources(m: str) -> list[dict]:
    out: list[dict] = []
    if re.search(r"\bDatabricks\.(Catalogs|Contents|Query)\b", m):
        names = {kind.lower(): name for name, kind in _M_DBX_NAV.findall(m)}
        if names.get("table") or names.get("view"):
            table = names.get("table") or names["view"]
            # Unity Catalog name: the catalog is either a Kind="Database" navigation
            # step or the connector's Catalog="..." option. Without it the node would be
            # "schema.table" and never merge with the 3-part name SQL/UC artifacts use.
            opt = _M_DBX_CATALOG.search(m)
            catalog = names.get("database") or (opt.group(1) if opt else None)
            parts = [p for p in (catalog, names.get("schema"), table) if p]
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
