"""Power BI derived tables, relationships (separate edge kind), reports, measures."""
import json
from unittest.mock import patch

import networkx as nx

from src.catalog.publisher import get_publisher
from src.graph.gap_detector import detect_gaps
from src.graph.models import (
    LineageEdge, LineageFragment, LineageNode, SystemType,
)
from src.graph.stitcher import merge_fragments_into_graph, stitch_fragments, to_networkx
from src.parsers.pbi_parser import PbiParser
from src.scoring.confidence import graph_confidence_summary, score_graph
from src.sme.response_processor import _find_or_create_node
from src.visualization.diagram_generator import generate_graphviz_dot, generate_mermaid

_NAV = ('let Source = Databricks.Catalogs("h","p",[Catalog="cat", Database="mart"]), '
        'S = Source{[Name="mart",Kind="Schema"]}[Data], '
        'T = S{[Name="%s",Kind="View"]}[Data] in T')

MODEL = {
    "name": "Store Weekly Performance",
    "owner": "bi@x.com",
    "workspace": {"name": "Trading"},
    "endorsement": "Certified",
    "tables": [
        {"name": "KPI Net Sales",
         "partitions": [{"source": {"type": "m", "expression": _NAV % "kpi_net_sales"}}],
         "measures": [{"name": "Net Sales", "expression": "SUM('KPI Net Sales'[net_sales_eur])",
                       "description": "CDE-FIN-001"}]},
        {"name": "KPI OSA",
         "partitions": [{"source": {"type": "m", "expression": _NAV % "kpi_osa"}}],
         "measures": [{"name": "OSA %", "expression":
                       "DIVIDE(SUM('KPI OSA'[a]), SUM('KPI Net Sales'[b]))"}]},
        {"name": "Dim Store", "partitions": [{"source": {"type": "m", "expression":
            'let Src = #"KPI Net Sales", Sel = Table.SelectColumns(Src, {"store_key"}) '
            'in Table.Distinct(Sel)'}}]},
    ],
    "relationships": [
        {"from": "KPI Net Sales[store_key]", "to": "Dim Store[store_key]", "cardinality": "manyToOne"},
        {"from": "KPI OSA[store_key]", "to": "Dim Store[store_key]", "cardinality": "manyToOne"},
        {"from": "Ghost[k]", "to": "Dim Store[k]"},                     # unknown table: skipped
    ],
    "reports": [{"name": "CFO Dashboard", "audience": "Finance", "pages": ["Net Sales"]}],
}


def _frag(model=MODEL):
    return PbiParser().parse({"filename": "m.json", "content": json.dumps(model)})


def _edges(frag, kind=None):
    by = {n.id: n.full_path for n in frag.nodes}
    return {(by[e.source_id], by[e.target_id], e.kind) for e in frag.edges if kind in (None, e.kind)}


P = "pbi://Store Weekly Performance"


def test_dim_store_derived_from_its_source_table():
    frag = _frag()
    assert (f"{P}/KPI Net Sales", f"{P}/Dim Store", "data_flow") in _edges(frag)
    assert (f"{P}/Dim Store", P, "data_flow") in _edges(frag)
    e = next(e for e in frag.edges if e.target_id == next(
        n.id for n in frag.nodes if n.full_path.endswith("/Dim Store")) and e.kind == "data_flow"
        and "derived" in e.transformation)
    assert "Table.SelectColumns" in e.transformation and "Table.Distinct" in e.transformation


def test_relationships_are_separate_kind_and_skip_unknown_tables():
    rels = _edges(_frag(), "relationship")
    assert rels == {(f"{P}/KPI Net Sales", f"{P}/Dim Store", "relationship"),
                    (f"{P}/KPI OSA", f"{P}/Dim Store", "relationship")}
    t = next(e.transformation for e in _frag().edges if e.kind == "relationship")
    assert t == "relationship: store_key (manyToOne)"


def test_tmsl_style_relationship_and_inactive():
    model = json.loads(json.dumps(MODEL))
    model["relationships"] = [{"fromTable": "KPI OSA", "fromColumn": "k", "toTable": "Dim Store",
                               "toColumn": "key", "isActive": False}]
    e = next(e for e in _frag(model).edges if e.kind == "relationship")
    assert e.transformation == "relationship: k ↔ key (manyToOne) (inactive)"


def test_reports_measures_and_metadata():
    frag = _frag()
    edges = _edges(frag)
    assert (P, "pbi://report/CFO Dashboard", "data_flow") in edges
    assert (f"{P}/KPI Net Sales", f"{P}/KPI Net Sales[Net Sales]", "data_flow") in edges
    # a measure that references two tables is fed by both
    assert (f"{P}/KPI OSA", f"{P}/KPI OSA[OSA %]", "data_flow") in edges
    assert (f"{P}/KPI Net Sales", f"{P}/KPI OSA[OSA %]", "data_flow") in edges
    ds = next(n for n in frag.nodes if n.full_path == P)
    assert ds.owner == "bi@x.com" and "Trading" in ds.description and "Certified" in ds.description
    assert "Finance" in next(n for n in frag.nodes if n.name == "CFO Dashboard").description


def test_relationships_do_not_create_cycles_gaps_scores_or_publishing():
    g = stitch_fragments([_frag()])
    assert nx.is_directed_acyclic_graph(to_networkx(g))
    assert sum(e.kind == "relationship" for e in g.edges) == 2
    rel_ids = {e.id for e in g.edges if e.kind == "relationship"}

    scores = score_graph(g)
    assert not (set(scores) & rel_ids)
    assert graph_confidence_summary(g, scores)["total_edges"] == len(g.data_flow_edges())
    assert not any(x.edge_id in rel_ids for x in detect_gaps(g))

    for e in g.data_flow_edges():
        e.review_status, e.reviewed_by = "approved", "owner@x"
    with patch("src.auth.settings.lineage_users_json", '{"owner@x":{"password":"x","role":"Data Owner"}}'):
        result = get_publisher("dry_run").publish(g, "run-1")
    assert result.edges_published == len(g.data_flow_edges())


def test_relationship_and_data_flow_between_same_pair_both_kept():
    a = LineageNode(name="a", system=SystemType.BI, full_path="pbi://d/a")
    b = LineageNode(name="b", system=SystemType.BI, full_path="pbi://d/b")
    f = LineageFragment(artifact_name="t", artifact_type="pbi", nodes=[a, b], edges=[
        LineageEdge(source_id=a.id, target_id=b.id, confidence=0.85, transformation="derived"),
        LineageEdge(source_id=a.id, target_id=b.id, confidence=0.85, kind="relationship",
                    transformation="relationship: k (manyToOne)"),
    ])
    g = stitch_fragments([f])
    assert sorted(e.kind for e in g.edges) == ["data_flow", "relationship"]


def test_diagram_draws_relationships_dashed_without_arrowhead():
    g = stitch_fragments([_frag()])
    m = generate_mermaid(g)
    rel_lines = [l for l in m.splitlines() if "-.-|" in l]
    assert len(rel_lines) == 2 and all("relationship: store_key (manyToOne)" in l for l in rel_lines)
    dot = generate_graphviz_dot(g)
    assert dot.count("dir=none") == 2


def test_relationship_kind_survives_merge_into_existing_graph():
    base = stitch_fragments([LineageFragment(artifact_name="x", artifact_type="sql", nodes=[
        LineageNode(name="t", system=SystemType.DATABRICKS, full_path="c.s.t")])])
    merged = merge_fragments_into_graph(base, [_frag()])
    assert sum(e.kind == "relationship" for e in merged.edges) == 2


def test_sme_named_bi_nodes_merge_with_pbi_nodes_in_either_order():
    sme = LineageNode(name="Net Sales", system=SystemType.BI, full_path="Net Sales")
    sme_edge_src = LineageNode(name="kpi", system=SystemType.DATABRICKS, full_path="cat.mart.kpi_net_sales")
    f = LineageFragment(artifact_name="sme", artifact_type="t", nodes=[sme, sme_edge_src],
                        edges=[LineageEdge(source_id=sme_edge_src.id, target_id=sme.id, confidence=0.95)])
    g = stitch_fragments([f, _frag()])           # pbi after the SME node
    assert [n.name for n in g.nodes.values()].count("Net Sales") == 1
    assert next(n for n in g.nodes.values() if n.name == "Net Sales").full_path.startswith("pbi://")

    g2 = stitch_fragments([_frag()])             # SME answer arrives later
    node = _find_or_create_node("Net Sales", SystemType.BI, g2)
    assert node.full_path == f"{P}/KPI Net Sales[Net Sales]"
    assert len(g2.nodes) == len(stitch_fragments([_frag()]).nodes)


def test_ambiguous_bi_name_is_not_merged():
    g = stitch_fragments([_frag()])
    twin = LineageNode(name="Net Sales", system=SystemType.BI, full_path="pbi://other/Net Sales")
    g.nodes[twin.id] = twin                      # two pbi:// nodes now share the name
    assert _find_or_create_node("Net Sales", SystemType.BI, g).full_path == "Net Sales"
