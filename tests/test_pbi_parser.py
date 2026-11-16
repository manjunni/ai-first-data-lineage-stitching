import json

from src.parsers.pbi_parser import PbiParser
from src.parsers.adf_parser import AdfParser
from src.parsers.registry import find_parser
from src.graph.models import SystemType

MODEL = {
    "name": "SalesModel",
    "compatibilityLevel": 1550,
    "model": {"tables": [
        {"name": "FactSales", "partitions": [{"source": {"type": "m", "expression": [
            "let",
            '  Source = Sql.Database("srv", "dw"),',
            '  t = Source{[Schema="dbo",Item="fact_sales"]}[Data]',
            "in t"]}}]},
        {"name": "DimStore", "partitions": [{"source": {"type": "m", "expression": (
            'let Source = Value.NativeQuery(Sql.Database("srv","dw"), '
            '"select s.id from dbo.stores s join ref.regions r on r.id = s.region_id") in Source')}}]},
        {"name": "Lake", "partitions": [{"source": {"type": "m", "expression":
            'let Source = AzureStorage.DataLake("https://acct.dfs.core.windows.net/gold/sales") in Source'}}]},
        {"name": "Dbx", "partitions": [{"source": {"type": "m", "expression": (
            'let Source = Databricks.Catalogs("h","p"), '
            'c = Source{[Name="main",Kind="Database"]}[Data], '
            's = c{[Name="gold",Kind="Schema"]}[Data], '
            't = s{[Name="margin",Kind="Table"]}[Data] in t')}}]},
        {"name": "Measures"},
    ]},
}
REPORT = {"name": "Weekly Sales", "datasetReference": {"byPath": {"path": "../SalesModel.Dataset"}}}


def _parse(data, name="m.json"):
    return PbiParser().parse({"filename": name, "content": json.dumps(data)})


def _paths(fragment):
    by_id = {n.id: n for n in fragment.nodes}
    return {(by_id[e.source_id].full_path, by_id[e.target_id].full_path) for e in fragment.edges}, by_id


def test_model_sources_and_systems():
    frag = _parse(MODEL)
    edges, by_id = _paths(frag)
    assert ("dbo.fact_sales", "pbi://SalesModel/FactSales") in edges
    assert ("dbo.stores", "pbi://SalesModel/DimStore") in edges
    assert ("ref.regions", "pbi://SalesModel/DimStore") in edges
    assert ("abfss://gold@acct.dfs.core.windows.net/sales", "pbi://SalesModel/Lake") in edges
    assert ("main.gold.margin", "pbi://SalesModel/Dbx") in edges
    assert ("pbi://SalesModel/FactSales", "pbi://SalesModel") in edges
    systems = {n.full_path: n.system for n in frag.nodes}
    assert systems["main.gold.margin"] == SystemType.DATABRICKS
    assert systems["pbi://SalesModel"] == SystemType.BI
    assert systems["abfss://gold@acct.dfs.core.windows.net/sales"] == SystemType.ADLS
    assert all(e.evidence.endswith("pbi/json") and e.confidence == 0.85 for e in frag.edges)
    assert "usage_event" not in frag.raw_metadata  # deterministic, no LLM


def test_report_links_dataset():
    edges, _ = _paths(_parse(REPORT, "r.json"))
    assert edges == {("pbi://SalesModel", "pbi://report/Weekly Sales")}


def test_can_parse_disjoint_from_adf():
    adf = {"filename": "p.json", "content": json.dumps({"name": "p", "properties": {"activities": []}})}
    pbi = {"filename": "m.json", "content": json.dumps(MODEL)}
    assert not PbiParser().can_parse(adf) and AdfParser().can_parse(adf)
    assert PbiParser().can_parse(pbi) and not AdfParser().can_parse(pbi)
    assert isinstance(find_parser(pbi), PbiParser)


def test_no_edges_falls_back_to_llm_failure_is_empty():
    from unittest.mock import patch
    empty = {"model": {"tables": [{"name": "T", "partitions": [{"source": {"type": "calculated"}}]}]},
             "compatibilityLevel": 1}
    with patch("src.parsers.pbi_parser.create_chat_model", side_effect=RuntimeError("no llm")):
        frag = _parse(empty)
    assert frag.edges == []
    assert frag.raw_metadata["usage_event"]["outcome"] == "failed"
