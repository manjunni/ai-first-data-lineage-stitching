"""Column-level lineage from PySpark notebooks (select / withColumn / joins / helpers)."""
from src.agents.lineage_agent import merge_response_artifacts_node
from src.graph.gap_detector import detect_gaps
from src.graph.stitcher import stitch_fragments
from src.parsers.notebook_parser import NotebookParser
from src.parsers.pyspark_ast import evaluate_python, extract_helpers
from src.parsers.uc_catalog_parser import UcCatalogParser

NB = '''
from pyspark.sql import functions as F
from fin_utils.vat import strip_vat

pos = spark.table("c.bronze.pos")
art = spark.table("c.bronze.articles").select("article_nr", F.col("ean").alias("article_ean"))
xref = spark.table("c.bronze.xref").select("country_code", F.col("sap_store_nr").alias("store_key"))
lines = (pos.withColumn("sales_date", F.to_date("sold_at"))
            .join(art, pos.article_ean == art.article_ean, "left")
            .join(xref, ["country_code"], "left")
            .withColumn("line_id", F.concat_ws("-", "country_code", "txn_id")))
lines = strip_vat(lines, gross_col="gross")
(lines.select("line_id", "store_key", "article_nr", "sales_date", "gross", "vat_amount")
      .write.saveAsTable("c.silver.sales_line"))
'''
VAT = '''
def strip_vat(df, gross_col):
    rates = df.sparkSession.table("c.ref.vat_rate").select("country_code", "rate")
    return (df.join(rates, ["country_code"], "left")
              .withColumn("vat_amount", F.col(gross_col) - F.col(gross_col) / (1 + F.col("rate"))))
'''
UC = {"export": {"catalog": "c", "schema": "bronze"}, "tables": [
    {"name": "pos", "full_name": "c.bronze.pos", "columns": [
        {"name": n} for n in ("txn_id", "sold_at", "gross", "country_code", "article_ean")]},
    {"name": "articles", "full_name": "c.bronze.articles", "columns": [{"name": "article_nr"}, {"name": "ean"}]},
]}


def _maps(g, src, tgt="sales_line"):
    [e] = [e for e in g.edges if g.nodes[e.source_id].name == src and g.nodes[e.target_id].name == tgt]
    return {(m.source_column, m.target_column): m for m in e.column_mappings}


def _graph(with_uc=False):
    import json
    frags = [NotebookParser().parse({"filename": "silver.py", "content": NB})]
    if with_uc:
        frags.insert(0, UcCatalogParser().parse({"filename": "uc.json", "content": json.dumps(UC)}))
    return stitch_fragments(frags)


def test_exact_columns_map_through_select_alias_and_with_column():
    g = _graph()
    assert ("sap_store_nr", "store_key") in _maps(g, "xref")
    assert ("article_nr", "article_nr") in _maps(g, "articles")
    m = _maps(g, "pos")
    assert m[("sold_at", "sales_date")].transformation == "F.to_date('sold_at')"
    assert {("country_code", "line_id"), ("txn_id", "line_id")} <= set(m)
    assert m[("txn_id", "line_id")].transformation.startswith("F.concat_ws(")


def test_using_join_key_comes_from_left_side():
    # country_code is the join key: it must not be attributed to xref
    assert ("country_code", "line_id") not in _maps(_graph(), "xref")


def test_helper_columns_are_unverified_until_the_schema_or_helper_is_known():
    m = _maps(_graph(), "pos")
    assert m[("vat_amount", "vat_amount")].confidence <= 0.5  # may be produced by the unseen helper


def test_uc_schema_drops_helper_made_columns_and_confirms_real_ones():
    m = _maps(_graph(with_uc=True), "pos")
    assert ("vat_amount", "vat_amount") not in m
    assert m[("gross", "gross")].confidence >= 0.9


def test_helper_module_adds_reference_table_column_mappings():
    helpers = extract_helpers(VAT)
    [w] = evaluate_python(NB, helpers).writes
    frag = NotebookParser().parse({"filename": "silver.py", "content": NB})
    state = {"lineage_graph": stitch_fragments([frag]), "gaps": [], "fragments": [], "sme_questions": [],
             "artifacts": [{"filename": "silver.py", "content": NB}],
             "sme_responses": [{"gap_id": None, "sme_email": "s@x", "artifact_name": "vat.py",
                                "artifact": {"filename": "vat.py", "content": VAT}}]}
    g = merge_response_artifacts_node(state)["lineage_graph"]
    assert ("rate", "vat_amount") in _maps(g, "vat_rate")
    assert ("gross", "vat_amount") in _maps(g, "pos")
    assert _maps(g, "pos")[("gross", "vat_amount")].transformation == (
        "F.col('gross') - F.col('gross') / (1 + F.col('rate'))")


def test_helper_reread_replaces_unverified_guesses():
    frag = NotebookParser().parse({"filename": "silver.py", "content": NB})
    state = {"lineage_graph": stitch_fragments([frag]), "gaps": [], "fragments": [], "sme_questions": [],
             "artifacts": [{"filename": "silver.py", "content": NB}],
             "sme_responses": [{"gap_id": None, "sme_email": "s@x", "artifact_name": "vat.py",
                                "artifact": {"filename": "vat.py", "content": VAT}}]}
    g = merge_response_artifacts_node(state)["lineage_graph"]
    assert all("unverified" not in (m.evidence or "") for e in g.edges for m in e.column_mappings)
