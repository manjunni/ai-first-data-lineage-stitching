"""Imported helper functions the parser cannot see into raise an SME question."""
from src.agents.lineage_agent import merge_response_artifacts_node
from src.graph.gap_detector import detect_gaps
from src.graph.stitcher import stitch_fragments
from src.parsers.notebook_parser import NotebookParser
from src.parsers.pyspark_ast import evaluate_python, extract_helpers
from src.sme.question_generator import generate_questions
from src.sme.response_processor import apply_responses_to_graph

NOTEBOOK = '''
from pyspark.sql import functions as F
from fin_utils.vat import strip_vat
from fin_utils.currency import to_eur

gross = spark.table("cat.bronze.sales")
lines = strip_vat(gross, gross_col="amt")
lines = to_eur(lines, amount_col="net")
display(lines)
print(len(lines.columns))
lines.write.saveAsTable("cat.silver.sales_line")
'''
VAT = '''
def strip_vat(df, gross_col):
    rates = df.sparkSession.table("cat.ref.vat_rate")
    return df.join(rates, "country_code", "left")
'''
FX = '''
def to_eur(df, amount_col):
    fx = df.sparkSession.table("cat.ref.fx_rate_daily")
    return df.join(fx, "currency", "left")
'''


def _graph():
    frag = NotebookParser().parse({"filename": "silver_sales.py", "content": NOTEBOOK})
    return stitch_fragments([frag])


def _opaque_gaps(graph):
    return [g for g in detect_gaps(graph) if g.gap_type == "opaque_transformation"]


def test_unseen_imported_helpers_are_opaque_but_platform_calls_are_not():
    [w] = evaluate_python(NOTEBOOK).writes
    assert w.df.opaque == ["fin_utils.vat.strip_vat", "fin_utils.currency.to_eur"]  # not display/print/len


def test_one_gap_per_target_names_both_helpers():
    gaps = _opaque_gaps(_graph())
    assert len(gaps) == 1
    assert "strip_vat" in gaps[0].description and "to_eur" in gaps[0].description


def test_question_is_generated_with_helper_names():
    g = _graph()
    [gap] = _opaque_gaps(g)
    qs = generate_questions([gap], g, enrich_with_llm=False)
    assert "strip_vat" in qs[0]["question"] and "sales_line" in qs[0]["question"]


def test_helper_module_inlines_and_adds_hidden_inputs():
    helpers = {**extract_helpers(VAT), **extract_helpers(FX)}
    [w] = evaluate_python(NOTEBOOK, helpers).writes
    assert "cat.ref.vat_rate" in w.df.sources and "cat.ref.fx_rate_daily" in w.df.sources
    assert w.df.opaque == []


def test_uploading_helper_modules_closes_gap():
    g = _graph()
    [gap] = _opaque_gaps(g)
    state = {
        "lineage_graph": g, "gaps": [gap], "fragments": [], "sme_questions": [],
        "artifacts": [{"filename": "silver_sales.py", "content": NOTEBOOK}],
        "sme_responses": [
            {"gap_id": gap.id, "sme_email": "s@x.com", "artifact_name": n,
             "artifact": {"filename": n, "content": c}} for n, c in (("vat.py", VAT), ("currency.py", FX))
        ],
    }
    merged = merge_response_artifacts_node(state)["lineage_graph"]
    assert _opaque_gaps(merged) == []
    paths = {n.full_path for n in merged.nodes.values()}
    assert {"cat.ref.vat_rate", "cat.ref.fx_rate_daily"} <= paths


def test_one_helper_module_leaves_the_other_open():
    g = _graph()
    [gap] = _opaque_gaps(g)
    state = {
        "lineage_graph": g, "gaps": [gap], "fragments": [], "sme_questions": [],
        "artifacts": [{"filename": "silver_sales.py", "content": NOTEBOOK}],
        "sme_responses": [{"gap_id": gap.id, "sme_email": "s@x.com", "artifact_name": "vat.py",
                           "artifact": {"filename": "vat.py", "content": VAT}}],
    }
    merged = merge_response_artifacts_node(state)["lineage_graph"]
    [still] = _opaque_gaps(merged)
    assert "to_eur" in still.description and "strip_vat" not in still.description


def _answer(graph, gap, text):
    apply_responses_to_graph(
        [{"gap_id": gap.id, "sme_email": "s@x.com", "raw_answer": text}], [gap], graph)


def test_typed_answer_names_inputs_and_resolves():
    g = _graph()
    [gap] = _opaque_gaps(g)
    _answer(g, gap, "strip_vat reads cat.ref.vat_rate; to_eur reads cat.ref.fx_rate_daily")
    assert _opaque_gaps(g) == []
    assert {"cat.ref.vat_rate", "cat.ref.fx_rate_daily"} <= {n.full_path for n in g.nodes.values()}


def test_no_extra_inputs_answer_resolves_without_new_edges():
    g = _graph()
    [gap] = _opaque_gaps(g)
    edges = len(g.edges)
    _answer(g, gap, "Both are pure column logic, no additional inputs.")
    assert _opaque_gaps(g) == [] and len(g.edges) == edges


def test_unhelpful_answer_keeps_gap_open():
    g = _graph()
    [gap] = _opaque_gaps(g)
    _answer(g, gap, "not sure, ask finance")
    assert len(_opaque_gaps(g)) == 1
