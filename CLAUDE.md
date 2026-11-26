# Data Lineage Stitching Agent

**Organisation:** Capgemini — Insights & Data  
**Programme Mission:** Create accurate, complete, and catalog-ready data lineage across systems using an AI agent supported by human expertise.  
**Key Stakeholders:** Ralf Teschner, Greg Solomon

---

## What This Project Is

A **human-in-the-loop AI agent** that extracts, stitches, and publishes cross-system data lineage for the Azure → Spark → Databricks → BI stack. It parses SQL scripts, Databricks notebooks, Delta Live Tables pipelines, and Azure Data Factory JSON definitions, stitches the fragments into a unified lineage graph, detects gaps, emails SMEs for input, scores confidence, generates diagrams, and publishes to Alation or Collibra.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph (stateful, interrupt/resume for SME wait) |
| LLM | Azure OpenAI GPT-4o (via LangChain) |
| SQL parsing | sqlglot (primary), LLM fallback |
| Notebook/DLT parsing | nbformat + regex / Python ast module |
| ADF parsing | JSON traversal |
| Graph operations | networkx |
| API | FastAPI + uvicorn |
| UI | Streamlit |
| Email | Azure Communication Services |
| Catalog | Alation REST API v1 / Collibra REST API v2 |
| Checkpointing | LangGraph MemorySaver (swap for Cosmos DB in prod) |
| Runtime | Python 3.12, Azure Container Apps |

---

## Repository Layout

```
src/
├── agents/
│   ├── lineage_agent.py    — LangGraph graph: all 11 nodes, edges, routing
│   └── state.py            — LineageState TypedDict (shared across all nodes)
├── parsers/
│   ├── base_parser.py      — BaseParser abstract interface
│   ├── sql_parser.py       — sqlglot AST → LineageFragment + LLM fallback
│   ├── notebook_parser.py  — .py: AST dataflow (pyspark_ast) → regex → LLM; .ipynb: nbformat + regex → LLM
│   ├── pyspark_ast.py      — Abstract evaluator: f-strings/widgets → {placeholder} templates, helper-fn inlining, multi-parent joins, column-level lineage (select/withColumn/rename/USING-join keys → `ColumnMapping`s)
│   ├── dlt_parser.py       — Python ast (@dlt.table) + sqlglot (LIVE TABLE) + LLM fallback
│   ├── registry.py         — PARSERS list + find_parser(artifact), shared by the agent and the SME reply path
│   ├── pbi_parser.py       — Power BI model JSON: sources (M, NativeQuery SQL, DirectQuery, ADLS, Databricks 3-part names), derived tables, measures (DAX), reports, relationships (`edge.kind="relationship"`); LLM fallback
│   ├── control_table_parser.py — ETL control-table CSV (`source_system`, `is_active`, `country_code`…) → feed-status claims (no edges of its own)
│   ├── text_doc_parser.py  — .txt/.md/.docx/.pdf/.xlsx: feed-status tables read deterministically; prose relationships via LLM (AI-inferred, 0.60)
│   ├── feed_status.py      — `classify_status` (live/inactive, negation-first) and feed-table row reader shared by both parsers
│   ├── uc_catalog_parser.py — Unity Catalog export → table inventory nodes (no edges) for template resolution
│   └── adf_parser.py       — ADF pipeline/dataset JSON traversal + LLM fallback; ADF = orchestrator (edge.orchestrated_by)
├── graph/
│   ├── models.py           — Pydantic models: LineageNode, LineageEdge, LineageFragment, LineageGraph, Gap
│   ├── paths.py            — ADLS location keys (abfss URL ≡ ADF fileSystem/folderPath), partition stripping
│   ├── stitcher.py         — Merge by full_path + ADLS location, template expansion, ADF orchestration tagging, boundary annotation
│   ├── stewardship.py      — External producer nodes (ext://), declared-producer parsing, stewardship_required(graph)
│   └── gap_detector.py     — 11 gap types: missing_source/target, unknown_system, unresolved_dataset_ref, low_confidence_edge, contradictory_paths, conflicting_producers, conflicting_feed_status, stewardship_required, opaque_transformation, isolated_subgraph
├── sme/
│   ├── question_generator.py  — Template per gap type + parallel LLM enrichment
│   ├── artifact_replies.py    — Classify reply uploads: scripts/notebooks/ADF-PBI JSON are artifacts (parsed, never executed); 5 MB cap
│   ├── email_handler.py       — ACS grouped send, [REF:gap-id] reply parsing
│   └── response_processor.py — LLM structured extraction + per-gap-type graph update
├── scoring/
│   └── confidence.py       — Multi-signal scoring: evidence type + cross-system penalty + ADF/unknown penalties; graph_confidence_summary()
├── visualization/
│   └── diagram_generator.py — Mermaid (subgraphs, classDef, linkStyle) + Graphviz DOT (clusters, colours) + HTML summary
├── catalog/
│   └── publisher.py        — AlationPublisher (Integration API v1), CollibraPublisher (REST API v2), DryRunPublisher, PublishResult
├── auth.py                 — Role ranks, session tokens (issue_token/verify_token), role_can_review/publish
├── api/
│   ├── main.py             — FastAPI: 14 routes, async agent calls, email webhook
│   └── models.py           — Pydantic request/response models
└── ui/
    ├── app.py              — Streamlit 8-page app (Dashboard → Publish)
    ├── api_client.py       — Typed requests wrapper for all FastAPI endpoints
    └── components.py       — Mermaid renderer, status badges, workflow timeline, legend
config/
└── settings.py             — Pydantic Settings (all env vars)
tests/                      — 517 tests, all passing
```

---

## Running the Project

### 1. Environment

```bash
cp .env.example .env
# Fill in Azure OpenAI, ACS email, Alation/Collibra credentials
```

### 2. Install dependencies

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

### 3. Start the API

```bash
uvicorn src.api.main:app --reload --port 8000
```

### 4. Start the UI

```bash
streamlit run src/ui/app.py
# Or: API_BASE_URL=http://localhost:8000 streamlit run src/ui/app.py
```

### 5. Run tests

```bash
pytest tests/ -q
```

---

## Agent Workflow

```
ingest_artifacts → parse_artifacts → stitch_graph → detect_gaps
                                                          ↓
                                        [gaps?] ──yes──→ generate_sme_questions
                                                              → send_emails
                                                              → ⏸ INTERRUPT
                                                          ↑       (wait for SME)
                                        POST /runs/{id}/responses resumes here
                                                              → process_responses
                                                              → stitch_graph (loop)
                                        [no gaps / max iterations reached]
                                                          ↓
                                          score_and_finalize → generate_visuals
                                                                → publish_to_catalog
```

After `process_responses` a `merge_response_artifacts` node parses any artifacts SMEs sent as replies (`.sql/.py/.ipynb`, ADF/PBI/UC `.json` via `POST /runs/{id}/responses/files`), folds them into the graph with `merge_fragments_into_graph` (no full re-stitch, so SME edges survive), and `detect_gaps` re-runs: a gap closes only when the new lineage covers it. Optional `gap_ids` form field / `# REF: <gap-id>` header is audit-only; a named gap that survives gets a `follow_up` note on its question.

The agent pauses at `await_sme_responses` (LangGraph `interrupt`). The FastAPI `POST /runs/{id}/responses` endpoint or the email webhook resumes it with `Command(resume=responses)`.

---

## Key Design Decisions

### Parsers
- **sqlglot over regex for SQL** — handles dialect variants (Spark SQL, T-SQL) and multi-statement files reliably.
- **Python `ast` over regex for DLT** — correctly handles multi-line function bodies and complex decorator arguments.
- **`adf://` namespace** — ADF pipeline parsers use `adf://DatasetName` as node identifiers; dataset JSON parsers emit the same identifier, so the stitcher connects them automatically via `full_path` deduplication even though files are uploaded separately.
- **ADF is an orchestrator, not a data system** — no node is typed `adf`. Dataset refs take the store type (ADLS/SQL/…) from the dataset JSON or Copy source/sink settings; Copy edges and the edges of notebooks run by `DatabricksNotebook` activities carry `orchestrated_by="adf:<pipeline>/<activity>"` (matched via the `# Notebook path:` header or filename). Lookup activities are control metadata, not lineage.
- **Templated names** — dynamic names become `{placeholder}` templates (`pos_{country:lower}_transactions`); the stitcher expands them against concrete nodes (typically from UC exports), carrying bindings across the edge (`raw/pos/NL → bronze.pos_nl_transactions`). Expanded edges are tagged `pattern match` and score as medium (0.70).
- **Conflicting producers** — edges record `produced_by` (artifact names). When 2+ notebook/DLT/SQL artifacts write the same target, the stitcher stores a `ProducerConflict` on the graph with per-claim evidence (ADF orchestration, UC `last_write.notebook_path`, inputs only one version reads). `detect_gaps` raises `conflicting_producers`; edges into the target take a −0.20 penalty and show `⚡ conflict`. The SME reply is matched deterministically (filename / notebook path / unique token like `v2`, negation-aware, `both` keeps all); edges only the stale version claims are removed. The agent never picks a winner itself.
- **Feed-status conflicts** — a control table (`.csv`) and documents (runbook `.docx` etc.) each state whether a feed is live. Each statement becomes a `StatusClaim` on the `source system → landing path` edge (`POS-Retail-AT → raw/pos/AT`); the landing node is built from the ADLS landing template the ADF/notebook parsers exposed (`graph.feed_landing_templates`, `country`≡`country_code`). Disagreeing claims raise `conflicting_feed_status`, add the −0.20 contested penalty and show `⚡ conflict`. The SME reply is matched deterministically (names a source by filename or kind — "control table", "runbook" — or states `live` / `not live`, `both` keeps both); an unclear reply leaves it open, and a later source that contradicts the recorded answer re-opens it. The agent never picks a winner. Docs reach the agent via New Run (text extracted at upload, 5 MB cap) or as SME replies (a feed table in a reply is additionally read as an artifact).
- **External producers & stewardship** — `SystemType.EXTERNAL` marks producers outside the platform. Declared via ADF dataset annotation `declared_producer:<who>`, UC `table_properties.declared_producer`, a UC comment that explicitly says "external", or a UC comment naming a producer ("Maintained by Group Tax") on a table whose `last_write` has no job_id/notebook_path (written outside Databricks). A "Maintained by X" table last written by a Databricks job is *not* declared — its producer is a platform artifact not yet uploaded (e.g. store_id_xref, G5). Declared edges score 0.80 base (medium). Copy sources with non-Azure store settings (SFTP/FTP/HTTP) are EXTERNAL. ADLS nodes with no incoming lineage raise `stewardship_required`, with a suggested steward from "…by <Team>" in the node's or downstream table's description, else the owner annotation; catalog payloads carry `stewardship_status` (`required` / `declared_external` / `attested`). An SME attestation adds a CONFIRMED external → landing edge; "don't know" leaves it open.
- **LLM as fallback, not primary** — every parser tries a deterministic path first; LLM activates only when that fails or yields no edges.

### Stitcher
- **Column lineage** — `pyspark_ast` tracks, per DataFrame, which source columns each derived column reads (`DF.cols`, `Origin`); columns read from several unselected tables are *ambiguous* (0.75) and columns downstream of an unseen helper are *unverified* (0.40). `_verify_column_mappings` (stitcher) confirms them against the source node's Unity Catalog `columns` (→ 0.90) or drops them when the table lacks the column; tables with no known schema keep them as parsed. A re-read with a supplied helper module replaces the guesses.
- **Opaque helpers** — a call to a function imported from a module that was never uploaded (`from fin_utils.vat import strip_vat`) is recorded on the edge as `opaque_calls` (platform/stdlib imports and `display`/`print` are ignored). `detect_gaps` raises one `opaque_transformation` gap per target, and edges with unexplained helpers take a −0.10 penalty. It closes when the SME uploads the helper module (a `.py` with functions and no writes: stored in `graph.helper_modules`, then every uploaded script that calls it is re-evaluated with the helper inlined, so its hidden `spark.table(...)` reads become real sources) or replies with the table names (`opaque_resolved`).
- **Relationship edges** — `LineageEdge.kind` is `data_flow` (default) or `relationship` (Power BI table joins). Relationships are drawn dashed with no arrowhead and excluded from `to_networkx`, gap detection, confidence scoring and catalog payloads (`graph.data_flow_edges()`), so they can never form a lineage cycle. BI nodes named only by an SME ("Net Sales") merge into the unique `pbi://` node of the same name.
- **Two-pass merge**: Pass 1 builds the canonical `full_path → node_id` registry and merges metadata (UNKNOWN system is upgraded when a richer fragment arrives). Pass 2 remaps edge endpoints and deduplicates by `(source_id, target_id)` — the higher-confidence edge wins.
- **Dangling edge removal**: edges whose endpoints aren't in the node registry are silently dropped rather than crashing at graph traversal time.

### Confidence scoring
Scores are assigned at finalization (not at parse time) so they reflect the full graph context:
- Base from evidence string: `sqlglot/ast` → 0.90, `regex/adf` → 0.85, `llm` → 0.60
- Penalties: cross-system boundary (−0.05), `adf://` placeholder (−0.15), UNKNOWN system (−0.10)
- SME-confirmed edges are locked at 0.95 (`ConfidenceLevel.CONFIRMED`), no penalties applied.

### SME email flow
- Questions are generated from **per-gap-type templates** (fast, no LLM cost); LLM enriches wording in parallel via `ThreadPoolExecutor`.
- Emails are **grouped by SME** — one email per person, not one per gap.
- Replies are parsed via **`[REF:gap-uuid]: answer` regex** — deterministic, no LLM needed for matching.
- Structured answer extraction (LLM) and graph update are in `response_processor.py`, with a handler per gap type.

### Approval hierarchy & publish gate
Roles rank Analyst 1 < SME 2 < Domain Steward 3 < Data Owner 4 (`src/auth.py`, users from `LINEAGE_USERS_JSON`). Every role may make an initial decision on an edge; an equal or higher rank may override the previous reviewer, a lower rank may not (403). Nothing is final or published until the Data Owner approves. Four rules implement this:

1. **Per-edge publish gate** — `POST /runs/{id}/publish` no longer all-or-nothing. It publishes only edges with `review_status == "approved"` whose reviewer is a Data Owner (`is_publishable` / `publishable_edges` in `catalog/publisher.py`); Alation, Collibra and dry-run payloads (and `edges_published` / `edge_count`) all use the same filter, so pending and rejected edges are never serialised. Skipped edges come back in `PublishResponse.edges_not_published` (`edge_id`, `source`, `target`, `review_status`, `reason`). 403 only when no edge is Data Owner-approved. `/publish-preview` shows the same filtered payload. After the Data Owner approves or rejects, the edge is read-only for everyone (including the Data Owner); a Data Owner rejection never blocks publishing the other edges.
2. **Stewardship flag** — the review endpoint takes a third decision, `flag_stewardship` (Data Steward and Data Owner only; lower roles get 403). It sets `LineageEdge.stewardship_flag`, leaves the edge `pending` (a flag is not an approval) and survives the later Data Owner decision. Published edges carry `stewardship_status: "required"` (Alation item / Collibra relation). Shown in the UI as an info banner and a "Stewardship required" button.
3. **Verified identity** — `/auth/login` returns an HMAC-signed bearer token (8 h TTL, signed with `AUTH_SECRET`, falling back to a hash of `LINEAGE_USERS_JSON`; set `AUTH_SECRET` in production). `review` and `publish` require `Authorization: Bearer <token>` (401 otherwise) and take the reviewer and role from the token, re-read from config on every call. `reviewer` / `role` in the review body are now optional and must match the token if sent (403 otherwise). Publishing requires the Data Owner role (403 for others). The Streamlit client stores the token at login and sends it automatically.
4. **Confidence only locks on Data Owner approval** — only a Data Owner approval sets `sme_approved_by`, confidence 0.95 and `CONFIRMED`. Analyst/SME/Steward approvals record the decision (`reviewed_by`, `review_status`) but leave the score unchanged, so a non-final approval no longer looks confirmed. (SME email replies still confirm edges through `response_processor`; that is separate from the review hierarchy and does not set `review_status`.)

### Catalog publishing
- `DryRunPublisher` serialises to the target format without HTTP calls — used as default and for preview.
- Collibra asset `external_id` is a **deterministic `uuid5`** from `node.full_path` — repeat runs update rather than duplicate assets.
- `validate_config()` on each publisher exposes missing env vars before a run starts.

---

## API Routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + catalog credential readiness |
| POST | `/runs` | Upload artifacts, start run |
| GET | `/runs` | List runs |
| GET | `/runs/{id}` | Run summary |
| GET | `/runs/{id}/lineage` | Full graph (nodes + edges) |
| GET | `/runs/{id}/gaps` | Gap list (filterable) |
| GET | `/runs/{id}/questions` | SME questions (filterable) |
| POST | `/runs/{id}/responses` | Submit SME replies, resume run |
| POST | `/webhooks/email-reply` | Inbound email webhook (ACS/SendGrid) |
| GET | `/runs/{id}/visuals` | Mermaid + Graphviz + HTML |
| GET | `/runs/{id}/confidence` | Confidence statistics |
| GET | `/runs/{id}/audit` | Audit trail |
| GET | `/runs/{id}/publish-preview` | Dry-run payload preview |
| POST | `/auth/login` | Returns `{username, role, token}` |
| POST | `/runs/{id}/lineage/edges/{edge_id}/review` | Approve / reject / `flag_stewardship` (bearer token) |
| POST | `/runs/{id}/publish` | Publish Data Owner-approved edges (Data Owner token); response lists `edges_not_published` |

---

## Adding a New Parser

1. Create `src/parsers/my_parser.py` implementing `BaseParser`:
   ```python
   class MyParser(BaseParser):
       def can_parse(self, artifact: dict) -> bool: ...
       def parse(self, artifact: dict) -> LineageFragment: ...
   ```
2. Register it in `_PARSERS` in `src/agents/lineage_agent.py`.
3. Add tests in `tests/test_my_parser.py`.

The parser should use `_get_or_create_node`, `_infer_system`, and `_normalise_llm_node` from `src/parsers/sql_parser.py` to keep node construction consistent.

---

## Connecting Real Catalog APIs

Set the relevant env vars in `.env`:

**Alation:**
```
ALATION_BASE_URL=https://your-org.alationcloud.com
ALATION_API_TOKEN=your-token
```

**Collibra:**
```
COLLIBRA_BASE_URL=https://your-org.collibra.com
COLLIBRA_USERNAME=your-username
COLLIBRA_PASSWORD=your-password
COLLIBRA_DOMAIN_ID=your-domain-uuid
COLLIBRA_LINEAGE_TYPE_ID=00000000-0000-0000-0000-000000003115
```

Verify with `GET /health` — `catalog_config.alation_ready` and `catalog_config.collibra_ready` will be `true` once credentials are present.
