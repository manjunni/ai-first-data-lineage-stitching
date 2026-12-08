# Trust controls — Data Lineage Stitching Agent

Controls are part of the agent's design, not added afterwards. Each row says what the
control is, where it lives, and how to show it. The **Audit Trail** page opens with a
live *Governance evidence* panel (`GET /runs/{id}/governance`) that reports these
controls for the selected run.

| Lifecycle | Control | Boundary it enforces | Where |
|---|---|---|---|
| **Design** | Human-in-the-loop pause | The agent cannot resolve gaps alone; the run stops at `await_sme_responses` until an SME replies | `src/agents/lineage_agent.py` |
| Design | Approval hierarchy | Analyst < SME < Domain Steward < Data Owner; a lower rank cannot override a higher one (403) | `src/auth.py`, `/review` |
| Design | Publish gate | Only edges approved by a Data Owner reach the catalog; pending and rejected edges are never serialised and are listed in `edges_not_published` | `src/catalog/publisher.py` |
| Design | No guessing | Conflicting producers, external sources and opaque helpers are escalated as gaps; the agent never picks a winner | `src/graph/gap_detector.py`, `stewardship.py` |
| Design | Conflicting evidence is escalated | A runbook and a control table that disagree on whether a feed is live raise `conflicting_feed_status`; only an SME reply settles it, and the agent never picks a side | `src/graph/stitcher.py`, `gap_detector.py` |
| Design | Confidence only locks on Data Owner approval | An AI score cannot look "confirmed" without a final human decision | `src/scoring/confidence.py` |
| **Build** | Deterministic first, LLM as fallback | sqlglot / Python `ast` / JSON traversal run first; the LLM only fills gaps | `src/parsers/*` |
| Build | Documents are AI-inferred, capped and never executed | Prose from `.docx/.pdf/.txt` is extracted at upload (5 MB cap) and only the LLM-extracted edges score 0.60; feed-status tables are read deterministically | `src/parsers/text_doc_parser.py` |
| Build | Artifacts are parsed, never executed | Uploaded scripts and notebooks cannot run code; 5 MB cap on SME reply artifacts | `src/sme/artifact_replies.py` |
| Build | Deterministic reply matching | `[REF:gap-id]` regex, not an LLM, decides which gap a reply answers | `src/sme/email_handler.py` |
| Build | Test coverage | Permission rules, gate and scoring are covered by the test suite | `tests/` |
| **Run** | Verified identity | HMAC-signed bearer token (8 h); role re-read from config on every call | `/auth/login`, `src/auth.py` |
| Run | Dry-run by default | Nothing is sent to Alation/Collibra unless a real catalog is selected | `DryRunPublisher` |
| Run | Bounded autonomy | `max_sme_iterations` caps the SME loop; interpreter depth and loop limits | `config/settings.py`, `pyspark_ast.py` |
| Run | Audit trail | Every step, SME reply, review decision and LLM call (model, tokens, fallback, error) is recorded | `/runs/{id}/audit`, `src/llm_usage.py` |
| Run | Governance evidence | AI vs deterministic vs human-confirmed edges, LLM calls and fallbacks, human decisions by role, publish-gate outcome | `src/governance.py` |

## Known limits (production roadmap)
- `POST /runs` is not authenticated and has no upload size cap (only SME reply artifacts do).
- No switch to disable the LLM entirely; the deterministic path is the default only when it succeeds.
- No PII redaction or prompt-injection filtering before artifacts reach the LLM.
- Audit trail and checkpoints use in-memory `MemorySaver`; production should use a persistent store (Cosmos DB).
- Audit entries for publish do not yet record the acting user.
