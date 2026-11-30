# Project Status Report — Lawyer Buddy MVP (code name in repo: "Tor Lawyer")

Generated 2026-11-30 by a read-only inspection of `C:\Projects\law`. Every statement below comes from the code or a command run during this inspection unless it is marked **UNVERIFIED**. No project file other than this report was created or changed.

---

## 1. Git and environment

**Branch.** `git branch --show-current` returned `main`.

**Working tree.** `git status --short` returned nothing. The tree is clean: 0 modified and 0 untracked files. Ignored files that exist locally include `.env`, `.venv/`, `data/legal_sources/` and `data/legal_index/`.

**`git log --oneline -15`:**
```
ca73199 Keep my version over origin/main
a8fcb24 My local changes
29b3fdc admin law successful
df5158f Merge pull request #2 from niRoooooooooo/naima-develop
6a6d8fa Merge pull request #1 from niRoooooooooo/main
6b710a0 agent 2 ready
9405842 agent 2 initiat
1625d46 bugfix
7ac280c chill
7d74dd9 ready for p2
d4d7131 check ready
bce3578 check ready
1c82ccb Naima Added first line
07ab3e7 added admin section and legal source
804abc4 Add local Qwen connection test script
```

**Recent commit history:**
- `a8fcb24` committed the L1 → pre-Agent 2 work (29 files, +7645 lines).
- `ca73199` is a merge with `29b3fdc`. `git diff a8fcb24 ca73199` is empty, so the merge kept the local version exactly.

**Uncommitted files by folder:** none.

**Runtime versions:**

| Item | Version |
|---|---|
| Python (.venv) | 3.14.4 |
| fastapi | 0.165.0 |
| starlette | 1.10.0 |
| pydantic / pydantic_core | 2.14.3 / 2.50.4 |
| uvicorn | 0.54.0 |
| ollama (Python client) | 0.6.3 |
| pypdf | 7.1.1 |
| python-docx | 1.2.0 |
| Jinja2 | 3.1.6 |
| httpx | 0.28.1 |
| pytest | 9.2.0 |
| BM25 library | **none**. BM25 is hand-written in `app/services/evidence_retrieval.py` (`bm25()` inside `_retrieve`). `rank-bm25` is not installed or required. |
| Node / npm | v24.15.0 / 11.14.1 are installed on the machine, but the repo has no `package.json` and no JS build. |

**Ollama models referenced in code or config:**
- `qwen3:4b-instruct` is the default in `app/services/llm_client.py:29` and `scripts/test_qwen.py:10`, and is the value of `.env` `OLLAMA_MODEL`.
- `.env` and `.env.example` also define `OLLAMA_FAST_MODEL=qwen3:4b-instruct` and `OLLAMA_REASONING_MODEL=qwen3.5:9b`. **Neither variable is read anywhere in the code**; `git grep` finds no use.
- Query preparation reads `TOR_LAW_QUERY_MODEL`, falling back to `OLLAMA_MODEL`. This variable is not in `.env.example`.

**Ollama models installed (`ollama list`):** `qwen3.5:9b` (6.6 GB), `qwen3:4b-instruct` (2.5 GB), `qwen3:4b` (2.5 GB).

---

## 2. Work tree

The tree below excludes `.git`, `.venv`, `__pycache__` and `.pytest_cache`.

```
.env                (untracked, git-ignored; contains the admin key — not printed)
.env.example
.gitignore
README.md           (UTF-16 encoded; content: "# law less Niro")
requirements.txt    (UTF-16 encoded; 28 pinned packages)
requirements-dev.txt
app/
  __init__.py
  config.py  main.py  security.py
  agents/     __init__.py  intake.py  legal_analysis.py (empty)  verifier.py (empty)
  routes/     __init__.py  auth.py  documents.py  intake.py  legal_analysis.py
              legal_sources.py  pages.py  reviews.py
  schemas/    __init__.py  evidence.py  intake.py  law.py (empty)  legal_source.py  review.py
  services/   __init__.py  agreement_classifier.py  ai_limits.py  clarification.py
              clause_recovery.py  clause_segmentation.py  document_parser.py
              evidence_retrieval.py  law_search.py  legal_ingestion.py
              legal_repository.py  llm_client.py  ocr.py (empty)  query_preparation.py
              report_builder.py (empty)  review_pipeline.py  storage.py (empty)
  static/css/ legal_analysis.css  style.css
  static/js/  legal_analysis.js
  templates/  admin_laws.html  admin_login.html  base.html  dashboard.html (empty)
              index.html  intake_result.html  login.html (empty)  result.html  review.html
              legal_analysis/results.html
              legal_analysis/components/ clause_findings.html  legal_evidence.html
                 recommendations.html  risk_overview.html  summary.html
                 verification_status.html
data/
  clause_checklists.json (empty)   laws_seed.json (empty)
  legal_index/     6 document folders, each: current.json v1.json v2.json   (18 files)
  legal_sources/
    demo/          demo_rent_law.docx (loose file, NOT indexed) + 6 folders, each v1/ with 1 file
    bangladesh/    6 folders, each v2/ with 1 file
    foreign/       empty
db/        schema.sql (empty)  policies.sql (empty)
scripts/   run_server.py  seed_laws.py (empty)  test_qwen.py
tests/     conftest.py  pdf_fixtures.py  retrieval_benchmark.py  test_*.py (17 files)
  fixtures/  8 agreement / legal fixtures (.txt, .json)
  helpers/   (empty folder)
```

There is no design reference folder in the repository. **UNVERIFIED** whether one exists elsewhere; none was found under `C:\Projects\law`.

**Outside the repository:**
- A backup of the legal repository taken before the pre-Agent 2 changes: `C:\Projects\law_backups\legal_repository_pre_agent2_20261130\`.
- The plan document: `C:\Users\User\Downloads\lawyer_buddy_system_overview_and_agent2_plan.md`.

---

## 3. File-by-file details

Status values: complete / partial / stub / mock / unused / unclear. "Lines" means `wc -l`.

### Backend

| Path | Lines | Purpose | Key classes / functions | Status |
|---|---|---|---|---|
| app/main.py | 107 | App factory: settings, middleware, limiters, routers | `create_app`, module `app` | complete |
| app/config.py | 177 | Loads `.env` by explicit path; Jinja templates; security settings | `SecuritySettings.from_env/validate`, `templates` | complete |
| app/security.py | 526 | Admin sessions, admin API guard, AI access restriction, CSRF header | `AccessControlMiddleware`, `AdminSessionStore`, `require_admin`, `ai_access_allowed`, `is_direct_local_request` | complete |
| app/agents/intake.py | 188 | Agent 1 orchestration around Qwen plus deterministic post-processing | `run_intake_agent`, `detect_language`, `extract_numbered_clauses` | complete |
| app/agents/legal_analysis.py | 0 | Agent 2 placeholder | — | **stub (empty)** |
| app/agents/verifier.py | 0 | Agent 3 placeholder | — | **stub (empty)** |
| app/routes/pages.py | 33 | `GET /`, `GET /review` | `home`, `review_page` | complete |
| app/routes/reviews.py | 80 | `POST /reviews/preview`: pasted-text statistics preview (no AI) | `preview_agreement` | complete (legacy preview) |
| app/routes/documents.py | 123 | `POST /documents/preview`: file text extraction preview (no AI) | `upload_document` | complete (legacy preview) |
| app/routes/intake.py | 221 | `POST /intake/analyze`: Agent 1 → recovery → query preparation → retrieval → HTML | `analyze_agreement` | complete |
| app/routes/legal_analysis.py | 507 | `GET /legal-analysis/preview`: Agent 2 results page with fictional data | `MOCK_AGREEMENT`, `MOCK_CLAUSES`, `MOCK_FINDINGS`, `build_preview_context` | **mock** |
| app/routes/auth.py | 152 | Admin login, logout and admin page (`/admin/*`) | `admin_login`, `admin_laws_page` | complete |
| app/routes/legal_sources.py | 506 | Admin legal-source API (12 endpoints) | `upload_legal_source`, `update_legal_source_metadata`, `delete_legal_source`, … | complete |
| app/schemas/intake.py | 31 | Agent 1 output | `ExtractedClause`, `IntakeResult` | complete |
| app/schemas/evidence.py | 215 | Retrieval output | `EvidenceItem`, `ClauseEvidence`, `EvidenceReport`, `QueryPreparation`, `QueryPreparationResult` | complete |
| app/schemas/legal_source.py | 121 | Legal-source metadata | `LegalSourceCreate`, `LegalSourceRecord` | complete |
| app/schemas/review.py | 75 | Agent 2 input contract | `LegalAnalysisInput`, `ClarificationItem`, `MissingInformation` | complete, **no route uses it** |
| app/schemas/law.py | 0 | — | — | **stub (empty)** |
| app/services/llm_client.py | 217 | Ollama call and JSON schema for Agent 1 | `analyze_with_qwen`, `qwen_response_schema`, `_parse_response` | complete |
| app/services/agreement_classifier.py | 112 | Deterministic type correction (e.g. vehicle rental → service) | `classify_agreement` | complete |
| app/services/clarification.py | 301 | Deterministic clarification questions | `build_questions` | complete |
| app/services/clause_segmentation.py | 620 | Deterministic clause segmentation | `segment_agreement` | complete |
| app/services/clause_recovery.py | 131 | Fills in clauses Agent 1 missed | `recover_clauses` | complete |
| app/services/document_parser.py | 191 | Agreement PDF/DOCX text extraction (20 pages, 20,000 characters max) | `extract_document_text_and_pages` | complete |
| app/services/legal_ingestion.py | 954 | Legal Act parsing into sections | `ingest_legal_document`, `split_legal_sections` | complete (known excerpt issue, §5j) |
| app/services/legal_repository.py | 924 | File/JSON legal repository: versions, archive, delete, metadata | `LegalRepository` | complete |
| app/services/evidence_retrieval.py | 1381 | BM25 retrieval, provenance, duplicates and conflicts | `retrieve_clause_evidence`, `retrieve_additional_evidence`, `count_eligible_sources`, `act_identity` | complete |
| app/services/law_search.py | 117 | Older keyword search over the repository | `search_legal_sections` | **unused by any route** (tests only); duplicates the source-selection rules |
| app/services/query_preparation.py | 601 | Bangla/mixed query preparation (glossary plus batched Qwen) | `prepare_clause_queries`, `prepare_for_retrieval`, `GLOSSARY` | complete |
| app/services/review_pipeline.py | 133 | Builds `LegalAnalysisInput` | `prepare_legal_analysis_input`, `build_legal_analysis_input`, `request_more_evidence` | complete, **not wired to any route** |
| app/services/ai_limits.py | 243 | Concurrency and rate limiters | `ConcurrencyLimiter`, `RateLimiter`, `LimiterBusy` | complete |
| app/services/ocr.py | 0 | — | — | **stub (empty)** |
| app/services/report_builder.py | 0 | — | — | **stub (empty)** |
| app/services/storage.py | 0 | — | — | **stub (empty)** |

### Frontend (Jinja2, Bootstrap 5.3.3 from CDN, vanilla JS)

| Path | Lines | Purpose | Status |
|---|---|---|---|
| templates/base.html | 63 | Layout, Bootstrap CDN, footer "not legal advice" notice | complete |
| templates/index.html | 84 | Landing page | complete |
| templates/review.html | 270 | Upload / paste form with buttons for `/documents/preview`, `/reviews/preview` and `/intake/analyze`; accepts `.pdf,.docx` | complete |
| templates/result.html | 68 | Text-statistics preview | complete (legacy) |
| templates/intake_result.html | 207 | Agent 1 results plus retrieved evidence | complete |
| templates/legal_analysis/results.html and 6 components | 36–90 each | Agent 2 flag-card UI | **mock** (fictional data only) |
| static/css/legal_analysis.css, static/js/legal_analysis.js | 357 / 103 | Styles and behaviour for the preview | mock UI |
| static/css/style.css | 57 | Site styles | complete |
| templates/admin_laws.html | 1235 | Legal Sources admin single page (vanilla JS fetch) | complete |
| templates/admin_login.html | 107 | Admin key login | complete |
| templates/dashboard.html, templates/login.html | 0 | — | **stub (empty)** |

### Config, data, database and scripts

| Path | Lines | Purpose | Status |
|---|---|---|---|
| .env.example | 66 | Documented variables | partial: lacks `TOR_LAW_QUERY_MODEL` and `TOR_LAW_QUERY_TRANSLATION` |
| requirements.txt, requirements-dev.txt | 29 / 2 | Pinned dependencies | complete. **UTF-16 encoded; UNVERIFIED** whether every pip version reads it. |
| data/clause_checklists.json, data/laws_seed.json | 0 | — | **empty** |
| db/schema.sql, db/policies.sql | 0 | — | **empty**. No database is used. |
| scripts/run_server.py | 79 | Safe local launcher (127.0.0.1, 1 worker, no proxy headers) | complete |
| scripts/test_qwen.py | 55 | Ollama connectivity check | utility |
| scripts/seed_laws.py | 0 | — | **stub (empty)** |

### Tests (see §6)

| Path | Test functions | Covers | Status |
|---|---|---|---|
| test_admin_page_entry.py | 19 | Single-use admin page entry and session | complete |
| test_ai_limits.py | 36 | Concurrency and rate limits (Ollama mocked) | complete |
| test_clause_segmentation.py | 34 | Segmentation on redacted, fictional and synthetic PDFs | complete |
| test_evidence_retrieval.py | 37 | BM25 retrieval, modes and labels (2 skipped: a real demo source is absent) | complete |
| test_extraction_quality.py | 30 | Agent 1 post-processing and clarification quality | complete |
| test_intake_line_endings.py | 4 | LF and CRLF clause headings | complete |
| test_legal_source_management.py | 72 | Repository management, classification, metadata, L2 ingestion | complete |
| test_pre_agent2.py | 36 | Categories, provenance, conflicts, query preparation, Agent 2 input, page limit, end-to-end on copies of the six sources | complete |
| test_regression.py | 10 | End-to-end feature regression (Ollama mocked) | complete |
| test_security.py | 39 | Access-control security | complete |
| test_intake.py, test_law_search.py, test_legal_ingestion.py, test_legal_repository.py, test_legal_sources.py, test_reviews.py, test_verifier.py | 0 each | — | **empty files** |
| retrieval_benchmark.py | — | 42-case retrieval benchmark (not collected by pytest) | complete |
| pdf_fixtures.py | — | Synthetic PDF builders | helper |

### Flags

- **TODO / FIXME / HACK / XXX:** none (`git grep` found no matches).
- **Hard-coded secrets in tracked files:** none found. `.env` is git-ignored; `.env.example` holds a placeholder key.
- **Hard-coded paths:** only in comments (`app/services/legal_repository.py:27`, `scripts/run_server.py:4`). `tests/retrieval_benchmark.py` hard-codes the six real document IDs (test-only).
- **Duplicate implementations:**
  - `law_search.search_legal_sources` and the evidence-retrieval source selection duplicate each other. Only the latter is used in production.
  - Language detection exists twice with different thresholds: `agents/intake.detect_language` (≥10 letters) and `query_preparation.clause_language` (≥3 letters).
  - The clause-heading regex is deliberately duplicated in `evidence_retrieval` and `agents/intake` (a comment explains why).
  - Three agreement-entry routes overlap: `/reviews/preview`, `/documents/preview` and `/intake/analyze`.
- **Dead code:** 7 empty test files, plus empty `ocr.py`, `storage.py`, `report_builder.py`, `schemas/law.py`, `agents/legal_analysis.py`, `agents/verifier.py`, `dashboard.html`, `login.html`, `seed_laws.py`, `db/*.sql` and `data/*.json`.

---

## 4. Architecture as implemented

### Request flow for `POST /intake/analyze`

1. **`AccessControlMiddleware`** (`app/security.py`):
   - **Access rule:** allows only a direct loopback request with no proxy headers, a tunnel request when `TOR_LAW_ALLOW_TUNNEL_AI=1`, or a request with an admin session.
   - **Busy check:** if the inference limiter is busy, it returns 503.
   - **Rate limit:** 3 requests per 10 minutes per client by default, otherwise 429.
2. **`routes/intake.analyze_agreement`:**
   - checks the agreement type;
   - reads at most 3 MB;
   - extracts text with `document_parser.extract_document_text_and_pages` (PDF/DOCX), or takes pasted text;
   - allows at most 6,000 characters for AI.
3. **Agent 1** runs inside `limiter.slot()`: `agents/intake.run_intake_agent`.
   - `llm_client.analyze_with_qwen` (Ollama `OLLAMA_MODEL`, JSON schema, temperature 0);
   - `detect_language`;
   - `classify_agreement`;
   - `build_questions`.
4. **Recovery:** `clause_segmentation.segment_agreement` followed by `clause_recovery.recover_clauses`, both deterministic.
5. **Query preparation:** `query_preparation.prepare_for_retrieval`. It makes one batched Qwen call per 8 Bangla or mixed clauses, inside `limiter.slot()`, and only when eligible sources exist.
6. **Retrieval:** `evidence_retrieval.retrieve_clause_evidence_safely(mode=retrieval_mode_from_env())`, run in a threadpool.
7. **Render** `intake_result.html` with the analysis, evidence and recovery.
8. **Agent 2 input:** `review_pipeline.prepare_legal_analysis_input` exists but is **not called by any route**. The UI never receives `LegalAnalysisInput`.

### All routes

| Method | Path | Handler | Auth | Returns |
|---|---|---|---|---|
| GET | `/` | `pages.home` | none | HTML landing page |
| GET | `/review` | `pages.review_page` | none | HTML form |
| POST | `/reviews/preview` | `reviews.preview_agreement` | none | HTML text statistics (≤20,000 characters) |
| POST | `/documents/preview` | `documents.upload_document` | none | HTML extracted-text preview |
| POST | `/intake/analyze` | `intake.analyze_agreement` | AI access rule (above), rate limit, concurrency limit | HTML Agent 1 plus evidence |
| GET | `/legal-analysis/preview` | `legal_analysis.legal_analysis_preview` | local loopback only, 404 otherwise | HTML mock Agent 2 page |
| GET | `/static/*` | StaticFiles | none | assets |
| GET | `/docs`, `/redoc`, `/openapi.json` | FastAPI | exist only when `TOR_LAW_DEBUG=1` | API docs |

Routes registered only when `TOR_LAW_ADMIN_ENABLED=1`:

| Method | Path | Auth | Returns |
|---|---|---|---|
| GET | `/admin/login` | none | login page |
| POST | `/admin/login` | admin key form | session cookie |
| POST | `/admin/logout` | session | clears the session |
| GET | `/admin/laws` | session plus single-use page entry | admin page |
| POST | `/admin/legal-sources/` | admin | JSON upload |
| GET | `/admin/legal-sources/` | admin | JSON list with filters |
| GET | `/admin/legal-sources/{id}` | admin | JSON document and sections |
| POST | `/admin/legal-sources/{id}/replace` | admin | new version |
| POST | `/admin/legal-sources/{id}/archive` | admin | archive |
| POST | `/admin/legal-sources/{id}/restore` | admin | restore |
| POST | `/admin/legal-sources/{id}/classification` | admin | demo ↔ pending |
| POST | `/admin/legal-sources/{id}/metadata` | admin | title and categories |
| GET | `/admin/legal-sources/{id}/metadata-history` | admin | history |
| GET | `/admin/legal-sources/{id}/deletion-preview` | admin | deletion plan |
| DELETE | `/admin/legal-sources/{id}` | admin plus exact title | permanent delete |

"Admin" means the `X-Admin-Key` header, or the session cookie plus the `X-Admin-Request: 1` header. It is enforced twice: by the middleware before the body is read, and by the `require_admin` dependency.

### Frontend reality check

The frontend is **Jinja2 templates plus Bootstrap 5.3.3 (CDN) plus vanilla JavaScript only**. There is no Next.js, TypeScript, Tailwind or Framer Motion: no `package.json`, `.tsx` or Tailwind config exists. Users are served the Jinja pages from FastAPI. **UNVERIFIED / not found:** any design reference folder, so it cannot be shown that the UI was built from one.

### Authentication

- **No user accounts and no Google login.** `git grep` finds no `google` or `oauth` in auth code. The only "google" match is a comment about the Google Docs PDF renderer.
- **Admin:**
  - one shared admin key (≥32 characters, compared in constant time);
  - in-memory server-side sessions, stored hashed;
  - cookie set HttpOnly, SameSite=Strict, Secure by default;
  - lifetime `TOR_LAW_ADMIN_SESSION_MINUTES` (5 in the current `.env`);
  - single-use page entry.
- **Public routes:** all public pages and both preview POSTs are unauthenticated by design.
- **AI route:** limited to localhost unless the tunnel flag is set. **The current `.env` sets `TOR_LAW_ALLOW_TUNNEL_AI=1`**, so anyone with the tunnel URL can run AI analysis, subject to the rate and concurrency limits.

### Data storage

- **Uploaded agreements:** read into memory and never written to disk. There is no database (`db/*.sql` are empty) and no per-user history.
- **Results:** not persisted.
- **Legal sources:** plain files under `data/legal_sources/` and JSON indexes under `data/legal_index/`. **Nothing is encrypted.**
- **Delete option:** exists only for legal sources (admin, permanent, all-or-nothing). There are no user documents to delete.

---

## 5. Component status (MVP scope)

### a. Document processing

| Input | Status | Evidence |
|---|---|---|
| PDF | implemented | `document_parser.py`: 20 pages and 20,000 characters max; fragmented Google Docs PDFs are tidied |
| DOCX | implemented | `document_parser.py` |
| Pasted text | implemented | `routes/intake.py`, `routes/reviews.py` |
| Images / scans | **missing** | `review.html` accepts only `.pdf,.docx`; scanned PDFs raise "Scanned documents require OCR." (`document_parser.py:183`); `ocr.py` is empty. No OCR and no Bangla OCR. |

### b. Agent 1 — implemented

- **Model:** `OLLAMA_MODEL` = `qwen3:4b-instruct`.
- **Prompt:** inline in `app/services/llm_client.py` (`analyze_with_qwen` system prompt), with JSON schema output.
- **Types:** `house_rent`, `employment`, `service`, `unknown`. The deterministic `agreement_classifier.py` treats vehicle rental as `service`.
- **Language:** `bn`, `en`, `mixed` or `unknown`, by letter counts (`agents/intake.detect_language`).
- **Parties and role:** come from the model. `user_role` defaults to `"unknown"` and a role question is added.
- **Clauses:** up to 8 from the model, then segmentation and recovery (`clause_segmentation.py`, `clause_recovery.py`).
- **Clarification questions:** `clarification.build_questions` (deterministic, at most 12).

### c. Legal repository (current version from `LegalRepository.list_documents`)

| ID | Title | Version | Status | Units / numbered sections | Search categories |
|---|---|---|---|---|---|
| abaee63e… | Contract Act, 1872 | v2 of 2 | pending_legal_review | 198 / 195 | house_rent, employment, service |
| 6ed7b53a… | Premises Rent Control Act, 1991 (Selected Unofficial Translation) | v2 of 2 | pending_legal_review | 15 / 14 | house_rent |
| 7a3369d9… | Bangladesh Labour Act, 2006 (Selected Unofficial Translation) | v2 of 2 | pending_legal_review | 7 / 6 | employment |
| 1d8d2f12… | Bangladesh Labour (Amendment) Act, 2026 (Selected Unofficial Translation) | v2 of 2 | pending_legal_review | 10 / 9 | employment |
| 58e603c8… | Arbitration Act, 2001 (English Edition) | v2 of 2 | pending_legal_review | 63 / 60 | service, house_rent, employment |
| 948142df… | Arbitration Act, 2001 (Selected Unofficial Translation) | v2 of 2 | pending_legal_review | 9 / 8 | service, house_rent, employment |

There are no `lawyer_verified` and no `demo` sources. `data/legal_sources/demo/demo_rent_law.docx` is a loose file that is **not indexed**, which is why 2 tests skip.

**Config issue:** the live `.env` sets **`TOR_LAW_EVIDENCE_MODE=demo`**. No indexed demo source exists, so the web flow currently retrieves **no evidence for any agreement**. The `.env.example` default is `verified`, which would also return nothing because no source is verified.

### d. Retrieval — implemented

- **BM25:** hand-written (k1 = 1.2, b = 0.75) with title, content and expansion weights, a focus factor and relevance thresholds (`evidence_retrieval.py`).
- **Bangla term expansion:** `query_preparation.GLOSSARY`, about 100 terms.
- **Qwen query preparation:** `prepare_clause_queries`. It is batched (8 clauses per call), validated, and skipped when there are no eligible sources.
- **Provenance fields:** act number and year, language, coverage, document role, categories, `official_source_url` (always None today), section ID and number, chapter and pages.
- **Duplicates and conflicts:** an equivalence threshold of 0.9, preference by status, text status and coverage (never by date), different-wording warnings, and amendment links.
- **Modes:** `_mode_allows` in `evidence_retrieval.py` (with mirror rules in `law_search.py`) allows:
  - `verified`: non-demo and `lawyer_verified`;
  - `demo`: demo only;
  - `pending_review`: non-demo and `pending_legal_review`.
- **No silent fallback:** confirmed in code. The eligible-source list comes from one mode, and each item is re-checked with `_mode_allows`. There is no fallback branch. Tests `test_verified_mode_never_falls_back_to_pending` and `test_six_sources_never_used_in_verified_mode` pass.

### e. Agent 2 input contract (`app/schemas/review.py`, version `agent2-input-1`)

```python
class ClarificationItem(BaseModel):
    question: str
    answer: str | None = None

class MissingInformation(BaseModel):
    item: str
    kind: Literal["clarification", "user_role", "jurisdiction",
                  "no_eligible_sources", "no_relevant_evidence", "translation"]
    clause_id: str | None = None

class LegalAnalysisInput(BaseModel):
    interface_version: str = "agent2-input-1"
    agreement_text: str
    agreement_type: str
    agreement_language: str
    user_role: str
    parties: list[str] = []
    clauses: list[ExtractedClause] = []          # title: str, exact_text: str
    clarifications: list[ClarificationItem] = []
    evidence: EvidenceReport                     # app/schemas/evidence.py
    evidence_warnings: list[str] = []
    missing_information: list[MissingInformation] = []
    limitations: list[str] = [4 fixed statements]
```

Signatures (`app/services/review_pipeline.py`):

```python
async def prepare_legal_analysis_input(intake: IntakeResult, agreement_text: str, *,
        mode: RetrievalMode | None = None, clarification_answers: dict[str, str] | None = None,
        limiter=None, repository=None) -> LegalAnalysisInput

def request_more_evidence(query: str, agreement_type: str, *, mode: RetrievalMode = "verified",
        jurisdiction: str = "BD", limit: int = 3, repository=None) -> ClauseEvidence
```

### f. Agent 2 preview UI — mock

- **Location:** `app/routes/legal_analysis.py` with `templates/legal_analysis/*`, `static/css/legal_analysis.css` and `static/js/legal_analysis.js`.
- **Access:** `GET /legal-analysis/preview`, local only.
- **Data:** hard-coded Python constants in the same route file:
  - `MOCK_AGREEMENT`: 8 fictional clauses;
  - `MOCK_FINDINGS`: red, yellow and green items.
- **Finding fields:** `finding_id`, `flag_type`, `basis`, `title`, `clause_references`, `short_explanation`, `future_implication`, `detailed_reasoning{why, obligations, consequences, uncertainties}`, `affected_party`, `legal_applicability`, `recommendation`, `suggested_amendment`, `legal_evidence`, `verification_status`, `jurisdiction`, `original_clause`, `page_references`.
- **Mismatch with the plan:** these field names differ from the plan's proposed output contract (`risk_level`, `risk_reason`, `legal_basis`, `evidence_status`, `confidence`, …). See §9.

### g. Agent 2 reasoning engine — **not implemented**

`app/agents/legal_analysis.py` is empty, and no code calls `qwen3.5:9b`.

### h. Agent 3 — **not implemented**

`app/agents/verifier.py` is empty, and the UI shows "Pending — Agent 3 not implemented."

### i. Shared inference limiter

- `ConcurrencyLimiter` in `app/services/ai_limits.py` is created once in `main.create_app` as `app.state.ai_inference_limiter`.
- It is non-blocking and guarded by a thread lock: `slot()` raises `LimiterBusy` immediately when full.
- The limit is `TOR_LAW_AI_MAX_CONCURRENT`: 1 by default (allowed range 1–4) and 1 in `.env`.
- Used by Agent 1 and query translation. The middleware also rejects early when busy.
- State is in memory, so it only works with one uvicorn worker.

### j. Provision excerpt issue — confirmed

The heuristic is: `section_heading` is more than 25 characters longer than the section title. Counted on current versions:
- Arbitration Act English Edition: **55**
- Contract Act: **34**
- the other four documents: 0

Examples:

1. **Arbitration Act, 2001, section 1.** The heading holds `"1.  Short title, extent and commencement.-(1) This Act may be called the Arbitration Act,"`; the content starts at `"2001.\n(2) It extends to the whole of Bangladesh…"`. Subsection (1) sits in the heading, not the excerpt.
2. **Contract Act, 1872, section 1.** The heading holds `"Short title     1. This Act may be called the Contract Act, 1872. "`; the content starts at `"Extent\ncommencement\nIt extends to the whole of Bangladesh…"`. The first provision sentence sits in the heading, and margin notes are mixed into the content.

### k. MVP proposal features

| Feature | Status | Evidence |
|---|---|---|
| Overall graded verdict (Looks Fine / Needs Changes / High Risk / Consult a Lawyer) | **missing** | Not found in code. The preview shows only red/yellow/green counts from mock data. |
| Missing-clause detection (standard clauses absent) | **missing** | `data/clause_checklists.json` is empty. Clarification questions only flag details the text itself marks as missing or unclear (`clarification._MISSING`). |
| Execution checklist (stamp, witnesses, notarisation, registration) | **missing** | Not found. |
| Safer replacement wording | **mock only** | `suggested_amendment` exists only in `MOCK_FINDINGS`. |
| "Not legal advice" notice | **implemented** | `base.html:56–57` footer and `intake_result.html:197`. Not shown on the standalone admin pages. |
| Document history per user account | **missing** | No accounts and no persistence. |

---

## 6. Tests and stability

**Full run** (`.venv/Scripts/python.exe -m pytest -q -rfEs`): **417 passed, 0 failed, 2 skipped, 0 errors, in 34.43 s.**
- Skipped: `test_evidence_retrieval.py:581` and `:719`, both "real demo source not present".
- One warning: the Starlette `httpx` deprecation.

**Model use in tests:**
- Agent 1's model call is mocked: `analyze_with_qwen` or `run_intake_agent` is monkeypatched in `test_ai_limits`, `test_clause_segmentation`, `test_evidence_retrieval`, `test_extraction_quality`, `test_intake_line_endings`, `test_regression`, `test_security` and `test_pre_agent2`.
- Query translation is blocked for every test by an autouse fixture in `tests/conftest.py`; fakes are injected where needed.
- **No test needs a real Ollama model.** The 34 s runtime is consistent with this. **UNVERIFIED per individual test**: not every one of the 417 was traced.
- `test_pre_agent2.py` runs end-to-end checks against *temporary copies* of the real six sources. It skips if they are absent.

**Benchmark script:** `tests/retrieval_benchmark.py` (42 clauses: 22 English, 13 Bangla, 7 mixed; 38 with expected sections).
- **Offline mode (no model):** re-run during this inspection, and it **reproduced exactly**: Top-1 0.553, Recall@3 0.763, Recall@5 0.816, 105 of 141 returned items irrelevant, about 0.068 s per clause.
- **Translated mode:** needs Ollama `qwen3:4b-instruct` and was **not re-run** in this read-only task. Its recorded results are 20 calls, 0 failures, overall Top-1 0.553, Recall@5 0.816, and 104 of 141 irrelevant.
- **Where results live:** the script prints JSON and does not save it. The recorded numbers exist only in the previous session's report and in scratchpad files **outside the repository**, so they cannot be reproduced from repo files alone.
- **Mismatch with the plan:** the plan's "104 of 141" is the translated-mode figure; the offline figure is 105.

**Model latency:** not stored in the repository. Recorded in the previous session's end-to-end run (outside the repo, **UNVERIFIED here**):
- Agent 1: 39–77 s per agreement on CPU;
- query preparation with one batched translation call: 24–35 s per 4-clause agreement;
- retrieval only: about 0.1 s.

---

## 7. How to run (as the repo currently requires)

```bat
:: setup (README has no instructions; README.md only says "# law less Niro")
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt   :: requirements.txt is UTF-16; UNVERIFIED that pip reads it
copy .env.example .env    :: then set TOR_LAW_ADMIN_KEY (>=32 chars) if TOR_LAW_ADMIN_ENABLED=1
ollama pull qwen3:4b-instruct
:: start (documented in scripts/run_server.py)
.venv\Scripts\python scripts\run_server.py --reload        :: http://127.0.0.1:8000
:: tests
.venv\Scripts\python -m pytest -q
:: retrieval benchmark
.venv\Scripts\python -m tests.retrieval_benchmark offline
```

**Gaps:**
- There are no setup docs in the README.
- `.env.example` omits `TOR_LAW_QUERY_MODEL` and `TOR_LAW_QUERY_TRANSLATION`.
- `OLLAMA_FAST_MODEL` and `OLLAMA_REASONING_MODEL` are documented but unused.
- `pending_review` mode must be set explicitly (`TOR_LAW_EVIDENCE_MODE=pending_review`) to get any evidence from the six sources.

---

## 8. Deployment

- **Config:** there is no Vercel config. `vercel.json` and `.vercel/` are absent; `.vercel/` appears only in `.gitignore`. No other deployment config (Dockerfile, Procfile, CI) exists.
- **Can it run on Vercel?** Not as designed. The app depends on a local Ollama server running 2.5–6.6 GB models on CPU, with Agent 1 calls of 40–80 s. The limiters, admin sessions and file-based repository all live in a single process's memory or local disk. Vercel's serverless functions offer none of these: no persistent local model server, no persistent writable disk, no single long-lived process.
- **What works today:** local-only use, or team access through a Cloudflare Tunnel (`scripts/run_server.py`, `TOR_LAW_ALLOW_TUNNEL_AI`).

---

## 9. Summary

| Component | Status | Stability | Evidence |
|---|---|---|---|
| FastAPI app and routes | implemented | stable | `app/main.py`; 417 tests pass |
| Admin auth and security | implemented | stable | `security.py`, `test_security`, `test_admin_page_entry` |
| User auth / Google login | missing | — | not in code |
| PDF/DOCX/paste processing | implemented | stable | `document_parser.py`, tests |
| OCR / images / Bangla OCR | missing | — | `ocr.py` empty |
| Agent 1 | implemented | works but fragile (40–80 s per agreement on CPU; at most 6,000 characters) | `agents/intake.py`, `llm_client.py` |
| Clause recovery and clarification | implemented | stable | tests |
| Legal repository management | implemented | stable | `legal_repository.py`, 72 tests |
| Legal ingestion | implemented | works but fragile (excerpt issue, layout heuristics) | §5j |
| Evidence retrieval (BM25) | implemented | works but fragile (precision about 26%) | benchmark |
| Bangla query preparation | implemented | works but fragile (glossary-limited; Qwen helps Bangla, slightly hurts mixed) | benchmark |
| Agent 2 input contract | implemented | untested with real Agent 2 | `schemas/review.py`, tests |
| Agent 2 preview UI | mock | stable as a mock | `routes/legal_analysis.py` |
| Agent 2 reasoning | missing | — | `agents/legal_analysis.py` empty |
| Agent 3 | missing | — | `agents/verifier.py` empty |
| Persistence / history | missing | — | no database |
| Deployment | missing | — | no config |

### Top 10 risks and problems (most severe first)

1. **No verified legal sources.** All six are pending review, and four are self-described unofficial AI-assisted *selected* translations. Nothing in the repository is authoritative law.
2. **The live configuration retrieves nothing.** `.env` has `TOR_LAW_EVIDENCE_MODE=demo` with zero indexed demo sources, so the web flow shows no evidence for every agreement.
3. **Retrieval precision is low.** About 74% of returned items are irrelevant (105 of 141 offline), weak matches appear for unrelated clauses (e.g. "Signatures" → Arbitration s.38), and several expected provisions are missed.
4. **The AI route is open to tunnel visitors.** `TOR_LAW_ALLOW_TUNNEL_AI=1` in `.env` lets anyone with the tunnel URL run AI analysis. There is no user authentication; only rate and concurrency limits apply.
5. **Agent 2 and Agent 3 do not exist.** The results UI is entirely fictional mock data, and the mock's field names differ from the plan's output contract.
6. **Provision first lines are missing from excerpts** for 89 sections (55 Arbitration plus 34 Contract Act). Citations built from excerpts alone would be incomplete. Contract Act margin notes are also mixed into section text.
7. **No OCR.** Scanned and photographed agreements, common in Bangladesh, are rejected.
8. **CPU-only latency.** Agent 1 takes 40–80 s, a 9B Agent 2 will be slower, and there is one inference slot in total. Concurrent users get 503 or 429.
9. **No persistence or privacy design.** There are no accounts or history; legal files are stored unencrypted; `db/*.sql` are empty. The planned Vercel target cannot host the current design.
10. **Repository hygiene.** There are 7 empty test files and about 13 empty stub files; `README.md` and `requirements.txt` are UTF-16; there are no setup docs; `law_search.py` duplicates the retrieval rules but is unused; `.env.example` and the code disagree on variables.

### What is missing before Agent 2 development can start cleanly

- **Evidence mode:** set `TOR_LAW_EVIDENCE_MODE=pending_review` for development. With the current `demo` setting, Agent 2 would receive empty evidence.
- **Output schema:** decide the Agent 2 output schema and reconcile it with the mock preview's finding fields (§5f). Currently they differ.
- **Model service:** create one (`app/agents/legal_analysis.py` is empty) that uses `qwen3.5:9b`. It is installed, but no Agent 2 code references it, and `OLLAMA_REASONING_MODEL` is not read by code.
- **Route:** create a route or pipeline step that calls `prepare_legal_analysis_input`. Nothing calls it today.
- **Excerpts:** decide how to handle the 89-section excerpt issue, either with an ingestion fix plus re-indexing or by having Agent 2 always combine `section_heading` with the excerpt.
- **Latency budget:** set one for the 9B model on this CPU. It has not been measured.

### Mismatches between the code and `lawyer_buddy_system_overview_and_agent2_plan.md`

| Plan says | Code shows |
|---|---|
| Project name "Lawyer Buddy (formerly Tor Lawyer)" | The code, UI, titles and logs all still say "Tor Lawyer"; README says "law less Niro". |
| "Authentication and security: Existing" (and the architecture box "Authentication / routes / processing") | Only admin-key authentication for the legal-source admin. No user authentication. The AI route is gated by localhost/tunnel/admin rules, and tunnel AI is currently enabled. |
| Deployment target "Vercel, subject to local-model hosting constraints" | No Vercel or any deployment config, and the design (local Ollama, in-memory state, local files) cannot run on Vercel as built. |
| "Default remains `verified`" | True in code (`retrieval_mode_from_env` defaults to verified, and so does `.env.example`), but the live `.env` sets `demo`, which currently matches no source. |
| Benchmark "Returned items judged irrelevant: 104 of 141" | That is the translated-mode figure. Offline mode reproduces 105 of 141. Both runs give Top-1 55.3%, Recall@3 76.3% and Recall@5 81.6%. |
| Section 7.6 output contract fields (`risk_level`, `risk_reason`, `legal_basis`, `evidence_status`, `confidence`, `overall_summary`, `risk_counts`) | The preview mock uses `flag_type`, `short_explanation`, `future_implication`, `detailed_reasoning`, `legal_applicability`, `suggested_amendment`, `verification_status`. There is no `confidence` and no `overall_summary`. |
| "Agent 1 — Stable … identifies `unknown`" | Matches. `unknown` is allowed by the schema and prompt. |
| Plan §4 "Document processing — Implemented (PDF/DOCX)" | Matches. There is no OCR, and the plan doesn't claim any. |
| Plan does not mention it | The live `.env` has `TOR_LAW_ALLOW_TUNNEL_AI=1` and `TOR_LAW_ADMIN_ENABLED=1`. |
| "Final pre-Agent 2 report recorded the changes as uncommitted" | They are now committed (`a8fcb24`, merged in `ca73199`), and the working tree is clean. The plan correctly says to re-check. |
