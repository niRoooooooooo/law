"""
Phase 2R: clause-based legal evidence retrieval.

Ollama is always mocked here. Sources are temporary fictional
documents in tmp_path; the real data/ folder is only READ by the one
test marked `real_data` (skipped when the demo source is absent).
"""

import asyncio
import hashlib
import json
from io import BytesIO
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

import app.agents.intake as intake_agent
from app.config import SecuritySettings
from app.main import create_app
from app.routes import intake as intake_route
from app.schemas.evidence import EvidenceReport
from app.schemas.intake import ExtractedClause, IntakeResult
from app.schemas.legal_source import LegalSourceCreate
from app.services import evidence_retrieval as er
from app.services.legal_repository import LegalRepository


ROOT = Path(__file__).resolve().parent.parent
SAMPLE = (ROOT / "tests/fixtures/sample_house_rent_8_clauses.txt").read_text(
    encoding="utf-8"
)
EIGHT_TITLES = [
    "Parties", "Premises", "Term", "Rent and Payment", "Security Deposit",
    "Utilities", "Repairs and Maintenance", "Termination and Notice",
]

DEMO_LAW = [
    "Fictional Test Rent Rules",
    "Section 1: Written agreement and parties",
    "(1) A tenancy agreement should identify both parties and the full property address.",
    "Section 2: Security deposit and return",
    "(1) The security deposit must not exceed two months of rent.",
    "(2) The landlord must return the deposit within 14 days after the keys are returned.",
    "(3) A term letting the landlord keep every deposit for any reason conflicts with this rule.",
    "Section 3: Rent payment and receipts",
    "(1) Rent is due on the date written in the agreement; a receipt must be issued for each payment.",
    "Section 4: Rent increases",
    "(1) A rent increase needs written notice at least 60 days in advance and cannot be at sole discretion.",
    "Section 5: Utilities and shared charges",
    "(1) The agreement should state whether electricity, gas and water bills and building service charges are included in rent.",
    "Section 6: Repairs and maintenance",
    "(1) The landlord is responsible for major structural defects, roof leaks and plumbing failures not caused by the tenant.",
    "(2) The tenant is responsible for minor damage caused by the tenant or guests.",
    "Section 7: Tenant termination and notice",
    "(1) A tenant may terminate by giving 30 days written notice.",
    "Section 8: Landlord termination and eviction",
    "(1) A landlord must give 60 days written notice to make a tenant vacate; eviction without notice is prohibited.",
    "Section 9: Renewal and handover",
    "(1) A renewal should state the new term and rent.",
]

INDIA_LAW = [
    "Fictional India Rent Rules",
    "Section 1: Security deposit",
    "(1) Under these fictional Indian rules the security deposit must be returned within 7 days.",
    "Section 2: Utilities",
    "(1) Electricity and water bills are paid by the tenant under these fictional Indian rules.",
]

EMPLOYMENT_LAW = [
    "Fictional Employment Rules",
    "Section 1: Security deposit from employees",
    "(1) An employer must not take a security deposit from an employee.",
]


def make_docx(lines) -> bytes:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def add(repo, tmp_path, name, lines, **meta) -> str:
    path = tmp_path / f"{name}.docx"
    path.write_bytes(make_docx(lines))
    record = repo.add_document(path, LegalSourceCreate(**meta))
    return record.document_id


def mark_lawyer_verified(repo, document_id):
    """Test-only: simulate a completed lawyer review in a TEMP repo."""
    index = repo.index_dir / document_id / "v1.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    data["source"]["verification_status"] = "lawyer_verified"
    index.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def sources(tmp_path):
    repo = LegalRepository(data_dir=tmp_path / "data")
    ids = {
        "demo": add(repo, tmp_path, "demo", DEMO_LAW, title="Fictional Test Rent Rules",
                    jurisdiction="BD", agreement_type="house_rent", is_demo=True),
        "demo_copy": add(repo, tmp_path, "demo_copy", DEMO_LAW,
                         title="Fictional Test Rent Rules (duplicate upload)",
                         jurisdiction="BD", agreement_type="house_rent", is_demo=True),
        "india": add(repo, tmp_path, "india", INDIA_LAW, title="Fictional India Rent Rules",
                     jurisdiction="IN", agreement_type="house_rent", is_demo=True),
        "employment": add(repo, tmp_path, "employment", EMPLOYMENT_LAW,
                          title="Fictional Employment Rules", jurisdiction="BD",
                          agreement_type="employment", is_demo=True),
        "pending": add(repo, tmp_path, "pending", DEMO_LAW, title="Pending Real Rent Law",
                       jurisdiction="BD", agreement_type="house_rent", is_demo=False),
    }
    return repo, ids


def agent1(text=SAMPLE, agreement_type="house_rent") -> IntakeResult:
    """Run the REAL Agent 1 post-processing with Ollama mocked."""

    async def fake_qwen(_text, _hint="unknown"):
        return IntakeResult(agreement_type=agreement_type, language="en")

    original = intake_agent.analyze_with_qwen
    intake_agent.analyze_with_qwen = fake_qwen
    try:
        return asyncio.run(intake_agent.run_intake_agent(text, agreement_type))
    finally:
        intake_agent.analyze_with_qwen = original


def by_title(report):
    return {c.clause_title: c for c in report.clauses}


def headings(clause):
    return [e.section_heading for e in clause.retrieved_evidence]


# ------------------------------------------
# 1-2. All eight clauses, matching queries
# ------------------------------------------

def test_all_eight_clauses_processed(sources):
    repo, _ = sources
    intake = agent1()
    report = er.retrieve_clause_evidence(intake, SAMPLE, mode="demo", repository=repo)

    assert [c.title for c in intake.clauses] == EIGHT_TITLES
    assert [c.clause_title for c in report.clauses] == EIGHT_TITLES
    assert [c.clause_id for c in report.clauses] == [f"clause-{i}" for i in range(1, 9)]
    assert all(c.retrieval_status != "skipped_empty_clause" for c in report.clauses)


def test_search_queries_belong_to_their_clause(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    clauses = by_title(report)

    for clause in report.clauses:
        assert clause.search_queries[0] == clause.clause_title
    assert "deposit" in " ".join(clauses["Security Deposit"].search_queries)
    assert "electricity" in " ".join(clauses["Utilities"].search_queries)
    assert "termin" in " ".join(clauses["Termination and Notice"].search_queries)
    assert "electricity" not in " ".join(clauses["Security Deposit"].search_queries)


# ------------------------------------------
# 3-5. Accuracy, identifiers, exact quotations
# ------------------------------------------

def test_relevant_sections_rank_first(sources):
    repo, _ = sources
    clauses = by_title(er.retrieve_clause_evidence(
        agent1(), SAMPLE, mode="demo", repository=repo))

    assert headings(clauses["Security Deposit"])[0] == "Section 2: Security deposit and return"
    assert headings(clauses["Utilities"])[0] == "Section 5: Utilities and shared charges"
    assert headings(clauses["Repairs and Maintenance"])[0] == "Section 6: Repairs and maintenance"
    assert "Section 3: Rent payment and receipts" in headings(clauses["Rent and Payment"])
    assert "Section 4: Rent increases" in headings(clauses["Rent and Payment"])
    assert {"Section 7: Tenant termination and notice",
            "Section 8: Landlord termination and eviction"} & set(
        headings(clauses["Termination and Notice"]))


def test_identifiers_versions_and_quotes_match_index(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]
    assert items

    for item in items:
        stored = repo.get_document(item.source_document_id, item.version)
        section = stored["sections"][item.section_index]

        assert item.section_id == (
            f"{item.source_document_id}:v{item.version}:s{item.section_index}")
        assert item.section_heading == section["heading"]
        assert item.excerpt in section["content"]          # exact substring
        assert item.source_title == stored["source"]["title"]
        assert item.jurisdiction == stored["source"]["jurisdiction"]
        assert item.verification_status == stored["source"]["verification_status"]


def test_replaced_source_uses_new_version_ids(tmp_path):
    # Own repository: no duplicate copy competing in deduplication
    repo = LegalRepository(data_dir=tmp_path / "versioned")
    document_id = add(repo, tmp_path, "v1", DEMO_LAW, title="Versioned Rules",
                      jurisdiction="BD", agreement_type="house_rent", is_demo=True)
    v2 = tmp_path / "v2.docx"
    v2.write_bytes(make_docx(DEMO_LAW + [
        "Section 10: Deposit interest",
        "(1) A security deposit held longer than one year earns fictional interest.",
    ]))
    repo.replace_document(document_id, v2)

    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert items and {e.source_document_id for e in items} == {document_id}
    assert all(e.version == 2 and ":v2:" in e.section_id for e in items)
    for item in items:
        section = repo.get_document(document_id, 2)["sections"][item.section_index]
        assert item.excerpt in section["content"]


# ------------------------------------------
# 6. No evidence
# ------------------------------------------

def test_irrelevant_clause_returns_valid_empty_result(sources):
    repo, _ = sources
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Pets", exact_text="No cats, dogs or birds are allowed in the flat."),
    ])
    report = er.retrieve_clause_evidence(intake, "Dhaka, Bangladesh", mode="demo",
                                         repository=repo)
    clause = report.clauses[0]

    assert clause.retrieval_status == "no_relevant_evidence"
    assert clause.retrieved_evidence == []
    assert clause.note


def test_empty_repository_and_unknown_type(tmp_path):
    repo = LegalRepository(data_dir=tmp_path / "empty")
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    assert len(report.clauses) == 8
    assert {c.retrieval_status for c in report.clauses} == {"no_eligible_sources"}

    unknown = agent1().model_copy(update={"agreement_type": "unknown"})
    report = er.retrieve_clause_evidence(unknown, SAMPLE, mode="demo", repository=repo)
    assert "unknown" in report.clauses[0].note


def test_no_clauses_gives_empty_report(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(
        IntakeResult(agreement_type="house_rent", language="en"), "x",
        mode="demo", repository=repo)
    assert report.clauses == []


# ------------------------------------------
# 7. Demo / verified separation
# ------------------------------------------

def test_verified_mode_never_falls_back_to_demo(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, repository=repo)  # default

    assert report.mode == "verified"
    assert report.eligible_source_count == 0
    assert report.excluded_by_mode_count >= 2      # demo + pending exist
    for clause in report.clauses:
        assert clause.retrieved_evidence == []
        assert clause.retrieval_status == "no_eligible_sources"
        assert "not used in verified mode" in clause.note


def test_only_lawyer_verified_sources_in_verified_mode(sources):
    repo, ids = sources
    verified_id = add(repo, repo.data_dir.parent, "verified", DEMO_LAW,
                      title="Verified Rent Law", jurisdiction="BD",
                      agreement_type="house_rent", is_demo=False)
    mark_lawyer_verified(repo, verified_id)

    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="verified",
                                         repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert items
    assert {e.source_document_id for e in items} == {verified_id}
    assert all(not e.is_demo and e.verification_status == "lawyer_verified"
               for e in items)
    assert ids["pending"] not in {e.source_document_id for e in items}


def test_demo_items_are_always_labelled_demo(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert items
    assert all(e.is_demo and e.verification_status == "demo" for e in items)
    assert all(e.source_label.startswith("DEMO SOURCE") for e in items)


# ------------------------------------------
# 8. Jurisdiction
# ------------------------------------------

def test_wrong_jurisdiction_excluded_when_established(sources):
    repo, ids = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert report.jurisdiction == "BD" and report.jurisdiction_status == "established"
    assert all(e.jurisdiction == "BD" for e in items)
    assert ids["india"] not in {e.source_document_id for e in items}
    assert ids["employment"] not in {e.source_document_id for e in items}


def test_agreement_naming_india_uses_only_india_sources(sources):
    repo, ids = sources
    text = SAMPLE.replace("Dhanmondi, Dhaka, Bangladesh", "Salt Lake, Kolkata, India")
    report = er.retrieve_clause_evidence(agent1(text), text, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert report.jurisdiction == "IN" and report.jurisdiction_status == "established"
    assert items and {e.source_document_id for e in items} == {ids["india"]}


def test_jurisdiction_not_inferred_from_agreement_type(sources):
    repo, _ = sources
    text = SAMPLE.replace(", Dhanmondi, Dhaka, Bangladesh", "")
    report = er.retrieve_clause_evidence(agent1(text), text, mode="demo", repository=repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert report.jurisdiction_status == "unconfirmed"
    assert "taka" in report.jurisdiction_basis          # noted, not conclusive
    assert items and all("unconfirmed" in e.source_label for e in items)


def test_several_jurisdictions_named_is_unconfirmed():
    code, basis = er.detect_agreement_jurisdiction("Flat in Dhaka. Owner lives in London.")
    assert code is None and "several" in basis


def test_caller_supplied_jurisdiction(sources):
    repo, ids = sources
    text = SAMPLE.replace(", Dhanmondi, Dhaka, Bangladesh", "")
    report = er.retrieve_clause_evidence(agent1(text), text, mode="demo",
                                         jurisdiction="in", repository=repo)
    assert report.jurisdiction == "IN" and report.jurisdiction_status == "established"


# ------------------------------------------
# 9. Duplicates, limits, determinism
# ------------------------------------------

def test_duplicate_sources_are_deduplicated(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)

    for clause in report.clauses:
        ids = [e.section_id for e in clause.retrieved_evidence]
        texts = [e.section_heading + "|" + e.excerpt for e in clause.retrieved_evidence]
        assert len(ids) == len(set(ids))
        assert len(texts) == len(set(texts))       # identical copy not repeated


def test_per_clause_limit(sources):
    repo, _ = sources
    default = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    assert all(len(c.retrieved_evidence) <= 3 for c in default.clauses)

    one = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo",
                                      per_clause_limit=1, repository=repo)
    assert all(len(c.retrieved_evidence) <= 1 for c in one.clauses)

    with pytest.raises(ValueError):
        er.retrieve_clause_evidence(agent1(), SAMPLE, per_clause_limit=0, repository=repo)


def test_retrieval_is_deterministic(sources):
    repo, _ = sources
    first = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    second = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    assert first.model_dump() == second.model_dump()


# ------------------------------------------
# 10. Agent 1 untouched; full clause text used
# ------------------------------------------

def test_retrieval_does_not_modify_agent1_result(sources):
    repo, _ = sources
    intake = agent1()
    before = intake.model_dump()

    er.retrieve_clause_evidence(intake, SAMPLE, mode="demo", repository=repo)

    assert intake.model_dump() == before


def test_full_clause_text_used_not_display_truncation(sources):
    repo, _ = sources
    intake = agent1()
    report = er.retrieve_clause_evidence(intake, SAMPLE, mode="demo", repository=repo)

    agent1_repairs = intake.clauses[6].exact_text
    evidence_repairs = report.clauses[6].clause_exact_text

    assert len(agent1_repairs) <= 400 < len(evidence_repairs)   # Agent 1 shortened it
    assert evidence_repairs.startswith(agent1_repairs)
    assert report.clauses[6].clause_text_source == "agreement_text"
    assert "TEST NOTE" not in report.clauses[7].clause_exact_text


def test_crlf_agreement_gives_same_result(sources):
    repo, _ = sources
    crlf = SAMPLE.replace("\n", "\r\n")
    lf_report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    crlf_report = er.retrieve_clause_evidence(agent1(crlf), crlf, mode="demo", repository=repo)
    assert lf_report.model_dump() == crlf_report.model_dump()


def test_qwen_only_clauses_use_agent1_text(sources):
    repo, _ = sources
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Deposit", exact_text="The security deposit is three months of rent."),
    ])
    report = er.retrieve_clause_evidence(intake, "unnumbered text, Bangladesh",
                                         mode="demo", repository=repo)
    assert report.clauses[0].clause_text_source == "agent1_clause"
    assert report.clauses[0].retrieval_status == "evidence_found"


def test_mode_from_env():
    assert er.retrieval_mode_from_env({}) == "verified"
    assert er.retrieval_mode_from_env({"TOR_LAW_EVIDENCE_MODE": "demo"}) == "demo"
    assert er.retrieval_mode_from_env({"TOR_LAW_EVIDENCE_MODE": "anything"}) == "verified"


# ------------------------------------------
# Web flow (Ollama mocked)
# ------------------------------------------

def web_client():
    return TestClient(create_app(SecuritySettings()), base_url="https://testserver",
                      client=("127.0.0.1", 50000))


@pytest.fixture
def fake_qwen(monkeypatch):
    async def fake(_text, _hint="unknown"):
        return IntakeResult(agreement_type="house_rent", language="en",
                            parties=["Landlord Rahim Uddin", "Tenant Karim Hossain"])
    monkeypatch.setattr(intake_agent, "analyze_with_qwen", fake)


def post_sample(client, text=SAMPLE):
    return client.post("/intake/analyze",
                       data={"agreement_type": "house_rent", "agreement_text": text})


def test_page_shows_demo_evidence(sources, fake_qwen, monkeypatch):
    repo, _ = sources
    monkeypatch.setattr(er, "get_repository", lambda: repo)
    monkeypatch.setenv("TOR_LAW_EVIDENCE_MODE", "demo")

    page = post_sample(web_client())
    assert page.status_code == 200
    html = page.text

    assert "Retrieved Legal Evidence" in html
    assert "DEMO &ndash; not law" in html
    assert "Section 2: Security deposit and return" in html
    assert "this does not mean the law applies" in html
    # Existing sections preserved
    for existing in ("Agreement Information", "Identified Parties",
                     "Extracted Clauses", "Clarification Questions",
                     "Landlord Rahim Uddin", "Which party do you represent"):
        assert existing in html


def test_page_verified_mode_shows_no_fallback(sources, fake_qwen, monkeypatch):
    repo, _ = sources
    monkeypatch.setattr(er, "get_repository", lambda: repo)
    monkeypatch.delenv("TOR_LAW_EVIDENCE_MODE", raising=False)

    html = post_sample(web_client()).text
    assert "No lawyer-verified BD sources exist yet" in html
    assert "DEMO &ndash; not law" not in html


def test_retrieval_failure_keeps_agent1_results(fake_qwen, monkeypatch):
    def broken():
        raise OSError("index unreadable")
    monkeypatch.setattr(er, "get_repository", broken)

    page = post_sample(web_client())
    assert page.status_code == 200
    assert "temporarily unavailable" in page.text
    assert "index unreadable" not in page.text
    assert "The tenant shall pay a security deposit" in page.text   # Agent 1 clause
    assert "Which party do you represent" in page.text


def test_agent1_page_unchanged_apart_from_new_section(sources):
    """Everything outside the new evidence card renders exactly as before."""
    from starlette.requests import Request
    from app.config import templates

    repo, _ = sources
    intake = agent1()
    request = Request({"type": "http", "method": "GET", "path": "/",
                       "headers": [], "query_string": b"", "app": None})
    template = templates.get_template("intake_result.html")

    old = template.render(request=request, analysis=intake, character_count=10)
    report = er.retrieve_clause_evidence(intake, SAMPLE, mode="demo", repository=repo)
    new = template.render(request=request, analysis=intake, character_count=10,
                          evidence=report)

    card = '<div class="card p-4 mb-3" id="legal-evidence">'
    warning = '<div class="alert alert-warning">'

    assert card not in old and card in new
    old_before, old_after = old.split(warning)
    new_before, new_after = new.split(card)[0], new.split(warning)[1]
    assert new_before.rstrip() == old_before.rstrip()
    assert new_after == old_after
    assert "Section 2: Security deposit and return" in new


def test_retrieval_runs_after_inference_slot_released(sources, fake_qwen, monkeypatch):
    seen = {}
    real = er.retrieve_clause_evidence_safely
    client = web_client()

    def spy(*args, **kwargs):
        seen["active"] = client.app.state.ai_inference_limiter.active
        return real(*args, **kwargs)

    monkeypatch.setattr(intake_route, "retrieve_clause_evidence_safely", spy)
    assert post_sample(client).status_code == 200
    assert seen["active"] == 0


def test_rate_limit_still_applies_with_retrieval(fake_qwen):
    client = TestClient(create_app(SecuritySettings(ai_rate_limit=1)),
                        base_url="https://testserver", client=("127.0.0.1", 50000))
    assert post_sample(client).status_code == 200
    assert post_sample(client).status_code == 429


# ------------------------------------------
# Real demo source in data/ (read-only)
# ------------------------------------------

REAL_DEMO = ROOT / "data/legal_index/330ddd1f-6ba0-4590-b45f-972937a20ab1/current.json"


def _data_fingerprint():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "data").rglob("*")):
        if path.is_file():
            digest.update(str(path).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.mark.skipif(not REAL_DEMO.is_file(), reason="real demo source not present")
def test_real_demo_source_read_only():
    before = _data_fingerprint()
    repo = LegalRepository()          # real data/, read-only use

    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    clauses = by_title(report)

    assert len(report.clauses) == 8
    assert headings(clauses["Security Deposit"])[0] == "Section 4: Security deposit and return"
    assert headings(clauses["Utilities"])[0] == "Section 7: Utilities and shared charges"
    assert headings(clauses["Repairs and Maintenance"])[0] == \
        "Section 8: Repairs, maintenance, and habitability"
    for clause in report.clauses:
        for item in clause.retrieved_evidence:
            section = repo.get_document(item.source_document_id, item.version)[
                "sections"][item.section_index]
            assert item.excerpt in section["content"]
            assert item.is_demo

    verified = er.retrieve_clause_evidence(agent1(), SAMPLE, repository=repo)
    assert all(c.retrieved_evidence == [] for c in verified.clauses)

    assert _data_fingerprint() == before


def test_report_schema_roundtrip(sources):
    repo, _ = sources
    report = er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo", repository=repo)
    assert EvidenceReport.model_validate_json(report.model_dump_json()) == report


# ------------------------------------------
# Phase 2R.1: ranking correction and original agreement
# ------------------------------------------

ORIGINAL = (ROOT / "tests/fixtures/original_8_clause_agreement_RECONSTRUCTED.txt"
            ).read_text(encoding="utf-8")
ORIGINAL_TITLES = [
    "Premises", "Agreement Period", "Monthly Rent", "Security Deposit",
    "Utilities", "Repairs and Maintenance", "Early Termination",
    "Signatures and Witnesses",
]

# Exact section text of the fictional demo law (exported copy), so the
# Phase 2R ranking problem (Parties -> "Tenant termination") is
# reproduced on any machine, without reading data/
DEMO_SECTIONS = json.loads((ROOT / "tests/fixtures/demo_rent_law_sections.json"
                            ).read_text(encoding="utf-8"))


def demo_law_lines():
    lines = []
    for section in DEMO_SECTIONS["sections"]:
        if section["heading"] != "Document introduction":
            lines.append(section["heading"])
        lines.extend(line for line in section["content"].splitlines() if line.strip())
    return lines


@pytest.fixture
def parties_repo(tmp_path):
    repo = LegalRepository(data_dir=tmp_path / "parties")
    add(repo, tmp_path, "parties", demo_law_lines(), title="Demo law copy",
        jurisdiction="BD", agreement_type="house_rent", is_demo=True)
    return repo


def test_parties_clause_prefers_provision_about_parties(parties_repo):
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Parties", exact_text=(
            "This agreement is made between Landlord Rahim Uddin, the owner, "
            "and Tenant Karim Hossain, the occupant.")),
    ])
    report = er.retrieve_clause_evidence(intake, "Dhaka, Bangladesh", mode="demo",
                                         repository=parties_repo)
    found = headings(report.clauses[0])

    assert found[0] == "Section 3: Written agreement and required particulars"
    assert not any(h.startswith("Section 7") for h in found)   # utilities


def test_focus_factor_keeps_ids_quotes_and_status(parties_repo):
    intake = agent1()
    report = er.retrieve_clause_evidence(intake, SAMPLE, mode="demo",
                                         repository=parties_repo)
    for item in (e for c in report.clauses for e in c.retrieved_evidence):
        section = parties_repo.get_document(item.source_document_id, item.version)[
            "sections"][item.section_index]
        assert item.section_heading == section["heading"]
        assert item.excerpt in section["content"]
        assert item.is_demo and item.verification_status == "demo"


def test_terminology_alone_is_never_evidence(tmp_path):
    # Section shares only expansion words ("payment", "receipt") with a
    # rent clause, never the clause's own words -> must not be shown
    repo = LegalRepository(data_dir=tmp_path / "exp")
    add(repo, tmp_path, "exp", [
        "Fictional Expansion Rules",
        "Section 1: Disputes and evidence",
        "(1) Keep every payment receipt and dated photograph as evidence.",
        "Section 2: Unrelated topic",
        "(1) Gardens should be watered weekly.",
        "Section 3: Another topic",
        "(1) Lifts must be inspected yearly.",
        "Section 4: More topics",
        "(1) Noise after midnight is discouraged.",
    ], title="Expansion Rules", jurisdiction="BD", agreement_type="house_rent",
        is_demo=True)
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Monthly Rent", exact_text="BDT 15,000."),
    ])
    report = er.retrieve_clause_evidence(intake, "Bangladesh", mode="demo",
                                         repository=repo)

    assert report.clauses[0].retrieved_evidence == []
    assert report.clauses[0].retrieval_status == "no_relevant_evidence"


def test_original_agreement_all_eight_clauses(sources):
    repo, _ = sources
    intake = agent1(ORIGINAL)
    report = er.retrieve_clause_evidence(intake, ORIGINAL, mode="demo", repository=repo)
    clauses = by_title(report)

    assert [c.title for c in intake.clauses] == ORIGINAL_TITLES
    assert [c.clause_title for c in report.clauses] == ORIGINAL_TITLES
    assert "BDT 15,000" in clauses["Monthly Rent"].clause_exact_text
    assert "BDT 30,000" in clauses["Security Deposit"].clause_exact_text
    # Amounts only: no place is named, so applicability is not asserted
    assert report.jurisdiction_status == "unconfirmed"
    assert headings(clauses["Security Deposit"])[0] == "Section 2: Security deposit and return"
    assert headings(clauses["Utilities"])[0] == "Section 5: Utilities and shared charges"
    assert headings(clauses["Repairs and Maintenance"])[0] == "Section 6: Repairs and maintenance"
    assert clauses["Signatures and Witnesses"].retrieved_evidence == []


@pytest.mark.skipif(not REAL_DEMO.is_file(), reason="real demo source not present")
def test_real_demo_source_rankings_after_correction():
    before = _data_fingerprint()
    repo = LegalRepository()

    sample = by_title(er.retrieve_clause_evidence(agent1(), SAMPLE, mode="demo",
                                                  repository=repo))
    assert headings(sample["Parties"])[0] == \
        "Section 3: Written agreement and required particulars"

    original = by_title(er.retrieve_clause_evidence(agent1(ORIGINAL), ORIGINAL,
                                                    mode="demo", repository=repo))
    assert headings(original["Monthly Rent"]) == ["Section 5: Rent payment and proof"]
    assert headings(original["Security Deposit"])[0] == "Section 4: Security deposit and return"
    assert headings(original["Utilities"]) == ["Section 7: Utilities and shared charges"]
    assert headings(original["Repairs and Maintenance"]) == [
        "Section 8: Repairs, maintenance, and habitability"]
    assert headings(original["Early Termination"])[0] == "Section 10: Tenant termination and notice"
    assert original["Signatures and Witnesses"].retrieved_evidence == []
    assert all(not any(h.startswith("Section 13") or h.startswith("Section 15")
                       for h in headings(c)) for c in original.values())

    verified = er.retrieve_clause_evidence(agent1(ORIGINAL), ORIGINAL, repository=repo)
    assert all(c.retrieved_evidence == [] for c in verified.clauses)
    assert _data_fingerprint() == before
