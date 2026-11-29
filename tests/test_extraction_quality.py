"""
Phase F2.1: extraction quality corrections.

Uses only the REDACTED real-agreement fixtures and the fictional test
agreements. Ollama is mocked; every placeholder identifier below is
fake. The real data/ folder is never written.
"""

import asyncio
import json
import logging
import re

import pytest

import app.agents.intake as intake_agent
from app.routes import intake as intake_route
from app.schemas.intake import ExtractedClause, IntakeResult
from app.services import evidence_retrieval as er
from app.services.agreement_classifier import classify_agreement
from app.services.clarification import (
    DUE_DATE_QUESTION,
    ROLE_QUESTION,
    build_questions,
    contains_identifier,
)
from app.services.clause_recovery import recover_clauses
from app.services.clause_segmentation import segment_agreement
from app.services.legal_repository import LegalRepository
from app.services.llm_client import _parse_response, qwen_response_schema
from tests.test_clause_segmentation import CAR_TITLES, HOUSE_TITLES, fixture_pages
from tests.test_evidence_retrieval import add, demo_law_lines
from tests.test_regression import make_client


def fixture_text(name: str) -> str:
    return "\n\n".join(fixture_pages(name))


def run_agent1(text, qwen: IntakeResult, hint="house_rent") -> IntakeResult:
    async def fake(_text, _hint="unknown"):
        return qwen.model_copy(deep=True)

    original = intake_agent.analyze_with_qwen
    intake_agent.analyze_with_qwen = fake
    try:
        return asyncio.run(intake_agent.run_intake_agent(text, hint))
    finally:
        intake_agent.analyze_with_qwen = original


def full_pipeline(name, qwen: IntakeResult, hint="house_rent"):
    pages = fixture_pages(name)
    text = "\n\n".join(pages)
    intake = run_agent1(text, qwen, hint)
    return recover_clauses(intake, text, segment_agreement(text, pages))


# Account / ID numbers in the redacted fixtures are zero placeholders
CAR_ACCOUNT = "000000000000000"
CAR_PARTIES = ["Mr. Alpha. Bravo Charlie", "Oscar Papa Quebec"]


# ------------------------------------------
# 2. Qwen structured output
# ------------------------------------------

def test_qwen_schema_requires_clauses_and_questions():
    schema = qwen_response_schema()
    assert set(schema["required"]) == {
        "agreement_type", "language", "parties", "user_role",
        "clauses", "clarification_questions",
    }
    # clauses last: a reply cut off by the token limit loses only quotes
    assert list(schema["properties"])[-1] == "clauses"
    assert schema["properties"]["clauses"]["maxItems"] == 8
    # Public model keeps its defaults (other callers unaffected)
    assert IntakeResult(agreement_type="unknown", language="en").clauses == []


def test_truncated_reply_keeps_fields_and_drops_partial_quotes():
    reply = json.dumps({
        "agreement_type": "house_rent", "language": "en",
        "parties": ["Owner", "Tenant"], "user_role": "unknown",
        "clarification_questions": ["When is the rent due?"],
        "clauses": [{"title": "Rent", "exact_text": "x"}],
    })
    cut = reply[: reply.index('"exact_text"') + 15]   # ends inside the quote
    assert not cut.endswith("}]}")

    result = _parse_response(cut)
    assert result.agreement_type == "house_rent"
    assert result.clarification_questions == ["When is the rent due?"]
    assert result.clauses == []


def test_unusable_reply_still_raises():
    with pytest.raises(Exception):
        _parse_response('{"agreement_type": "house_')


def test_model_quotations_never_replace_source_text():
    text = (
        "SERVICE NOTE\nThe provider will clean the office weekly. "
        "Payment is BDT 2,000 per visit."
    )
    qwen = IntakeResult(agreement_type="service", language="en", clauses=[
        ExtractedClause(title="Cleaning", exact_text="The provider will clean the office weekly."),
        ExtractedClause(title="Invented", exact_text="The provider must clean daily."),
    ])
    result = run_agent1(text, qwen, "service")
    assert [c.title for c in result.clauses] == ["Cleaning"]


@pytest.mark.parametrize("name,titles", [
    ("real_house_rent_REDACTED.txt", HOUSE_TITLES),
    ("real_car_rent_REDACTED.txt", CAR_TITLES),
])
def test_qwen_clauses_do_not_disturb_recovered_clauses(name, titles):
    # Qwen now returns (verbatim) clauses of its own: recovery is unchanged
    text = fixture_text(name)
    first_sentence = re.search(r"That the [^.]+\.|The first party [^.]+\.", text).group(0)
    qwen = IntakeResult(
        agreement_type="unknown", language="en",
        clauses=[ExtractedClause(title="Qwen title", exact_text=first_sentence)],
        clarification_questions=["What is the full name of the first party?"],
    )
    final, report = full_pipeline(name, qwen)
    assert report.source == "segmentation"
    assert [c.title for c in final.clauses] == titles
    assert all(" ".join(c.exact_text.split()) in " ".join(
        segment_agreement(text).clauses[i].text.split())
        for i, c in enumerate(final.clauses))


# ------------------------------------------
# 1. Agreement classification
# ------------------------------------------

@pytest.mark.parametrize("model_type", ["unknown", "house_rent", "service"])
def test_vehicle_rental_is_service_whatever_the_model_says(model_type):
    text = fixture_text("real_car_rent_REDACTED.txt")
    assert classify_agreement(text, model_type) == ("service", "document title")


@pytest.mark.parametrize("name,expected", [
    ("real_house_rent_REDACTED.txt", "house_rent"),
    ("fictional_house_rent_8.txt", "house_rent"),
    ("fictional_employment_9.txt", "employment"),
    ("fictional_service_10.txt", "service"),
])
def test_titles_classify_the_evaluated_agreements(name, expected):
    assert classify_agreement(fixture_text(name), "unknown")[0] == expected


def test_classification_without_title():
    body = ("The tenant shall pay the landlord rent for the flat. The tenant "
            "shall keep the premises clean. The landlord repairs the flat.")
    assert classify_agreement(body, "unknown") == ("house_rent", "document wording")
    # Model answer kept when there is no title
    assert classify_agreement(body, "service") == ("service", "model")


def test_classification_keeps_uncertainty():
    assert classify_agreement("Notes about a garden party.", "unknown") == (
        "unknown", "not established")
    # Title naming two types is not decisive
    mixed = "HOUSE AND CAR RENT AGREEMENT\nSome terms."
    assert classify_agreement(mixed, "unknown")[0] == "unknown"


def test_agent1_applies_classification():
    qwen = IntakeResult(agreement_type="unknown", language="en")
    final, _ = full_pipeline("real_car_rent_REDACTED.txt", qwen)
    assert final.agreement_type == "service"


# ------------------------------------------
# 3. Clarification questions
# ------------------------------------------

def test_fabricated_omission_questions_are_dropped():
    text = fixture_text("fictional_employment_9.txt")
    qwen = IntakeResult(
        agreement_type="employment", language="en",
        clarification_questions=[
            "What is the exact salary amount (BDT) for the Employee?",   # stated
            "What is the specific date of the start of employment?",    # stated
            "What is the number of paid annual leave days the Employee is entitled to?",
        ],
    )
    questions = run_agent1(text, qwen, "employment").clarification_questions

    assert questions[0] == ROLE_QUESTION
    assert not any("salary amount" in q or "start of employment" in q for q in questions)
    # Grounded Qwen question kept, attached to its clause
    assert ("Leave and Benefits: What is the number of paid annual leave days "
            "the Employee is entitled to?") in questions
    assert not any("missing details in the" in q for q in questions)


def test_qwen_question_only_attaches_to_its_best_gap():
    # Observed with real Qwen: an overtime-pay question was attached to
    # the leave gap because both mention "paid"
    text = fixture_text("fictional_employment_9.txt")
    qwen = IntakeResult(agreement_type="employment", language="en",
                        clarification_questions=[
        "What is the maximum number of additional working hours allowed during urgent projects?",
        "What is the amount of overtime compensation, if any, and how is it "
        "calculated or paid in the agreement or practice in Bangladesh?",
    ])
    questions = run_agent1(text, qwen, "employment").clarification_questions
    leave = [q for q in questions if q.startswith("Leave and Benefits:")]
    assert len(leave) == 1 and "overtime" not in leave[0]
    assert not any("practice in Bangladesh" in q for q in questions)


def test_stated_gaps_become_specific_questions():
    qwen = IntakeResult(agreement_type="house_rent", language="en")
    questions = run_agent1(fixture_text("fictional_house_rent_8.txt"), qwen).clarification_questions
    assert questions == [
        ROLE_QUESTION,
        'Security Deposit: The agreement says: "This agreement does not specify '
        'when the deposit must be returned." What was agreed on this point?',
        'Utilities: The agreement says: "Water and building service charges are '
        'not specified in this agreement." What was agreed on this point?',
        'Repairs and Maintenance: The agreement says: "Responsibility for minor '
        'plumbing repairs is not specified." What was agreed on this point?',
        'Signatures and Witnesses: The agreement says: "Witness names and '
        'signatures have not been included in this sample." What was agreed on '
        'this point?',
    ]


def test_not_included_in_rent_is_not_an_omission():
    text = ("HOUSE RENT AGREEMENT\n1. Rent\nRent is BDT 9,000 per month, payable "
            "by the 5th day.\n2. Utilities\nElectricity bills are not included in "
            "the rent and are paid by the tenant.\n")
    questions = build_questions([], text, [])
    assert questions == [ROLE_QUESTION]


@pytest.mark.parametrize("name", [
    "real_house_rent_REDACTED.txt", "real_car_rent_REDACTED.txt",
])
def test_real_agreements_ask_for_the_missing_due_date(name):
    qwen = IntakeResult(agreement_type="unknown", language="en")
    final, _ = full_pipeline(name, qwen)
    assert final.clarification_questions == [ROLE_QUESTION, DUE_DATE_QUESTION]


@pytest.mark.parametrize("name", [
    "fictional_house_rent_8.txt", "fictional_employment_9.txt",
    "fictional_service_10.txt",
])
def test_no_due_date_question_when_due_date_is_stated(name):
    qwen = IntakeResult(agreement_type="unknown", language="en")
    questions = run_agent1(fixture_text(name), qwen).clarification_questions
    assert DUE_DATE_QUESTION not in questions


def test_test_notes_and_disclaimers_are_not_gaps():
    qwen = IntakeResult(agreement_type="service", language="en")
    questions = run_agent1(fixture_text("fictional_service_10.txt"), qwen).clarification_questions
    assert not any("deliberately" in q or "TEST NOTE" in q for q in questions)
    assert len(questions) == 12            # role + 11 stated gaps


# ------------------------------------------
# 6. Privacy: identifiers never repeated
# ------------------------------------------

def test_questions_never_repeat_identifiers():
    qwen = IntakeResult(
        agreement_type="unknown", language="en", parties=CAR_PARTIES,
        clarification_questions=[
            f"What is the exact bank account number {CAR_ACCOUNT} for the second party?",
            "What is the full name of the second party (Oscar Papa Quebec)?",
            "Is the mobile number +0000000000000 correct?",
        ],
    )
    final, _ = full_pipeline("real_car_rent_REDACTED.txt", qwen)
    joined = " ".join(final.clarification_questions)

    assert CAR_ACCOUNT not in joined
    assert not any(p in joined for p in CAR_PARTIES)
    assert "+0000" not in joined
    assert not re.search(r"\d{6,}", joined)


def test_identifier_detector():
    assert contains_identifier("Account number 1234 5678 9012")
    assert contains_identifier("Send to someone@example.com")
    assert contains_identifier("What is the NID?")
    assert contains_identifier("Is Kilo Juliet the tenant?", ["Kilo Juliet"])
    assert not contains_identifier("When is the rent of BDT 7,000 due?")


def test_pipeline_logs_contain_no_document_content(caplog, capsys, monkeypatch):
    async def fake(text, hint="unknown"):
        return IntakeResult(agreement_type="unknown", language="en",
                            parties=CAR_PARTIES)

    monkeypatch.setattr(intake_agent, "analyze_with_qwen", fake)
    caplog.set_level(logging.DEBUG)
    text = fixture_text("real_car_rent_REDACTED.txt")
    response = make_client().post(
        "/intake/analyze",
        data={"agreement_type": "house_rent", "agreement_text": text[:6000]},
    )
    assert response.status_code == 200

    logged = caplog.text + capsys.readouterr().out
    for secret in [*CAR_PARTIES, CAR_ACCOUNT, "+0000000000000", "Heath Bank"]:
        assert secret not in logged


def test_failure_log_has_no_model_reply(caplog, monkeypatch):
    async def broken(text, hint="unknown"):
        # ValidationError whose message would contain the reply
        return IntakeResult.model_validate_json(
            '{"agreement_type": "lease", "language": "en", '
            '"parties": ["Oscar Papa Quebec"]}')

    monkeypatch.setattr(intake_agent, "analyze_with_qwen", broken)
    caplog.set_level(logging.DEBUG)
    response = make_client().post(
        "/intake/analyze",
        data={"agreement_type": "house_rent", "agreement_text": "1. Rent\nBDT 5,000."},
    )
    assert response.status_code == 503
    assert "Intake Agent failed (ValidationError)" in caplog.text
    assert "Oscar" not in caplog.text and "lease" not in caplog.text


# ------------------------------------------
# 4. Evidence ranking
# ------------------------------------------

@pytest.fixture
def demo_copy_repo(tmp_path):
    """Temp copy of the demo law INCLUDING its introduction and the
    'FICTIONAL DEMO ... | Page N' footers inside sections."""
    repo = LegalRepository(data_dir=tmp_path / "demo_copy")
    add(repo, tmp_path, "demo_copy", demo_law_lines(), title="Demo law copy",
        jurisdiction="BD", agreement_type="house_rent", is_demo=True)
    return repo


def house_evidence(repo):
    qwen = IntakeResult(agreement_type="house_rent", language="en")
    final, _ = full_pipeline("real_house_rent_REDACTED.txt", qwen)
    report = er.retrieve_clause_evidence(final, fixture_text(
        "real_house_rent_REDACTED.txt"), mode="demo", repository=repo)
    return report, {c.clause_title: [e.section_heading for e in c.retrieved_evidence]
                    for c in report.clauses}


def test_copy_repo_really_contains_intro_and_footers(demo_copy_repo):
    doc = demo_copy_repo.list_documents()[0]
    sections = demo_copy_repo.get_document(doc.document_id)["sections"]
    assert sections[0]["heading"] == "Document introduction"
    assert sum(bool(re.search(r"\|\s*Page \d", s["content"]))
               for s in sections[1:]) >= 3


def test_intro_footers_and_disclaimers_never_shown(demo_copy_repo):
    report, found = house_evidence(demo_copy_repo)
    items = [e for c in report.clauses for e in c.retrieved_evidence]

    assert items
    assert all(e.section_heading != "Document introduction" for e in items)
    for e in items:
        assert "FICTIONAL DEMO" not in e.excerpt
        assert not re.search(r"\|\s*Page \d", e.excerpt)
        section = demo_copy_repo.get_document(e.source_document_id, e.version)[
            "sections"][e.section_index]
        assert e.excerpt in section["content"]        # still verbatim
    assert found["Compliance with local rules"] == ["Section 1: Scope and applicability"]


def test_rent_versus_utilities(demo_copy_repo):
    _, found = house_evidence(demo_copy_repo)
    assert found["Monthly rent"][0] == "Section 5: Rent payment and proof"
    assert not any(h.startswith("Section 7") for h in found["Monthly rent"])
    assert found["Utility payments"][0] == "Section 7: Utilities and shared charges"


def test_advance_rent_versus_security_deposit(demo_copy_repo):
    _, found = house_evidence(demo_copy_repo)
    assert found["Advance rent"] == ["Section 5: Rent payment and proof"]


def test_refundable_advance_still_finds_deposit_section(demo_copy_repo):
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Advance", exact_text=(
            "The tenant pays an advance of two months, refundable as a "
            "security deposit when the tenant vacates.")),
    ])
    report = er.retrieve_clause_evidence(intake, "Dhaka", mode="demo",
                                         repository=demo_copy_repo)
    found = [e.section_heading for e in report.clauses[0].retrieved_evidence]
    assert found[0] == "Section 4: Security deposit and return"


def test_fictional_rent_clause_no_longer_shows_deposit(demo_copy_repo):
    qwen = IntakeResult(agreement_type="house_rent", language="en")
    text = fixture_text("fictional_house_rent_8.txt")
    report = er.retrieve_clause_evidence(run_agent1(text, qwen), text, mode="demo",
                                         repository=demo_copy_repo)
    found = {c.clause_title: [e.section_heading for e in c.retrieved_evidence]
             for c in report.clauses}
    assert found["Monthly Rent"][0] == "Section 5: Rent payment and proof"
    assert not any(h.startswith("Section 4") for h in found["Monthly Rent"])
    assert found["Security Deposit"][0] == "Section 4: Security deposit and return"
    assert found["Utilities"] == ["Section 7: Utilities and shared charges"]


# ------------------------------------------
# 5. Jurisdiction
# ------------------------------------------

def test_noakhali_is_recognised():
    # Redacted real agreement with its address placeholder set to the
    # district the original named
    text = fixture_text("real_house_rent_REDACTED.txt").replace(
        "Golf Hotel, Golf", "Maijdee, Noakhali")
    assert er.detect_agreement_jurisdiction(text) == (
        "BD", "agreement text names 'noakhali'")


@pytest.mark.parametrize("place", [
    "Cox's Bazar", "Chapai Nawabganj", "Jashore", "Moulvibazar", "Feni",
])
def test_other_districts_recognised(place):
    assert er.detect_agreement_jurisdiction(f"House 1, {place}.")[0] == "BD"


def test_jurisdiction_uncertainty_preserved():
    house = fixture_text("real_house_rent_REDACTED.txt")
    code, basis = er.detect_agreement_jurisdiction(house)
    assert code is None and "taka currency" in basis       # redacted: no place
    assert er.detect_agreement_jurisdiction("Flat in Noakhali; signed in Kolkata.")[0] is None
    assert er.detect_agreement_jurisdiction("No place at all.")[0] is None
