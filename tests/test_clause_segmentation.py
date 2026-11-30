"""
Phase F2: real-world agreement extraction reliability.

Uses REDACTED fixtures of the two real agreements (no personal data),
the fictional Tor Lawyer test agreements, and synthetic PDFs that
reproduce the Google Docs renderer's one-word-per-line extraction.
Ollama is mocked; no real document is read.
"""

import asyncio
import logging
import re
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

import app.agents.intake as intake_agent
from app.agents.intake import extract_numbered_clauses
from app.config import SecuritySettings
from app.main import create_app
from app.routes import intake as intake_route
from app.schemas.intake import ExtractedClause, IntakeResult
from app.services import clause_segmentation as cs
from app.services.clause_recovery import recover_clauses
from app.services.clause_segmentation import segment_agreement
from app.services.document_parser import (
    extract_document_text,
    extract_document_text_and_pages,
)
from tests.pdf_fixtures import make_fragmented_pdf
from tests.test_regression import make_pdf


FIXTURES = Path(__file__).resolve().parent / "fixtures"

HOUSE_TITLES = [
    "Monthly rent", "Subletting restriction", "Compliance with local rules",
    "Agreement period and renewal", "Utility payments", "Alterations",
    "Cleanliness", "Minor repairs", "Termination notice", "Dangerous materials",
    "Advance rent", "Signatures and acknowledgment",
]
CAR_TITLES = [
    "Conditions of rent 1: Designated usage",
    "Conditions of rent 2: Designated usage",
    "Conditions of rent 3: Payment to bank account",
    "Conditions of service 1: Driver change notification",
    "Conditions of service 2: Vehicle documents and maintenance",
    "Conditions of service 3: Accident and damage responsibility",
    "Conditions of service 4: Replacement obligation",
    "Conditions of service 5: Termination notice",
    "Conditions of service 6: Agreement validity",
]


def fixture_pages(name: str) -> list[str]:
    body = "\n".join(
        line for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()
        if not line.startswith("# ")
    )
    return body.split("\n<<<PAGE>>>\n")


def segment_fixture(name: str):
    pages = fixture_pages(name)
    text = "\n\n".join(pages)
    return text, pages, segment_agreement(text, pages)


def norm(text: str) -> str:
    return " ".join(cs.clean_text(text).split())


def agent1(text: str, qwen_clauses=None, agreement_type="house_rent") -> IntakeResult:
    """REAL Agent 1 post-processing with Qwen mocked (returns no clauses,
    as observed with the real documents)."""

    async def fake(_text, _hint="unknown"):
        return IntakeResult(agreement_type=agreement_type, language="en",
                            parties=["First Party", "Second Party"],
                            clauses=qwen_clauses or [])

    original = intake_agent.analyze_with_qwen
    intake_agent.analyze_with_qwen = fake
    try:
        return asyncio.run(intake_agent.run_intake_agent(text, agreement_type))
    finally:
        intake_agent.analyze_with_qwen = original


# ------------------------------------------
# Parser: fragmented (one word per line) PDFs
# ------------------------------------------

def test_fragmented_pdf_is_reflowed_into_lines():
    pdf = make_fragmented_pdf([[
        "Conditions of the agreement",
        "  1. That the Tenant shall pay the monthly rent of BDT 9,000",
        "       per month excluding electricity and water.",
        "  2. That the Tenant shall not sublet the premises.",
    ] * 6])
    raw = PdfReader(BytesIO(pdf)).pages[0].extract_text()
    raw_lines = [l for l in raw.splitlines() if l.strip()]
    assert sum(map(len, raw_lines)) / len(raw_lines) < 8      # the defect

    text = extract_document_text(pdf, ".pdf")
    assert "1. That the Tenant shall pay the monthly rent of BDT 9,000" in text
    assert len(text.splitlines()) < 40


def test_normal_pdf_extraction_unchanged():
    lines = ["Fictional agreement", "1. Rent", "The tenant pays rent monthly."]
    pdf = make_pdf(lines)
    expected = PdfReader(BytesIO(pdf)).pages[0].extract_text()

    assert extract_document_text(pdf, ".pdf") == expected.strip()


def test_pages_returned_for_pdfs():
    pdf = make_fragmented_pdf([["  1. That the Tenant shall pay rent."] * 45,
                               ["  2. That the Tenant shall keep it clean."] * 45])
    text, pages = extract_document_text_and_pages(pdf, ".pdf")
    assert len(pages) == 2 and text == "\n\n".join(pages).strip()


# ------------------------------------------
# Acceptance A: real house-rent agreement (redacted)
# ------------------------------------------

def test_house_agreement_twelve_clauses():
    text, pages, seg = segment_fixture("real_house_rent_REDACTED.txt")
    clauses = seg.clauses

    assert [c.title for c in clauses] == HOUSE_TITLES
    assert [c.number for c in clauses] == list(range(1, 13))
    assert "BDT 7,000.00/-" in clauses[0].text
    assert "sub–let" in clauses[1].text
    assert "bye - laws" in clauses[2].text
    assert "extended further" in clauses[3].text
    assert "Electricity & Water" in clauses[4].text
    assert "addition/alteration" in clauses[5].text
    assert "clean & hygienic" in clauses[6].text
    assert "minor repairs" in clauses[7].text
    assert "One month prior notice" in clauses[8].text
    assert "explosive" in clauses[9].text
    assert "advance rent" in clauses[10].text
    assert "read over and understood" in clauses[11].text
    assert [c.page for c in clauses] == [1] * 7 + [2] * 5


def test_house_witness_and_page_markers_are_not_clauses():
    _, _, seg = segment_fixture("real_house_rent_REDACTED.txt")
    all_text = " ".join(c.text for c in seg.clauses)

    assert "Page/02" not in all_text and "Continued" not in all_text
    assert "WITNESS" not in all_text and "Signature:" not in all_text
    kinds = [b.kind for b in seg.details]
    assert kinds.count("page_marker") == 2
    assert "signatures" in kinds and kinds[0] == "preamble"
    # Clause 7 ends before the page break; clause 8 starts after it
    assert seg.clauses[6].text.endswith("nuisance to others.")


# ------------------------------------------
# Acceptance B: real monthly car-rent agreement (redacted)
# ------------------------------------------

def test_car_agreement_nine_conditions_in_two_sets():
    _, _, seg = segment_fixture("real_car_rent_REDACTED.txt")

    assert [c.title for c in seg.clauses] == CAR_TITLES
    assert [c.list_label for c in seg.clauses] == (
        ["Conditions of rent"] * 3 + ["Conditions of service"] * 6)
    assert [c.number for c in seg.clauses] == [1, 2, 3, 1, 2, 3, 4, 5, 6]
    assert seg.contractual_lists == 2
    assert "inform the admin department immediately and provide NID, Driving License." \
        in seg.clauses[3].text                       # wrapped line joined
    assert seg.clauses[8].text == "This agreement will be valid till 30th Jan 2026."


def test_car_details_kept_outside_clauses():
    _, _, seg = segment_fixture("real_car_rent_REDACTED.txt")
    clause_text = " ".join(c.text for c in seg.clauses)
    blocks = {(b.kind, b.label): b for b in seg.details}

    for vehicle in ("Details of the vehicle 01", "Details of the vehicle 02"):
        block = blocks[("attributes", vehicle)]
        assert len(block.lines) == 7
        assert any("Chassis number" in l for l in block.lines)
    bank = blocks[("attributes", "Bank details")]
    assert len(bank.lines) == 4 and any("Account number" in l for l in bank.lines)

    chart = blocks[("table", "Rent Chart")]
    chart_text = " ".join(chart.lines)
    for term in ("Monthly Rent 50,000 BDT 42,000 BDT", "CNG Per KM", "Octane Per KM",
                 "Starting Fuel", "Tour allowance"):
        assert term in chart_text

    assert any(b.kind == "signatures" for b in seg.details)
    for private in ("Account number", "Chassis number", "Engine number", "Rent Chart"):
        assert private not in clause_text


# ------------------------------------------
# End-to-end through the fragmented-PDF path
# ------------------------------------------

@pytest.mark.parametrize("fixture, titles", [
    ("real_house_rent_REDACTED.txt", HOUSE_TITLES),
    ("real_car_rent_REDACTED.txt", CAR_TITLES),
])
def test_fragmented_pdf_round_trip(fixture, titles):
    pdf = make_fragmented_pdf([p.splitlines() for p in fixture_pages(fixture)])
    text, pages = extract_document_text_and_pages(pdf, ".pdf")
    seg = segment_agreement(text, pages)

    assert [c.title for c in seg.clauses] == titles
    assert extract_numbered_clauses(text) != []       # text is now readable
    assert {c.page for c in seg.clauses} == {1, 2}


# ------------------------------------------
# Fictional agreements: unchanged results
# ------------------------------------------

@pytest.mark.parametrize("fixture, count", [
    ("fictional_house_rent_8.txt", 8),
    ("fictional_employment_9.txt", 9),
    ("fictional_service_10.txt", 10),
])
def test_fictional_agreements_keep_agent1_result(fixture, count):
    text, pages, seg = segment_fixture(fixture)
    intake = agent1(text)
    before = intake.model_dump()

    updated, report = recover_clauses(intake, text, seg)

    assert len(seg.clauses) == count
    assert [c.title for c in seg.clauses] == [c.title for c in intake.clauses]
    assert report.source == "agent1" and not report.incomplete
    assert updated is intake and updated.model_dump() == before
    assert all(p is not None for p in report.clause_pages)


# ------------------------------------------
# Source grounding and lost text
# ------------------------------------------

ALL_FIXTURES = [
    "real_house_rent_REDACTED.txt", "real_car_rent_REDACTED.txt",
    "fictional_house_rent_8.txt", "fictional_employment_9.txt",
    "fictional_service_10.txt",
]


@pytest.mark.parametrize("fixture", ALL_FIXTURES)
def test_clause_text_is_always_source_text(fixture):
    text, _, seg = segment_fixture(fixture)
    source = norm(text)
    for clause in seg.clauses:
        assert clause.text and clause.text in source
        if not clause.title_is_generated:
            assert clause.title in source


@pytest.mark.parametrize("fixture", ["real_house_rent_REDACTED.txt",
                                     "real_car_rent_REDACTED.txt"])
def test_no_source_line_is_lost(fixture):
    text, _, seg = segment_fixture(fixture)
    kept = " ".join(
        [c.text for c in seg.clauses]
        + [c.list_label or "" for c in seg.clauses]
        + [l for b in seg.details for l in b.lines]
        + [b.label or "" for b in seg.details]
    )
    kept = norm(kept)
    def variants(line):
        # list headings are kept without their trailing ":" / ":-"
        bare = re.sub(r"\s*:\s*-?\s*$", "", line)
        return {norm(line), norm(bare), norm(re.sub(r"^\s*\d{1,2}\.\s*", "", line))}

    missing = [
        line for line in text.splitlines()
        if line.strip() and not any(v in kept for v in variants(line))
    ]
    assert missing == []


# ------------------------------------------
# Formatting edge cases (synthetic, fictional)
# ------------------------------------------

def titles_of(text):
    return [c.title for c in segment_agreement(text).clauses]


def test_zero_width_spaces_after_numbers():
    text = ("Terms\n1.​That the tenant shall pay rent monthly.\n"
            "2.​​That the tenant shall keep the flat clean.\n")
    seg = segment_agreement(text)
    assert len(seg.clauses) == 2
    assert "​" not in seg.clauses[0].text
    assert seg.clauses[0].text == "That the tenant shall pay rent monthly."


def test_number_on_its_own_line():
    text = ("Terms\n1.\nThat the tenant shall pay rent monthly.\n\n"
            "2.\nThat the tenant shall not sublet the flat.\n")
    seg = segment_agreement(text)
    assert [c.text for c in seg.clauses] == [
        "That the tenant shall pay rent monthly.",
        "That the tenant shall not sublet the flat.",
    ]


def test_nested_numbering_stays_in_parent_clause():
    text = ("1. Payment\nThe tenant shall pay rent.\n1.1 Rent is due monthly.\n"
            "(a) by bank transfer;\n(b) with a receipt.\n"
            "2. Repairs\nThe landlord shall repair the roof.\n")
    seg = segment_agreement(text)
    assert [c.title for c in seg.clauses] == ["Payment", "Repairs"]
    assert "(b) with a receipt." in seg.clauses[0].text


def test_repeated_numbering_and_attribute_lists():
    text = (
        "Property details:\n  1. Address : Road 1\n  2. Floor : 3\n"
        "Conditions:\n  1. The tenant shall pay rent on time.\n"
        "  2. The tenant shall not sublet the flat.\n"
        "Owner obligations:\n  1. The owner shall repair the roof within 7 days.\n"
    )
    seg = segment_agreement(text)
    assert len(seg.clauses) == 3
    assert [c.list_label for c in seg.clauses] == ["Conditions", "Conditions", "Owner obligations"]
    assert any(b.kind == "attributes" and b.label == "Property details" for b in seg.details)


def test_page_break_inside_a_clause():
    text = (
        "Conditions\n\n"
        "     1. That the tenant shall pay the monthly rent before the fifth day\n"
        "          of each month to the owner.\n\n"
        "                                        Continued Page/02\n\n"
        "                                        Page/02\n\n"
        "          The owner shall issue a receipt.\n\n"
        "     2. That the tenant shall keep the premises clean.\n"
    )
    seg = segment_agreement(text)
    assert len(seg.clauses) == 2
    assert seg.clauses[0].text.endswith("The owner shall issue a receipt.")
    assert "Page/02" not in seg.clauses[0].text


def test_page_marker_directly_inside_a_clause():
    # Footer/header lines with no blank lines around them
    text = (
        "Conditions\n"
        "     1. That the tenant shall pay the monthly rent before the fifth day\n"
        "                                        Continued Page/02\n"
        "                                        Page/02\n"
        "          of each month to the owner.\n"
        "     2. That the tenant shall keep the premises clean.\n"
    )
    seg = segment_agreement(text)
    assert seg.clauses[0].text == (
        "That the tenant shall pay the monthly rent before the fifth day "
        "of each month to the owner.")


def test_mostly_attribute_list_is_not_contractual():
    text = (
        "Account details:\n"
        "  1. Account name : Example Name\n"
        "  2. Account number : 0000\n"
        "  3. Routing number : 0000\n"
        "  4. The amount shall be paid monthly into this account.\n"
        "Conditions:\n"
        "  1. The tenant shall pay rent on time.\n"
        "  2. The tenant shall not sublet the flat.\n"
    )
    seg = segment_agreement(text)
    assert [c.list_label for c in seg.clauses] == ["Conditions", "Conditions"]
    assert any(b.label == "Account details" for b in seg.details)


def test_tables_are_not_clauses():
    text = ("1. Rent\nThe tenant shall pay the rent in the chart below.\n"
            "2. Notice\nEither party may terminate with 30 days notice.\n\n"
            "Rent Chart\nMonthly Rent 50,000 BDT 42,000 BDT\nPer KM 9.50 BDT 8.50 BDT\n")
    seg = segment_agreement(text)
    assert len(seg.clauses) == 2
    assert "50,000" not in " ".join(c.text for c in seg.clauses)
    assert any(b.kind == "table" for b in seg.details)


def test_more_than_eight_clauses():
    text = "\n".join(f"{n}. That the tenant shall comply with rule number {n} of the house."
                     for n in range(1, 16))
    assert len(segment_agreement(text).clauses) == 15


def test_bangla_digit_markers():
    text = ("১. That the tenant shall pay rent monthly.\n"
            "২. That the tenant shall keep the flat clean.\n")
    assert len(segment_agreement(text).clauses) == 2


def test_markdown_and_unnumbered_headings():
    md = "## Rent\nThe tenant shall pay rent monthly.\n## Repairs\nThe owner shall repair the roof.\n"
    assert titles_of(md) == ["Rent", "Repairs"]
    caps = ("RENTAL AGREEMENT\nThis agreement is between A and B.\n"
            "RENT:\nThe tenant shall pay rent monthly.\n"
            "REPAIRS:\nThe owner shall repair the roof.\n")
    assert titles_of(caps) == ["RENT", "REPAIRS"]


def test_prose_without_structure_gives_no_clauses():
    seg = segment_agreement("This is a letter.\nIt has no numbered terms at all.")
    assert seg.clauses == [] and seg.method == "none"


def test_duplicate_items_removed():
    text = ("Conditions\n1. That the tenant shall pay rent monthly.\n"
            "2. That the tenant shall pay rent monthly.\n"
            "3. That the tenant shall keep the flat clean.\n")
    assert len(segment_agreement(text).clauses) == 2


# ------------------------------------------
# Recovery policy
# ------------------------------------------

def test_recovery_replaces_empty_agent1_result():
    text, pages, seg = segment_fixture("real_house_rent_REDACTED.txt")
    intake = IntakeResult(agreement_type="house_rent", language="en",
                          parties=["Owner", "Tenant"],
                          clarification_questions=["Which party do you represent in this agreement?"])
    before = intake.model_dump()

    updated, report = recover_clauses(intake, text, seg)

    assert report.source == "segmentation" and report.final_clause_count == 12
    assert [c.title for c in updated.clauses] == HOUSE_TITLES
    assert updated.parties == ["Owner", "Tenant"]
    assert updated.clarification_questions[0] == "Which party do you represent in this agreement?"
    assert intake.model_dump() == before                 # input not mutated


def test_recovery_replaces_wrong_numbered_extraction():
    # On the readable text Agent 1's simple rule finds partial lines
    text, pages, seg = segment_fixture("real_car_rent_REDACTED.txt")
    intake = agent1(text, agreement_type="service")
    assert [c.title for c in intake.clauses] != CAR_TITLES

    updated, report = recover_clauses(intake, text, seg)
    assert report.source == "segmentation"
    assert [c.title for c in updated.clauses] == CAR_TITLES


def test_missing_detail_questions_rebuilt():
    text = ("Conditions\n1. That the tenant shall pay a deposit; the amount is not specified.\n"
            "2. That the tenant shall keep the flat clean.\n")
    intake = IntakeResult(agreement_type="house_rent", language="en", clarification_questions=[
        "Which party do you represent in this agreement?",
        "Could you clarify the missing details in the 'Old' clause?"])
    updated, _ = recover_clauses(intake, text, segment_agreement(text))

    assert [c.title for c in updated.clauses] == ["Security deposit", "Cleanliness"]
    # F2.1: generic per-clause question replaced by a source-grounded one,
    # re-attached to the recovered clause title
    assert updated.clarification_questions == [
        "Which party do you represent in this agreement?",
        "Security deposit: The agreement says: \"That the tenant shall pay a "
        "deposit; the amount is not specified.\" What was agreed on this point?",
    ]


def test_generated_label_fallback_is_tidy():
    label = cs.descriptive_label("That the courier shall deliver parcels daily.")
    assert label == "Courier shall deliver parcels daily"


def test_qwen_quotes_kept_when_no_structure():
    text = "The tenant pays rent monthly and keeps the flat clean."
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Rent", exact_text="The tenant pays rent monthly")])
    updated, report = recover_clauses(intake, text, segment_agreement(text))
    assert report.source == "qwen" and updated is intake


def test_nothing_found_is_reported_incomplete():
    text = "Just a short note with no agreement terms."
    intake = IntakeResult(agreement_type="unknown", language="en", parties=["A"])
    updated, report = recover_clauses(intake, text, segment_agreement(text))
    assert report.incomplete and report.source == "none"
    assert updated.parties == ["A"] and updated.clauses == []


# ------------------------------------------
# Web flow (Ollama mocked to behave like the real model: no clauses)
# ------------------------------------------

@pytest.fixture
def qwen_without_clauses(monkeypatch):
    async def fake(_text, _hint="unknown"):
        return IntakeResult(agreement_type="house_rent", language="en",
                            parties=["Owner", "Tenant"])
    monkeypatch.setattr(intake_agent, "analyze_with_qwen", fake)


def client():
    return TestClient(create_app(SecuritySettings()), base_url="https://testserver",
                      client=("127.0.0.1", 50000))


def upload(c, pdf):
    return c.post("/intake/analyze", data={"agreement_type": "house_rent"},
                  files={"document": ("agreement.pdf", pdf, "application/pdf")})


def test_web_fragmented_house_pdf(qwen_without_clauses, caplog):
    pdf = make_fragmented_pdf([p.splitlines() for p in fixture_pages("real_house_rent_REDACTED.txt")])
    with caplog.at_level(logging.DEBUG):
        page = upload(client(), pdf)

    assert page.status_code == 200
    html = page.text
    for title in HOUSE_TITLES:
        assert title in html
    assert "(page 2)" in html
    assert 'id="clause-recovery"' in html
    assert 'id="document-details"' in html
    assert "Retrieved Legal Evidence" in html
    assert html.count("matching source") == 12                # retrieval got 12
    assert "Extraction incomplete" not in html
    # No document content in logs
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "Tenant/Lessee" not in logged and "7,000" not in logged


def test_web_fragmented_car_pdf(qwen_without_clauses):
    pdf = make_fragmented_pdf([p.splitlines() for p in fixture_pages("real_car_rent_REDACTED.txt")])
    html = upload(client(), pdf).text

    for title in CAR_TITLES:
        assert title in html
    assert "Rent Chart" in html and "Details of the vehicle 01" in html
    assert html.count("matching source") == 9


def test_web_incomplete_warning(qwen_without_clauses):
    page = client().post("/intake/analyze", data={
        "agreement_type": "house_rent",
        "agreement_text": "A short note between Owner and Tenant without any terms.",
    })
    assert page.status_code == 200
    assert 'id="extraction-incomplete"' in page.text
    assert "Owner" in page.text                                  # parties kept
    assert "No clauses were available for evidence retrieval." in page.text


def test_web_recovery_failure_keeps_agent1(qwen_without_clauses, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("segmentation bug")
    monkeypatch.setattr(intake_route, "segment_agreement", broken)

    text = "\n\n".join(fixture_pages("fictional_house_rent_8.txt"))
    page = client().post("/intake/analyze", data={"agreement_type": "house_rent",
                                                  "agreement_text": text})
    assert page.status_code == 200
    assert "Premises" in page.text and "segmentation bug" not in page.text
