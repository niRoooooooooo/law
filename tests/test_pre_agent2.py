"""
Final pre-Agent 2 phase: multi-category sources, provenance, duplicate /
conflict / amendment handling, multilingual query preparation, the
Agent 2 input interface, the legal PDF page limit and end-to-end
retrieval against TEMPORARY COPIES of the uploaded legal sources.

No test calls a real model (conftest blocks it; fakes are injected)
and no test writes to the real data/ folder.
"""

import asyncio
import json
import shutil
import time
import tracemalloc
from pathlib import Path

import pytest

from app.routes import intake as intake_route
from app.routes import legal_sources as legal_sources_route
from app.schemas.intake import ExtractedClause, IntakeResult
from app.schemas.legal_source import LegalSourceCreate, LegalSourceRecord
from app.services import document_parser
from app.services import evidence_retrieval as er
from app.services import legal_ingestion as li
from app.services import query_preparation as qp
from app.services import review_pipeline
from app.services.ai_limits import ConcurrencyLimiter
from app.services.law_search import search_legal_sections
from app.services.legal_repository import LegalRepository
from tests import retrieval_benchmark
from tests.test_evidence_retrieval import make_docx
from tests.test_legal_source_management import (
    KEY,
    make_pdf_pages,
    real_data_fingerprint,
    set_verified,
)
from tests.test_security import make_client


ROOT = Path(__file__).resolve().parent.parent
REAL_DATA = ROOT / "data"


@pytest.fixture(scope="module", autouse=True)
def real_data_untouched():
    before = real_data_fingerprint()
    yield
    assert real_data_fingerprint() == before


@pytest.fixture
def repo(tmp_path):
    return LegalRepository(data_dir=tmp_path / "repo")


def add(repo, tmp_path, name, lines, **meta):
    path = tmp_path / f"{name}.docx"
    path.write_bytes(make_docx(lines))
    defaults = dict(title=f"Fictional {name}", jurisdiction="BD",
                    agreement_type="house_rent", is_demo=True)
    defaults.update(meta)
    return repo.add_document(path, LegalSourceCreate(**defaults)).document_id


def intake(agreement_type, *clauses, language="en"):
    return IntakeResult(
        agreement_type=agreement_type, language=language,
        clauses=[ExtractedClause(title=t, exact_text=x) for t, x in clauses])


def retrieve(repo, agreement_type, *clauses, mode="demo", prepared=None, limit=3):
    report = er.retrieve_clause_evidence(
        intake(agreement_type, *clauses), "Dhaka, Bangladesh", mode=mode,
        jurisdiction="BD", repository=repo, per_clause_limit=limit,
        prepared_queries=prepared)
    return report


def items_of(report):
    return [i for c in report.clauses for i in c.retrieved_evidence]


# Fictional Acts --------------------------------------------------------
# Layout as in the uploaded Acts: "N. Title.—" with the provision text on
# the following lines (L2 keeps text printed on the heading line in
# section_heading only; see the final report)

TENANCY = [
    "THE FICTIONAL TENANCY ACT, 2030",
    "Act No. 7 of 2030",
    "1. Short title.\u2014",
    "This Act may be called the Fictional Tenancy Act, 2030.",
    "2. Security deposit.\u2014",
    "(1) A landlord shall not demand a security deposit exceeding one "
    "month's rent.",
    "(2) The deposit shall be refunded within thirty days after the tenant "
    "vacates the premises.",
    "3. Rent receipt.\u2014",
    "The landlord shall give the tenant a signed receipt for every payment "
    "of rent.",
]
TENANCY_TRANSLATION = [
    "Fictional Tenancy Act, 2030",
    "Act No. VII of 2030",
    "Unofficial translation - selected provisions only",
    *TENANCY[4:],
]
TENANCY_OTHER_WORDING = [
    "Fictional Tenancy Act, 2030",
    "Act No. 7 of 2030",
    "Unofficial translation - selected provisions only",
    "2. Deposit by tenant.\u2014",
    "A landlord may take a security deposit of up to three months' rent, "
    "which is not refundable when the tenant vacates.",
    "3. Receipts.\u2014",
    "Receipts for rent are to be given when asked for.",
]
LABOUR = [
    "THE FICTIONAL WORKERS ACT, 2031",
    "Act No. 9 of 2031",
    "3. Probation.\u2014",
    "(1) The period of probation for a worker shall be three months, after "
    "which the worker shall be confirmed.",
    "4. Service book.\u2014",
    "The employer shall keep a service book for every worker.",
]
LABOUR_AMENDMENT = [
    "THE FICTIONAL WORKERS (AMENDMENT) ACT, 2032",
    "Act No. 2 of 2032",
    "1. Short title.\u2014",
    "This Act may be called the Fictional Workers (Amendment) Act, 2032.",
    "4. Amendment of section 3 of Act No. 9 of 2031.\u2014",
    "In section 3 of the said Act, for the words \"three months\" relating to "
    "probation of a worker, the words \"six months\" shall be substituted.",
]


# ------------------------------------------
# Multiple agreement categories
# ------------------------------------------

def test_source_with_several_categories_serves_each(repo, tmp_path):
    document_id = add(repo, tmp_path, "tenancy", TENANCY,
                      agreement_types=["house_rent", "service"])
    record = repo.list_documents()[0]
    assert record.agreement_types == ["house_rent", "service"]
    clause = ("Security deposit", "The tenant pays a security deposit refunded "
              "after the tenant vacates.")
    for kind in ("house_rent", "service"):
        found = items_of(retrieve(repo, kind, clause))
        assert found and found[0].source_document_id == document_id
        assert found[0].agreement_categories == ["house_rent", "service"]
    assert items_of(retrieve(repo, "employment", clause)) == []
    assert {r["document_id"] for r in search_legal_sections(
        "deposit", "BD", "service", mode="demo", repository=repo)} == {document_id}
    # One file and one index, whatever the number of categories
    assert len(list((repo.index_dir / document_id).glob("v*.json"))) == 1


def test_legacy_single_category_record_still_works(repo, tmp_path):
    document_id = add(repo, tmp_path, "tenancy", TENANCY)
    path = repo.index_dir / document_id / "v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["source"].pop("agreement_types")          # index written before
    path.write_text(json.dumps(data), encoding="utf-8")
    assert repo.get_document(document_id)["source"]["agreement_types"] == [
        "house_rent"]
    assert repo.list_documents()[0].agreement_types == ["house_rent"]
    assert items_of(retrieve(repo, "house_rent", (
        "Security deposit", "The tenant pays a security deposit.")))
    assert LegalSourceRecord.model_validate({
        "title": "Old", "jurisdiction": "BD", "agreement_type": "service",
        "original_filename": "a.pdf", "stored_path": "x"}).agreement_types == [
        "service"]


def test_category_schema_validation():
    record = LegalSourceCreate(title="Act", jurisdiction="BD",
                               agreement_type="service",
                               agreement_types=["house_rent", "service"])
    assert record.agreement_types == ["service", "house_rent"]   # primary first
    with pytest.raises(ValueError):
        LegalSourceCreate(title="Act", jurisdiction="BD", agreement_type="service",
                          agreement_types=["vehicle"])
    with pytest.raises(ValueError):
        LegalSourceCreate(title="Act", jurisdiction="BD", agreement_type="service",
                          official_source_url="http://insecure.example")


@pytest.fixture
def client(repo, monkeypatch):
    monkeypatch.setattr(legal_sources_route, "repository", repo)
    return make_client()


def test_upload_and_metadata_routes_accept_categories(repo, client, tmp_path):
    response = client.post("/admin/legal-sources/", headers=KEY, data={
        "title": "Fictional Tenancy Act", "jurisdiction": "BD",
        "agreement_type": "house_rent", "is_demo": "true",
        "agreement_types": ["house_rent", "employment"]},
        files={"file": ("t.docx", make_docx(TENANCY))})
    assert response.status_code == 200, response.text
    doc = response.json()["document"]
    assert doc["agreement_types"] == ["house_rent", "employment"]
    document_id = doc["document_id"]

    listed = client.get("/admin/legal-sources/?agreement_type=employment",
                        headers=KEY).json()
    assert listed["total"] == 1

    base = {"title": "Fictional Tenancy Act", "agreement_type": "service",
            "expected_title": "Fictional Tenancy Act",
            "expected_agreement_type": "house_rent", "confirm": True}
    url = f"/admin/legal-sources/{document_id}/metadata"
    for bad in (["house_rent"], ["service", "service"], ["service", "vehicle"], []):
        assert client.post(url, headers=KEY,
                           json={**base, "agreement_types": bad}).status_code == 422
    ok = client.post(url, headers=KEY, json={
        **base, "agreement_types": ["service", "house_rent", "employment"]})
    assert ok.status_code == 200, ok.text
    assert ok.json()["document"]["agreement_types"] == [
        "service", "house_rent", "employment"]
    assert ok.json()["document"]["indexed_agreement_types"] == [
        "house_rent", "employment"]
    # Index file untouched; replacement keeps the categories
    repo.replace_document(document_id, _write(tmp_path, "t2.docx", TENANCY))
    assert repo.get_document(document_id)["source"]["agreement_types"] == [
        "service", "house_rent", "employment"]

    # Upload without categories still works (single category)
    legacy = client.post("/admin/legal-sources/", headers=KEY, data={
        "title": "Fictional Rules", "jurisdiction": "BD",
        "agreement_type": "service", "is_demo": "true"},
        files={"file": ("r.docx", make_docx(TENANCY))})
    assert legacy.json()["document"]["agreement_types"] == ["service"]


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_bytes(make_docx(lines))
    return path


# ------------------------------------------
# Provenance
# ------------------------------------------

def test_evidence_carries_provenance_without_guessing(repo, tmp_path):
    document_id = add(repo, tmp_path, "tenancy", TENANCY)
    item = items_of(retrieve(repo, "house_rent", (
        "Security deposit", "The landlord demands a security deposit.")))[0]
    assert item.source_document_id == document_id
    assert item.act_number == "Act No. 7 of 2030"
    assert item.act_year == 2030
    assert item.section_number == "2"
    assert item.document_language == "en"
    assert item.document_role == "principal_or_unspecified"
    assert item.coverage is None                # not stated -> unknown
    assert item.official_source_url is None     # unknown -> not invented
    assert item.section_id.startswith(f"{document_id}:v1:s")
    assert item.jurisdiction == "BD" and item.version == 1


def test_act_identity_is_read_from_document_text():
    assert er.act_identity("Act No. I of 2001", None) == ("act-1-2001", 2001)
    assert er.act_identity("Act No. 1 of 2001", None) == ("act-1-2001", 2001)
    assert er.act_identity(None, "THE CONTRACT ACT, 1872") == (
        "title-contract act-1872", 1872)
    assert er.act_identity(None, "Some Rules") == (None, None)


# ------------------------------------------
# Duplicates, conflicts, amendments
# ------------------------------------------

DEPOSIT = ("Security deposit", "The landlord demands a security deposit of "
           "three months' rent, refunded after the tenant vacates.")


@pytest.mark.parametrize("translation_first", [True, False])
def test_equivalent_editions_shown_once_preferring_reliable_source(
        repo, tmp_path, translation_first):
    """Upload order must not decide which edition is preferred."""
    order = [("translation", TENANCY_TRANSLATION), ("edition", TENANCY)]
    if not translation_first:
        order.reverse()
    ids = {name: add(repo, tmp_path, name, lines) for name, lines in order}

    found = items_of(retrieve(repo, "house_rent", DEPOSIT))
    sections = [(i.source_document_id, i.section_number) for i in found]
    assert len(sections) == len(set(i.section_number for i in found))
    deposit = next(i for i in found if i.section_number == "2")
    assert deposit.source_document_id == ids["edition"]
    assert [ref["document_id"] for ref in deposit.equivalent_sources] == [
        ids["translation"]]
    assert deposit.equivalent_sources[0]["text_status"] == "unofficial_translation"


def test_verified_status_outranks_text_status_for_equivalent_text(repo, tmp_path):
    edition = add(repo, tmp_path, "edition", TENANCY, is_demo=False)
    translation = add(repo, tmp_path, "translation", TENANCY_TRANSLATION,
                      is_demo=False)
    set_verified(repo, translation)
    set_verified(repo, edition)
    found = items_of(retrieve(repo, "house_rent", DEPOSIT, mode="verified"))
    deposit = next(i for i in found if i.section_number == "2")
    assert deposit.source_document_id == edition
    # pending vs verified: the verified one is preferred even if translated
    other_repo = LegalRepository(data_dir=tmp_path / "repo2")
    edition2 = add(other_repo, tmp_path, "edition2", TENANCY, is_demo=False)
    translation2 = add(other_repo, tmp_path, "translation2",
                       TENANCY_TRANSLATION, is_demo=False)
    set_verified(other_repo, translation2)
    found = items_of(retrieve(other_repo, "house_rent", DEPOSIT, mode="verified"))
    assert {i.source_document_id for i in found} == {translation2}  # no fallback
    assert all(ref["document_id"] != edition2
               for i in found for ref in i.equivalent_sources)


def test_different_wording_is_kept_with_conflict_warning(repo, tmp_path):
    edition = add(repo, tmp_path, "edition", TENANCY)
    other = add(repo, tmp_path, "other", TENANCY_OTHER_WORDING)
    found = items_of(retrieve(repo, "house_rent", DEPOSIT, limit=5))
    by_doc = {i.source_document_id: i for i in found if i.section_number == "2"}
    assert set(by_doc) == {edition, other}         # neither discarded
    for document_id, item in by_doc.items():
        assert item.overlapping_sources, document_id
        assert item.overlapping_sources[0]["similarity"] < er.EQUIVALENT_SIMILARITY
        assert any("different wording" in w and "different section title" in w
                   for w in item.conflict_warnings)


def test_counterpart_not_retrieved_is_still_reported(repo, tmp_path):
    edition = add(repo, tmp_path, "edition", TENANCY)
    add(repo, tmp_path, "other", TENANCY_OTHER_WORDING)
    found = items_of(retrieve(repo, "house_rent", DEPOSIT, limit=1))
    assert len(found) == 1
    assert found[0].overlapping_sources
    assert found[0].overlapping_sources[0]["also_retrieved"] is False


def test_identical_upload_is_attributed_not_silently_dropped(repo, tmp_path):
    first = add(repo, tmp_path, "first", TENANCY)
    second = add(repo, tmp_path, "second", TENANCY)
    found = items_of(retrieve(repo, "house_rent", DEPOSIT))
    deposit = [i for i in found if i.section_number == "2"]
    assert len(deposit) == 1
    refs = {r["document_id"] for r in deposit[0].equivalent_sources}
    assert {deposit[0].source_document_id} | refs == {first, second}


def test_amendment_instructions_are_linked_and_labelled(repo, tmp_path):
    principal = add(repo, tmp_path, "workers", LABOUR, agreement_type="employment")
    amending = add(repo, tmp_path, "amendment", LABOUR_AMENDMENT,
                   agreement_type="employment")
    found = items_of(retrieve(repo, "employment", (
        "Probation", "The worker shall complete a probation period of six "
        "months before confirmation."), limit=5))
    by_doc = {i.source_document_id: i for i in found}
    assert set(by_doc) == {principal, amending}

    base = by_doc[principal]
    assert base.provision_type == "statutory_text"
    assert [r["document_id"] for r in base.amended_by] == [amending]
    assert any("may be outdated" in w and "not determined" in w
               for w in base.conflict_warnings)

    change = by_doc[amending]
    assert change.provision_type == "amendment_instruction"
    assert change.amends == {"section": "3", "act": "Act No. 9 of 2031"}
    assert change.amended_provision["document_id"] == principal
    assert change.section_number == "4"            # amending Act's own number
    assert change.act_number == "Act No. 2 of 2032"
    assert change.document_role == "amending_act"
    assert any("amendment instruction" in w for w in change.conflict_warnings)


# ------------------------------------------
# Query preparation (Bangla / mixed)
# ------------------------------------------

def test_language_glossary_and_preserved_facts():
    text = ("ভাড়াটিয়া বাড়িওয়ালাকে ৩ মাসের অগ্রিম ভাড়া ও ১০,০০০ টাকা জামানত "
            "দেবেন। যদি ভাড়া বকেয়া থাকে তবে জামানত ফেরত দেওয়া হবে না।")
    assert qp.clause_language(text) == "bn"
    assert qp.clause_language("Tenant pays ৫০০০ টাকা জামানত deposit") == "mixed"
    assert qp.clause_language("Tenant pays rent") == "en"
    terms = qp.glossary_terms(text)
    for term in ("tenant", "landlord", "advance", "rent", "security", "deposit",
                 "arrears"):
        assert term in terms
    facts = qp.preserved_facts(text)
    assert "3 মাস" in facts and "10,000 টাকা" in facts
    assert qp.has_negation(text) and qp.has_condition(text)
    assert not qp.has_negation("The tenant pays rent monthly.")


def test_english_clause_is_searched_unchanged():
    prep = qp.prepare_offline("Security deposit", "The tenant pays a deposit.")
    assert prep.clause_language == "en"
    assert prep.translation_status == "not_needed"
    assert qp.search_text_for("Security deposit", "x", prep) == (
        "Security deposit", "x")


def bangla_intake(count=1):
    return intake("house_rent", *[
        ("জামানত", f"ভাড়াটিয়া {n + 1} মাসের ভাড়ার সমান জামানত দেবেন।")
        for n in range(count)], language="bn")


def fake_translator(calls, reply=None):
    async def translate(batch):
        calls.append([item["id"] for item in batch])
        if reply is not None:
            return reply
        return json.dumps({"clauses": [{
            "id": item["id"], "english_title": "Security deposit",
            "english": "The tenant shall give a security deposit equal to "
                       + item["text"].split()[1].translate(qp._BN_DIGITS)
                       + " months' rent.",
            "legal_terms": ["security deposit", "rent", "ভাড়া", "x" * 80],
        } for item in batch]})
    return translate


def test_translation_is_batched_validated_and_never_replaces_original():
    calls = []
    result = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(10), "", translate=True,
        translator=fake_translator(calls)))
    assert [len(batch) for batch in calls] == [8, 2]     # batched, not per clause
    assert result.llm_calls == 2
    prep = result.clauses["clause-1"]
    assert prep.translation_status == "translated"
    assert prep.translated_terms == ["security deposit", "rent"]  # invalid dropped
    assert prep.cross_language_search and not prep.warnings
    title, text = qp.search_text_for("জামানত", "মূল বাক্য", prep)
    assert text.startswith("মূল বাক্য") and "security deposit" in text


def test_translation_number_loss_is_warned():
    calls = []
    reply = json.dumps({"clauses": [{"id": "clause-1", "english_title": "Deposit",
                                     "english": "The tenant gives a deposit.",
                                     "legal_terms": ["deposit"]}]})
    result = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(1), "", translate=True, translator=fake_translator(calls, reply)))
    assert any("did not reproduce every number" in w
               for w in result.clauses["clause-1"].warnings)


@pytest.mark.parametrize("reply", [
    "not json",
    json.dumps({"clauses": [{"id": "clause-9", "english_title": "x",
                             "english": "y", "legal_terms": []}]}),
    json.dumps({"clauses": [{"id": "clause-1", "english_title": "জামানত",
                             "english": "ভাড়াটিয়া জামানত দেবেন", "legal_terms": []}]}),
])
def test_malformed_translation_is_reported_as_failed(reply):
    result = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(1), "", translate=True, translator=fake_translator([], reply)))
    prep = result.clauses["clause-1"]
    assert prep.translation_status == "failed"
    assert prep.translated_text is None
    assert prep.glossary_terms                       # deterministic terms kept
    assert any("glossary terms only" in w for w in prep.warnings)


def test_model_failure_busy_and_no_sources_paths():
    async def broken(_batch):
        raise TimeoutError()
    failed = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(1), "", translate=True, translator=broken))
    assert failed.clauses["clause-1"].translation_status == "failed"

    limiter = ConcurrencyLimiter(1)
    assert limiter.try_acquire()
    calls = []
    busy = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(1), "", translate=True, translator=fake_translator(calls),
        limiter=limiter))
    assert calls == [] and busy.llm_calls == 0
    assert "busy" in busy.clauses["clause-1"].warnings[0]

    skipped = asyncio.run(qp.prepare_clause_queries(
        bangla_intake(1), "", translate=True, sources_available=False,
        translator=fake_translator(calls)))
    assert calls == [] and skipped.clauses["clause-1"].translation_status == (
        "skipped_no_sources")

    english = asyncio.run(qp.prepare_clause_queries(
        intake("house_rent", ("Deposit", "The tenant pays a deposit.")), "",
        translate=True, translator=fake_translator(calls)))
    assert calls == [] and english.llm_calls == 0


def test_bangla_clause_retrieves_english_evidence_and_keeps_wording(repo, tmp_path):
    add(repo, tmp_path, "tenancy", TENANCY)
    original = "বাড়িওয়ালা ভাড়াটিয়ার কাছ থেকে তিন মাসের জামানত দাবি করবেন।"
    report = retrieve(repo, "house_rent", ("জামানত", original))
    clause = report.clauses[0]
    assert clause.clause_exact_text == original
    assert clause.query_preparation.clause_language == "bn"
    assert clause.query_preparation.translation_status == "disabled"
    assert clause.retrieved_evidence
    assert clause.retrieved_evidence[0].section_number == "2"
    # Statutory text is returned verbatim, never translated
    assert clause.retrieved_evidence[0].excerpt in repo.get_document(
        clause.retrieved_evidence[0].source_document_id)["sections"][
        clause.retrieved_evidence[0].section_index]["content"]


def test_untranslatable_bangla_clause_is_reported_not_passed(repo, tmp_path):
    add(repo, tmp_path, "tenancy", TENANCY)
    report = retrieve(repo, "house_rent", ("অন্যান্য", "সকলে এখানে উপস্থিত ছিলেন।"))
    clause = report.clauses[0]
    assert clause.retrieved_evidence == []
    assert "could not be searched" in clause.note
    assert "does not mean the clause is lawful" in clause.note
    assert clause.query_preparation.cross_language_search is False


# ------------------------------------------
# Web flow integration
# ------------------------------------------

BANGLA_AGREEMENT = """বাড়ি ভাড়া চুক্তি, ঢাকা, বাংলাদেশ
1. জামানত
ভাড়াটিয়া বাড়িওয়ালাকে তিন মাসের ভাড়ার সমান জামানত দেবেন।
2. ভাড়া
ভাড়াটিয়া প্রতি মাসের ৫ তারিখের মধ্যে ভাড়া পরিশোধ করবেন।
"""


def _bangla_intake_agent(monkeypatch):
    async def fake_agent(text, hint):
        return intake("house_rent", ("জামানত", "ভাড়াটিয়া বাড়িওয়ালাকে তিন "
                                     "মাসের ভাড়ার সমান জামানত দেবেন।"),
                      language="bn")
    monkeypatch.setattr(intake_route, "run_intake_agent", fake_agent)


def test_intake_route_translates_once_inside_ai_slot(repo, tmp_path, monkeypatch):
    add(repo, tmp_path, "tenancy", TENANCY)
    monkeypatch.setattr(er, "get_repository", lambda: repo)
    monkeypatch.setenv("TOR_LAW_EVIDENCE_MODE", "demo")
    _bangla_intake_agent(monkeypatch)
    calls = []
    monkeypatch.setattr(qp, "translate_with_ollama", fake_translator(calls))

    client = make_client(client_host="127.0.0.1")
    page = client.post("/intake/analyze", data={
        "agreement_type": "house_rent", "agreement_text": BANGLA_AGREEMENT})
    assert page.status_code == 200
    assert len(calls) == 1
    assert "Section 2" in page.text or "Security deposit" in page.text


def test_intake_route_verified_mode_makes_no_model_call(repo, tmp_path, monkeypatch):
    add(repo, tmp_path, "tenancy", TENANCY)            # demo only
    monkeypatch.setattr(er, "get_repository", lambda: repo)
    monkeypatch.delenv("TOR_LAW_EVIDENCE_MODE", raising=False)
    _bangla_intake_agent(monkeypatch)
    calls = []
    monkeypatch.setattr(qp, "translate_with_ollama", fake_translator(calls))
    page = make_client(client_host="127.0.0.1").post("/intake/analyze", data={
        "agreement_type": "house_rent", "agreement_text": BANGLA_AGREEMENT})
    assert page.status_code == 200
    assert calls == []                                  # nothing to search
    assert "No lawyer-verified BD sources exist yet" in page.text


def test_intake_route_survives_translation_failure(repo, tmp_path, monkeypatch):
    add(repo, tmp_path, "tenancy", TENANCY)
    monkeypatch.setattr(er, "get_repository", lambda: repo)
    monkeypatch.setenv("TOR_LAW_EVIDENCE_MODE", "demo")
    _bangla_intake_agent(monkeypatch)                  # conftest blocks the model
    page = make_client(client_host="127.0.0.1").post("/intake/analyze", data={
        "agreement_type": "house_rent", "agreement_text": BANGLA_AGREEMENT})
    assert page.status_code == 200
    assert "Retrieved Legal Evidence" in page.text


# ------------------------------------------
# Agent 2 input interface
# ------------------------------------------

def test_legal_analysis_input_contract(repo, tmp_path):
    add(repo, tmp_path, "edition", TENANCY, is_demo=False)
    add(repo, tmp_path, "translation", TENANCY_OTHER_WORDING, is_demo=False)
    agreement = "Agreement made in Dhaka.\n1. Security deposit\nThe tenant pays " \
                "a security deposit of three months' rent."
    result = IntakeResult(
        agreement_type="house_rent", language="en", parties=["A", "B"],
        clauses=[ExtractedClause(title="Security deposit",
                                 exact_text="The tenant pays a security deposit "
                                            "of three months' rent."),
                 ExtractedClause(title="Signatures", exact_text="Signed.")],
        clarification_questions=["What is the monthly rent?",
                                 "Which party do you represent?"])
    data = asyncio.run(review_pipeline.prepare_legal_analysis_input(
        result, agreement, mode="pending_review", repository=repo,
        clarification_answers={"What is the monthly rent?": "10,000 taka"}))

    assert data.interface_version == "agent2-input-1"
    assert data.agreement_text == agreement
    assert data.agreement_language == "en" and data.user_role == "unknown"
    assert data.clarifications[0].answer == "10,000 taka"
    assert data.clarifications[1].answer is None
    kinds = {m.kind for m in data.missing_information}
    assert {"clarification", "user_role"} <= kinds
    assert data.evidence.mode == "pending_review"
    first = data.evidence.clauses[0].retrieved_evidence
    assert first and all(i.relevance_score > 0 for i in first)
    assert any("UNVERIFIED" in w for w in data.evidence_warnings)
    assert any("different wording" in w for w in data.evidence_warnings)
    assert "No retrieved evidence does not mean a clause is lawful." in data.limitations
    # Serialises cleanly for a model prompt
    assert json.loads(data.model_dump_json())["evidence"]["clauses"]


def test_request_more_evidence_uses_same_rules(repo, tmp_path):
    add(repo, tmp_path, "tenancy", TENANCY)
    query = "security deposit refunded after the tenant vacates the premises"
    more = review_pipeline.request_more_evidence(
        query, "house_rent", mode="demo", repository=repo)
    assert more.retrieved_evidence[0].section_number == "2"
    assert more.retrieved_evidence[0].source_label.startswith("DEMO SOURCE")
    none = review_pipeline.request_more_evidence(
        query, "house_rent", repository=repo)
    assert none.retrieval_status == "no_eligible_sources"   # verified: no fallback


# ------------------------------------------
# Legal PDF page limit
# ------------------------------------------

def test_legal_pdf_page_limit_raised_agreement_limit_unchanged(tmp_path):
    assert li.MAX_PDF_PAGES == 300
    assert li.MAX_FILE_SIZE == 15 * 1024 * 1024
    assert document_parser.MAX_PAGES == 20         # agreements unchanged

    page = ["Fictional Act page text about rent and deposits."] * 3
    big = tmp_path / "big.pdf"
    big.write_bytes(make_pdf_pages(
        [["THE FICTIONAL ACT, 2030", "1. Short title.- This Act."]]
        + [page] * 299))
    tracemalloc.start()
    started = time.perf_counter()
    result = li.ingest_legal_document(big)
    elapsed = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert result.sections
    assert elapsed < 60 and peak < 200 * 1024 * 1024

    too_big = tmp_path / "too_big.pdf"
    too_big.write_bytes(make_pdf_pages([page] * 301))
    with pytest.raises(ValueError, match="page limit"):
        li.ingest_legal_document(too_big)


def test_extracted_text_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(li, "MAX_EXTRACTED_CHARACTERS", 100)
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf_pages([["x" * 60]] * 3))
    with pytest.raises(ValueError, match="extraction limit"):
        li.ingest_legal_document(path)


# ------------------------------------------
# End to end on TEMPORARY COPIES of the uploaded sources
# ------------------------------------------

UPLOADED = all((REAL_DATA / "legal_index" / i).is_dir()
               for ids in retrieval_benchmark.LAWS.values() for i in ids)


@pytest.fixture(scope="module")
def six(tmp_path_factory):
    if not UPLOADED:
        pytest.skip("the six uploaded legal sources are not present")
    target = tmp_path_factory.mktemp("six") / "data"
    for folder in ("legal_index", "legal_sources"):
        shutil.copytree(REAL_DATA / folder, target / folder)
    return LegalRepository(data_dir=target)


def _clause_evidence(repo, kind, title, text, mode="pending_review", **kw):
    return er.retrieve_clause_evidence(
        intake(kind, (title, text)), text, mode=mode, repository=repo,
        **kw).clauses[0]


def test_six_sources_state(six):
    docs = {d.document_id: d for d in six.list_documents()}
    assert len(docs) == 6
    for doc in docs.values():
        assert doc.verification_status == "pending_legal_review"
        assert not doc.is_demo
    contract = docs["abaee63e-ab3e-420f-9a8e-97323481e76f"]
    assert contract.title == "Contract Act, 1872"
    assert contract.agreement_types == ["house_rent", "employment", "service"]
    assert contract.indexed_title is None             # v2 indexed with new title
    assert six.get_document(contract.document_id, 1)["source"][
        "indexed_title"] == "house "                  # v1 attribution kept


def test_six_sources_never_used_in_verified_mode(six):
    clause = _clause_evidence(six, "house_rent", "Security deposit",
                              "The tenant pays a security deposit.", mode="verified")
    assert clause.retrieved_evidence == []
    assert clause.retrieval_status == "no_eligible_sources"


@pytest.mark.parametrize("kind,title,text,law,sections", [
    ("house_rent", "Rent Receipts", "The landlord shall issue a signed receipt "
     "for every rent payment.", "rent", {"13", "27"}),
    ("house_rent", "উচ্ছেদ", "ভাড়াটিয়া নিয়মিত ভাড়া পরিশোধ করলেও বাড়িওয়ালা "
     "আদালতের আদেশ ছাড়াই উচ্ছেদ করতে পারবেন।", "rent", {"18"}),
    ("employment", "Appointment Letter", "The employer shall give the worker an "
     "appointment letter and identity card.", "labour", {"5"}),
    ("employment", "শিক্ষানবিশকাল", "শ্রমিকের শিক্ষানবিশকাল হবে ছয় মাস।",
     "labour", {"4"}),
    ("service", "Liability for Breach", "A party breaching this agreement shall "
     "compensate the other for loss or damage caused by the breach.",
     "contract", {"73"}),
    ("service", "চুক্তি ভঙ্গ", "কোনো পক্ষ চুক্তি ভঙ্গ করলে অপর পক্ষকে ক্ষতিপূরণ "
     "দেবে।", "contract", {"73"}),
])
def test_six_sources_retrieve_expected_sections(six, kind, title, text, law, sections):
    clause = _clause_evidence(six, kind, title, text)
    found = [(retrieval_benchmark._law_of(i.source_document_id), i.section_number)
             for i in clause.retrieved_evidence]
    assert any(l == law and s in sections for l, s in found[:3]), found
    for item in clause.retrieved_evidence:
        assert item.source_label.startswith("UNVERIFIED source")
        if item.text_status == "unofficial_translation":
            assert "UNOFFICIAL translation" in item.source_label


def test_six_sources_arbitration_overlap_is_flagged(six):
    clause = _clause_evidence(six, "service", "Arbitration agreement",
                              "The arbitration agreement shall be in writing "
                              "and signed by the parties.", per_clause_limit=5)
    arbitration = [i for i in clause.retrieved_evidence
                   if i.act_number and i.act_year == 2001]
    assert arbitration
    flagged = [i for i in arbitration if i.overlapping_sources or i.equivalent_sources]
    assert flagged, "editions of the Arbitration Act were not linked"
    for item in flagged:
        for ref in item.overlapping_sources:
            assert ref["document_id"] != item.source_document_id
            assert any("could not be reconciled" in w for w in item.conflict_warnings)


def test_six_sources_amendment_instruction_relationship(six):
    clause = _clause_evidence(six, "employment", "Resignation compensation",
                              "A permanent worker who resigns shall be paid "
                              "compensation for each completed year of service.")
    amendment = [i for i in clause.retrieved_evidence
                 if i.provision_type == "amendment_instruction"]
    assert amendment
    assert amendment[0].amends == {"section": "27", "act": "Act No. 42 of 2006"}
    # Section 27 itself is not in the selected 2006 translation
    assert amendment[0].amended_provision["in_repository"] is False
    labour_s3 = _clause_evidence(six, "employment", "Conditions of employment",
                                 "Establishment rules on employment of workers "
                                 "must not be less favourable than this Chapter.")
    principal = [i for i in labour_s3.retrieved_evidence
                 if i.section_number == "3" and i.act_number == "Act No. 42 of 2006"]
    if principal:
        assert principal[0].amended_by
        assert any("may be outdated" in w for w in principal[0].conflict_warnings)


def test_six_sources_negative_cases(six):
    # Weak keyword matches can still be returned for unrelated clauses
    # (measured in the benchmark); they stay labelled search results
    irrelevant = _clause_evidence(six, "house_rent", "Signatures",
                                  "Signed in two copies.")
    for item in irrelevant.retrieved_evidence:
        assert item.source_label.startswith("UNVERIFIED source")
        assert item.match_basis == "keyword_relevance"
    vehicle_tax = _clause_evidence(six, "service", "Registration and Tax",
                                   "The owner keeps the vehicle registration, "
                                   "fitness certificate and road tax up to date.")
    # No motor-vehicle legislation exists in the repository and none is
    # invented: anything returned is a labelled general provision from
    # the six sources (a measured precision limitation, see report)
    known = set().union(*retrieval_benchmark.LAWS.values())
    for item in vehicle_tax.retrieved_evidence:
        assert item.source_document_id in known
        assert "vehicle" not in item.source_title.casefold()
        assert item.source_label.startswith("UNVERIFIED source")
    unknown = er.retrieve_clause_evidence(
        intake("unknown", ("Deposit", "Security deposit.")), "", mode="pending_review",
        repository=six).clauses[0]
    assert unknown.retrieval_status == "no_eligible_sources"
    no_place = er.retrieve_clause_evidence(
        intake("house_rent", ("Deposit", "Security deposit of rent.")),
        "No place named.", mode="pending_review", repository=six)
    assert no_place.jurisdiction_status == "unconfirmed"
    assert all("jurisdiction unconfirmed" in i.source_label
               for c in no_place.clauses for i in c.retrieved_evidence)


def test_six_sources_archive_and_delete_exclusion(six, tmp_path):
    repo = LegalRepository(data_dir=tmp_path / "copy")
    for folder in ("legal_index", "legal_sources"):
        shutil.copytree(six.data_dir / folder, repo.data_dir / folder,
                        dirs_exist_ok=True)
    rent = "6ed7b53a-93fd-4b44-b1cb-f7bbd062fd0f"
    text = "The landlord shall issue a signed receipt for every rent payment."
    assert any(i.source_document_id == rent for i in _clause_evidence(
        repo, "house_rent", "Rent Receipts", text).retrieved_evidence)
    repo.archive_document(rent)
    assert all(i.source_document_id != rent for i in _clause_evidence(
        repo, "house_rent", "Rent Receipts", text).retrieved_evidence)
    repo.restore_document(rent)
    repo.delete_document(rent, repo.get_document(rent)["source"]["title"])
    assert all(i.source_document_id != rent for i in _clause_evidence(
        repo, "house_rent", "Rent Receipts", text).retrieved_evidence)


def test_evidence_layer_makes_no_legal_conclusions(six):
    text = json.dumps([
        _clause_evidence(six, kind, title, body).model_dump(mode="json")
        for kind, title, body in (
            ("house_rent", "Eviction", "The landlord may evict without court order."),
            ("service", "Penalty", "A penalty of 5 percent per week is payable."),
        )
    ]).casefold()
    for claim in ("is lawful", "is unlawful", "legally valid", "legally invalid",
                  "law applies", "you will win", "is illegal"):
        assert claim not in text.replace("does not mean the law applies", "")


def test_benchmark_offline_floor(six):
    """Regression guard at the measured offline level (see final report)."""
    result = retrieval_benchmark.run(translate=False, repository=six)
    assert result["llm_calls"] == 0
    assert result["overall"]["supported"] == 38
    assert result["overall"]["recall@5"] >= 0.75
    assert result["per_language"]["bn"]["recall@5"] >= 0.75
