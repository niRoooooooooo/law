"""
Agent 2 (Legal Analysis Agent): validation, job flow and UI adapter.

Every model call here is a FAKE (conftest blocks the real Ollama call).
"""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from app.agents import legal_analysis as la
from app.routes import intake as intake_route
from app.schemas.analysis import EVIDENCE_GAP_SENTENCE
from app.schemas.evidence import ClauseEvidence, EvidenceItem, EvidenceReport
from app.schemas.intake import ExtractedClause, IntakeResult
from app.schemas.review import LegalAnalysisInput
from app.services import analysis_view
from app.services.ai_limits import ConcurrencyLimiter
from app.services.review_pipeline import citation_text, heading_provision_text
from tests.test_security import make_client


# ------------------------------------------
# Builders
# ------------------------------------------

def item(n, section="10", heading="Section 10. Prohibition on premium",
         title="Prohibition on premium", excerpt="No person shall demand a "
         "security deposit in addition to the rent.", **extra) -> EvidenceItem:
    data = dict(
        source_document_id="doc-rent", source_title="Fictional Rent Act",
        version=2, section_id=f"doc-rent:v2:s{n}", section_index=n,
        section_heading=heading, excerpt=excerpt, excerpt_is_full_section=True,
        relevance_score=5.0, jurisdiction="BD",
        verification_status="pending_legal_review", is_demo=False,
        source_label="UNVERIFIED source - pending legal review",
        section_number=section, section_title=title,
    )
    data.update(extra)
    return EvidenceItem(**data)


CLAUSES = [
    ("Security Deposit", "The Tenant shall pay a deposit of six months' rent; "
                         "the Landlord may keep it for any reason."),
    ("Rent Payment", "Rent of BDT 20,000 is payable by the 5th of each month."),
]


def analysis_input(clauses=CLAUSES, evidence=None, language="en",
                   role="Tenant") -> LegalAnalysisInput:
    evidence = evidence if evidence is not None else [[item(3)], []]
    report = EvidenceReport(
        mode="pending_review", agreement_type="house_rent", jurisdiction="BD",
        jurisdiction_status="established", jurisdiction_basis="named",
        eligible_source_count=1, excluded_by_mode_count=0,
        clauses=[ClauseEvidence(
            clause_id=f"clause-{n}", clause_title=t, clause_exact_text=x,
            clause_text_source="agreement_text",
            retrieved_evidence=evidence[n - 1],
            retrieval_status="evidence_found" if evidence[n - 1] else "no_relevant_evidence",
        ) for n, (t, x) in enumerate(clauses, 1)],
    )
    return LegalAnalysisInput(
        agreement_text="\n".join(x for _, x in clauses), agreement_type="house_rent",
        agreement_language=language, user_role=role, parties=["A", "B"],
        clauses=[ExtractedClause(title=t, exact_text=x) for t, x in clauses],
        evidence=report,
    )


def model_finding(clause_id, level="red", basis=(), basis_type="legal_evidence",
                  **extra):
    finding = {
        "clause_id": clause_id,
        "risk_level": level, "risk_reason": f"Reason for {clause_id}.",
        "future_consequence": "Money may be lost.",
        "recommendation": "Ask for a refund condition.",
        "suggested_wording": "The deposit shall be refunded within 30 days."
        if level != "green" else "",
        "legal_basis": [{"section_id": b, "how_it_applies": "It limits the security deposit a landlord may take."}
                        for b in basis],
        "basis_type": basis_type, "confidence": "medium",
    }
    finding.update(extra)
    return finding


class FakeChat:
    """Returns queued replies; records every call."""

    def __init__(self, *replies, limiter=None):
        self.replies = list(replies)
        self.calls = []
        self.limiter = limiter
        self.max_active = 0

    async def __call__(self, messages, schema, model, num_predict):
        self.calls.append({"messages": messages, "schema": schema, "model": model})
        if self.limiter is not None:
            self.max_active = max(self.max_active, self.limiter.active)
        await asyncio.sleep(0)
        reply = self.replies.pop(0) if self.replies else RuntimeError("no reply")
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def summary_reply(text="Overall the deposit clause is risky for you; sources "
                       "are pending legal review."):
    return {"overall_summary": text}


def run(data, chat, **kwargs):
    kwargs.setdefault("batch_size", 2)
    return asyncio.run(la.analyse_agreement(data, chat=chat, model="fake", **kwargs))


# ------------------------------------------
# Valid output and deterministic fields
# ------------------------------------------

def test_valid_output_is_completed_by_code():
    data = analysis_input()
    chat = FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"]),
        model_finding("clause-2", "green", basis_type="evidence_gap"),
    ]}, summary_reply())
    result = run(data, chat)

    red, green = result.findings
    assert red.risk_level == "red" and green.risk_level == "green"
    assert red.original_clause == CLAUSES[0][1]
    assert red.legal_basis[0].source_title == "Fictional Rent Act"
    assert red.legal_basis[0].section_number == "10"
    assert red.basis_type == "legal_evidence"
    assert red.evidence_status == "pending_review"
    assert la.PENDING_REVIEW_NOTE in red.limitations
    assert red.suggested_wording
    assert green.suggested_wording is None
    assert green.evidence_status == "unavailable"
    assert green.basis_type == "evidence_gap"
    assert EVIDENCE_GAP_SENTENCE in green.limitations
    assert result.risk_counts.model_dump() == {
        "red": 1, "yellow": 0, "green": 1, "not_analysed": 0}
    assert result.summary_source == "model" and result.model_calls == 2
    assert result.evidence_mode == "pending_review"
    assert any("pending legal review" in l for l in result.limitations)


def test_prompt_carries_role_evidence_and_heading_text():
    heading = ("10.  Arbitrability of the dispute.-(1) Where any party to an "
               "arbitration agreement or any")
    data = analysis_input(evidence=[[item(3, heading=heading,
                                          title="Arbitrability of the dispute",
                                          excerpt="person claiming under him...")], []])
    chat = FakeChat({"findings": [model_finding("clause-1", "yellow"),
                                  model_finding("clause-2", "green")]}, summary_reply())
    run(data, chat)
    payload = json.loads(chat.calls[0]["messages"][1]["content"])
    assert payload["agreement"]["user_role"] == "Tenant"
    sent = payload["clauses"][0]["evidence"][0]
    assert sent["section_id"] == "doc-rent:v2:s3"
    assert sent["text"].startswith("(1) Where any party to an arbitration agreement")
    assert sent["text"].endswith("person claiming under him...")
    assert chat.calls[0]["schema"]["$defs"]["ModelFinding"]["properties"][
        "clause_id"]["enum"] == ["clause-1", "clause-2"]


def test_original_clause_cannot_be_altered_by_the_model():
    data = analysis_input()
    chat = FakeChat({"findings": [
        model_finding("clause-1", "red", original_clause="REWRITTEN BY MODEL"),
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    result = run(data, chat)
    assert [f.original_clause for f in result.findings] == [x for _, x in CLAUSES]


# ------------------------------------------
# Malformed output, retries, failures
# ------------------------------------------

def test_malformed_json_is_retried_once():
    data = analysis_input()
    chat = FakeChat("not json at all",
                    {"findings": [model_finding("clause-1", "yellow"),
                                  model_finding("clause-2", "green")]},
                    summary_reply())
    result = run(data, chat)
    assert [f.risk_level for f in result.findings] == ["yellow", "green"]
    retry_messages = chat.calls[1]["messages"]
    assert retry_messages[-1]["role"] == "user"
    assert "not valid for the schema" in retry_messages[-1]["content"]
    assert result.model_calls == 3


def test_second_failure_gives_not_analysed_never_green():
    data = analysis_input()
    chat = FakeChat("{bad", {"findings": [{"clause_id": "clause-1"}]})
    result = run(data, chat)
    assert {f.risk_level for f in result.findings} == {"not_analysed"}
    assert all("could not be analysed" in f.risk_reason for f in result.findings)
    assert result.risk_counts.not_analysed == 2 and result.risk_counts.green == 0
    assert result.summary_source == "template"     # nothing analysed: no call


def test_model_error_and_missing_clause_give_not_analysed():
    data = analysis_input()
    result = run(data, FakeChat(TimeoutError()))
    assert [f.risk_level for f in result.findings] == ["not_analysed"] * 2
    assert "model call failed" in result.findings[0].risk_reason

    partial = run(data, FakeChat({"findings": [model_finding("clause-1", "yellow")]},
                                 summary_reply()))
    assert [f.risk_level for f in partial.findings] == ["yellow", "not_analysed"]


# ------------------------------------------
# Citations and evidence
# ------------------------------------------

def test_hallucinated_section_is_removed_and_red_downgraded_basis():
    data = analysis_input()
    chat = FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s99",
                                                "Contract Act s.74"]),
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    red = run(data, chat).findings[0]
    assert red.legal_basis == []
    assert red.basis_type == "contract_wording_only"
    assert red.evidence_status == "unavailable"
    assert any("was removed" in l for l in red.limitations)
    assert EVIDENCE_GAP_SENTENCE in red.limitations


def test_citation_from_another_clause_is_not_allowed():
    data = analysis_input(evidence=[[item(3)], [item(7, section="13")]])
    chat = FakeChat({"findings": [
        model_finding("clause-1", "yellow", basis=["doc-rent:v2:s7"]),  # clause 2's
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    first = run(data, chat).findings[0]
    assert first.legal_basis == [] and first.basis_type == "contract_wording_only"


def test_no_evidence_gives_evidence_gap_not_invented_law():
    data = analysis_input(evidence=[[], []])
    chat = FakeChat({"findings": [
        model_finding("clause-1", "yellow", basis=["Premises Rent Control Act s.10"]),
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    for finding in run(data, chat).findings:
        assert finding.legal_basis == []
        assert finding.basis_type == "evidence_gap"
        assert finding.evidence_status == "unavailable"
        assert EVIDENCE_GAP_SENTENCE in finding.limitations


def test_conflicting_status_when_cited_source_has_overlaps():
    data = analysis_input(evidence=[[item(3, overlapping_sources=[{"document_id": "x"}],
                                          conflict_warnings=["Different wording."])], []])
    chat = FakeChat({"findings": [
        model_finding("clause-1", "yellow", basis=["doc-rent:v2:s3"]),
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    first = run(data, chat).findings[0]
    assert first.evidence_status == "conflicting"
    assert "Different wording." in first.limitations


# ------------------------------------------
# Counts, batching, limiter, summary
# ------------------------------------------

def test_counts_batching_and_limiter():
    clauses = [(f"Clause {n}", f"Text {n}.") for n in range(1, 6)]
    data = analysis_input(clauses, evidence=[[] for _ in clauses])
    limiter = ConcurrencyLimiter(1)
    levels = ["red", "yellow", "green", "green", "yellow"]
    chat = FakeChat(
        {"findings": [model_finding("clause-1", levels[0]),
                      model_finding("clause-2", levels[1])]},
        {"findings": [model_finding("clause-3", levels[2]),
                      model_finding("clause-4", levels[3])]},
        {"findings": [model_finding("clause-5", levels[4])]},
        summary_reply(), limiter=limiter)
    progress = []
    result = run(data, chat, limiter=limiter,
                 progress=lambda d, t: progress.append((d, t)))
    assert [f.risk_level for f in result.findings] == levels
    assert result.risk_counts.model_dump() == {
        "red": 1, "yellow": 2, "green": 2, "not_analysed": 0}
    assert len(chat.calls) == 4                      # 3 batches + summary
    assert progress == [(0, 5), (2, 5), (4, 5), (5, 5)]   # 0: before the first call
    assert chat.max_active == 1 and limiter.active == 0


def test_busy_limiter_is_waited_for(monkeypatch):
    limiter = ConcurrencyLimiter(1)
    assert limiter.try_acquire()

    async def scenario():
        async def release_later():
            await asyncio.sleep(0.6)
            limiter.release()
        asyncio.get_running_loop().create_task(release_later())
        return await la.analyse_agreement(
            analysis_input(evidence=[[], []]), limiter=limiter, model="fake",
            batch_size=2, chat=FakeChat({"findings": [model_finding("clause-1", "green"),
                                        model_finding("clause-2", "green")]},
                          summary_reply()))
    result = asyncio.run(scenario())
    assert result.risk_counts.green == 2


def test_summary_failure_uses_template():
    data = analysis_input()
    chat = FakeChat({"findings": [model_finding("clause-1", "red"),
                                  model_finding("clause-2", "green")]}, "garbage")
    result = run(data, chat)
    assert result.summary_source == "template"
    assert result.overall_summary.startswith("2 clause(s) reviewed: 1 red, 0 yellow")


def test_configuration_in_one_place(monkeypatch):
    monkeypatch.delenv("OLLAMA_REASONING_MODEL", raising=False)
    monkeypatch.delenv("TOR_LAW_AGENT2_EVIDENCE_MODE", raising=False)
    assert la.agent2_model() == "qwen3.5:9b"
    assert la.agent2_evidence_mode() == "pending_review"
    monkeypatch.setenv("OLLAMA_REASONING_MODEL", "qwen3:4b-instruct")
    monkeypatch.setenv("TOR_LAW_AGENT2_EVIDENCE_MODE", "bogus")
    monkeypatch.setenv("TOR_LAW_AGENT2_BATCH_SIZE", "9")
    assert la.agent2_model() == "qwen3:4b-instruct"
    assert la.agent2_evidence_mode() == "pending_review"
    assert la.agent2_batch_size() == 4
    monkeypatch.delenv("TOR_LAW_AGENT2_BATCH_SIZE")
    assert la.agent2_batch_size() == 1                 # measured default


# ------------------------------------------
# Excerpt fix (display level)
# ------------------------------------------

@pytest.mark.parametrize("heading,title,expected", [
    ("1.  Short title, extent and commencement.-(1) This Act may be called "
     "the Arbitration Act,", "Short title, extent and commencement",
     "(1) This Act may be called the Arbitration Act,"),
    ("Short title     1. This Act may be called the Contract Act, 1872. ",
     "Short title", "This Act may be called the Contract Act, 1872."),
    ("10. All agreements are contracts if they are made by the", None,
     "All agreements are contracts if they are made by the"),
    ("Section 13. Issue of receipt for rent", "Issue of receipt for rent", ""),
])
def test_heading_provision_text(heading, title, expected):
    assert heading_provision_text(heading, title) == expected


def test_citation_text_prepends_heading_only_once():
    ev = item(1, heading="2. Definitions.- In this Act, unless the context "
              "otherwise requires,", title="Definitions",
              excerpt="(a) \"Court\" means ...")
    assert citation_text(ev) == ("In this Act, unless the context otherwise "
                                 "requires,\n(a) \"Court\" means ...")
    plain = item(2)
    assert citation_text(plain) == plain.excerpt


# ------------------------------------------
# UI adapter and template
# ------------------------------------------

def _finished():
    data = analysis_input()
    chat = FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"]),
        model_finding("clause-2", "green"),
    ]}, summary_reply())
    return run(data, chat), data


def test_adapter_maps_onto_existing_ui_fields():
    result, data = _finished()
    context = analysis_view.build_results_context(result, data)
    red = context["findings_by_flag"]["red"][0]
    for field in ("finding_id", "flag_type", "basis", "title", "original_clause",
                  "page_references", "short_explanation", "future_implication",
                  "detailed_reasoning", "affected_party", "legal_applicability",
                  "recommendation", "suggested_amendment", "legal_evidence",
                  "verification_status", "jurisdiction"):
        assert field in red
    assert red["original_clause"][0]["text"] == CLAUSES[0][1]
    assert red["legal_evidence"][0]["status"] == "pending_supporting"
    assert red["evidence_status"] == "Based on sources pending legal review"
    assert context["flag_types"] == ["red", "yellow", "green"]   # no empty 4th
    assert context["counts"]["red"] == 1


def test_preview_mock_fixture_still_renders():
    """The old mock data (test fixture now) still fits the template."""
    from app.config import templates
    from tests.fixtures.agent2_preview_mock import build_preview_context
    html = templates.get_template("legal_analysis/results.html").render(
        **build_preview_context(), request=None)
    assert "Termination Without Prior Notice" in html


# ------------------------------------------
# Web flow: intake -> job -> progress -> results
# ------------------------------------------

AGREEMENT = """House Rent Agreement, Dhaka, Bangladesh
1. Security Deposit
The Tenant shall pay a deposit of six months' rent; the Landlord may keep it for any reason.
2. Signatures
Signed by both parties.
"""


def _fake_intake(monkeypatch):
    async def fake_agent(text, hint):
        return IntakeResult(
            agreement_type="house_rent", language="en", user_role="Tenant",
            clauses=[ExtractedClause(title=t, exact_text=x) for t, x in CLAUSES])
    monkeypatch.setattr(intake_route, "run_intake_agent", fake_agent)


def test_end_to_end_job_flow(monkeypatch):
    _fake_intake(monkeypatch)
    chat = FakeChat({"findings": [model_finding("clause-1", "red"),
                                  model_finding("clause-2", "green")]},
                    summary_reply())
    monkeypatch.setattr(la, "chat_with_ollama", chat)

    with make_client(client_host="127.0.0.1") as client:
        page = client.post("/intake/analyze", data={
            "agreement_type": "house_rent", "agreement_text": AGREEMENT})
        assert page.status_code == 200
        assert 'action="/legal-analysis/jobs"' in page.text
        intake_id = page.text.split('name="intake_id" value="')[1].split('"')[0]

        started = client.post("/legal-analysis/jobs", data={"intake_id": intake_id},
                              headers={"Accept": "application/json"})
        assert started.status_code == 202
        job = started.json()

        status = {}
        for _ in range(200):
            status = client.get(job["status_url"]).json()
            if status["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert status["status"] == "done", status
        assert status["result"]["risk_counts"]["red"] == 1

        html = client.get(job["view_url"]).text
        assert "Legal Analysis Results" in html
        assert "Avoid signing as written" in html
        assert "Demonstration" not in html
        assert "pending legal review" in html

        # The same intake gives the same job; a form post redirects
        again = client.post("/legal-analysis/jobs", data={"intake_id": intake_id},
                            follow_redirects=False)
        assert again.status_code == 303
        assert again.headers["location"] == job["view_url"]


def test_progress_page_while_running():
    from app.config import templates
    html = templates.get_template("legal_analysis/results.html").render(
        request=None, flag_meta=analysis_view.FLAG_META,
        job={"job_id": "x", "status": "running", "done": 1, "total": 4,
             "error": None, "status_url": "/legal-analysis/jobs/x"})
    assert 'id="la-progress"' in html and "Analysing clause 1 of 4" in html


def test_unknown_or_expired_ids_and_remote_access(monkeypatch):
    with make_client(client_host="127.0.0.1") as client:
        assert client.post("/legal-analysis/jobs",
                           data={"intake_id": "0" * 32}).status_code == 404
        assert client.post("/legal-analysis/jobs",
                           data={"intake_id": "../x"}).status_code == 404
        assert client.get("/legal-analysis/jobs/" + "0" * 32).status_code == 404
        assert client.get("/legal-analysis/jobs/nothex/view").status_code == 404
    # Starting an analysis is an AI path: same access rule as intake
    remote = make_client(client_host="203.0.113.9")
    assert remote.post("/legal-analysis/jobs",
                       data={"intake_id": "0" * 32}).status_code == 503


def test_old_mock_preview_route_removed():
    client = make_client(client_host="127.0.0.1")
    assert client.get("/legal-analysis/preview").status_code == 404


# ------------------------------------------
# Quality and speed phase
# ------------------------------------------

def _fake_intake_unknown_role(monkeypatch):
    async def fake_agent(text, hint):
        return IntakeResult(
            agreement_type="house_rent", language="en", user_role="unknown",
            parties=["Mr. Arif Hasan", "Ms. Nila Rahman"],
            clauses=[ExtractedClause(title=t, exact_text=x) for t, x in CLAUSES])
    monkeypatch.setattr(intake_route, "run_intake_agent", fake_agent)


def _wait_done(client, status_url):
    status = {}
    for _ in range(200):
        status = client.get(status_url).json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    return status


def test_role_is_asked_when_unknown_and_passed_to_agent2(monkeypatch):
    _fake_intake_unknown_role(monkeypatch)
    chat = FakeChat({"findings": [model_finding("clause-1", "red"),
                                  model_finding("clause-2", "green")]},
                    summary_reply())
    monkeypatch.setattr(la, "chat_with_ollama", chat)

    with make_client(client_host="127.0.0.1") as client:
        page = client.post("/intake/analyze", data={
            "agreement_type": "house_rent", "agreement_text": AGREEMENT}).text
        assert 'name="user_role"' in page and "required" in page
        for label in ("Tenant", "Landlord", "I am Mr. Arif Hasan", "I am Ms. Nila Rahman"):
            assert label in page
        intake_id = page.split('name="intake_id" value="')[1].split('"')[0]

        # A role that was not offered (or none): refused, nothing started
        # (one request only: AI paths are rate limited to 3 per 10 min)
        refused = client.post("/legal-analysis/jobs",
                              data={"intake_id": intake_id, "user_role": "judge"},
                              headers={"Accept": "application/json"})
        assert refused.status_code == 400
        assert chat.calls == []

        started = client.post("/legal-analysis/jobs",
                              data={"intake_id": intake_id, "user_role": "tenant"},
                              headers={"Accept": "application/json"})
        assert started.status_code == 202
        status = _wait_done(client, started.json()["status_url"])
        assert status["status"] == "done", status
        assert status["result"]["user_role"] == "Tenant"

    payload = json.loads(chat.calls[0]["messages"][1]["content"])
    assert payload["agreement"]["user_role"] == "Tenant"


def test_known_role_shows_no_role_question(monkeypatch):
    _fake_intake(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        page = client.post("/intake/analyze", data={
            "agreement_type": "house_rent", "agreement_text": AGREEMENT}).text
    assert 'action="/legal-analysis/jobs"' in page
    assert 'name="user_role"' not in page


def test_role_options_follow_agreement_type_and_parties():
    options = analysis_view.role_options("employment", ["Fictional Ltd"])
    assert [o["value"] for o in options] == ["employee", "employer", "party-0"]
    assert analysis_view.resolve_role("employer", "employment", []) == "Employer"
    assert analysis_view.resolve_role("party-0", "employment", ["Fictional Ltd"]) == \
        "Fictional Ltd (a party named in the agreement)"
    assert analysis_view.resolve_role("tenant", "employment", []) is None
    assert analysis_view.resolve_role(None, "employment", []) is None
    assert analysis_view.role_needed("unknown") and not analysis_view.role_needed("Tenant")


def test_boilerplate_clauses_are_green_by_rule_without_model_calls():
    clauses = [
        ("Security Deposit", CLAUSES[0][1]),
        ("Signatures and Witnesses", "Landlord: ______  Tenant: ______  Witness: ______"),
        ("Parties", "This agreement is made between Mr. A and Ms. B."),
        ("7. Date and Place", "Signed at Dhaka on 1 December 2026."),
        ("Language", "This agreement is written in English."),
        ("Copies", "Two copies are made; each party keeps one."),
        ("স্বাক্ষর", "বাড়িওয়ালার স্বাক্ষর: ____ ভাড়াটিয়ার স্বাক্ষর: ____"),
        # A "formal" title hiding a money term still goes to the model
        ("Signatures", "A party that does not sign within 3 days pays a penalty of BDT 5,000."),
    ]
    data = analysis_input(clauses, evidence=[[item(3)]] + [[] for _ in clauses[1:]])
    chat = FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"]),
        model_finding("clause-8", "yellow", basis_type="contract_wording_only"),
    ]}, summary_reply())
    result = run(data, chat)

    sent = json.loads(chat.calls[0]["messages"][1]["content"])["clauses"]
    assert [c["clause_id"] for c in sent] == ["clause-1", "clause-8"]
    assert len(chat.calls) == 2                      # 1 batch + summary
    rule = result.findings[1:7]
    assert all(f.risk_level == "green" and f.assessed_by == "rule" for f in rule)
    assert rule[0].risk_reason == la.checks.BOILERPLATE_REASON
    assert result.findings[0].risk_level == "red"
    assert result.findings[7].risk_level == "yellow"
    assert result.findings[7].assessed_by == "model"
    assert result.risk_counts.green == 6


def _validate(reply, evidence=None, title=CLAUSES[0][0], text=CLAUSES[0][1]):
    from app.schemas.analysis import ModelFinding
    evidence = evidence if evidence is not None else [item(3)]
    return la.validate_finding(ModelFinding(**reply), "clause-1", title, text, evidence)


def test_red_wording_only_low_confidence_is_downgraded_to_yellow():
    low = _validate(model_finding("clause-1", "red", basis_type="contract_wording_only",
                                  confidence="low"))
    assert low.risk_level == "yellow"
    assert la.DOWNGRADE_NOTE in low.limitations
    assert low.suggested_wording                      # still a yellow: kept

    medium = _validate(model_finding("clause-1", "red", basis_type="contract_wording_only"))
    assert medium.risk_level == "red"                 # medium confidence stays red

    cited = _validate(model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                                    confidence="low"))
    assert cited.risk_level == "red"                  # backed by a citation


def test_red_that_loses_all_citations_follows_the_downgrade_rule():
    definitions = item(1, section="2", heading="Section 2. Definitions",
                       title="Definitions",
                       excerpt="In this Act, unless there is anything repugnant, "
                               "deposit means any sum paid to a landlord.")
    finding = _validate(model_finding("clause-1", "red", basis=["doc-rent:v2:s1"],
                                      confidence="low"),
                        evidence=[definitions])
    assert finding.legal_basis == []
    assert finding.basis_type == "contract_wording_only"
    assert finding.risk_level == "yellow"
    assert finding.dropped_citations[0].section_id == "doc-rent:v2:s1"
    assert "definitions" in finding.dropped_citations[0].reason


def test_prose_legal_claims_without_a_cited_section_are_removed():
    reply = model_finding(
        "clause-1", "yellow", basis_type="contract_wording_only",
        risk_reason="The deposit has no refund date. Under Bangladesh law the "
                    "tenant is entitled to 15 days annual leave.",
        recommendation="Ask for a refund date. Consult a lawyer if unsure.",
        future_consequence="The Act requires a receipt.")
    finding = _validate(reply)
    assert finding.risk_reason == "The deposit has no refund date."
    assert finding.recommendation == "Ask for a refund date. Consult a lawyer if unsure."
    assert finding.future_consequence == ""
    assert la.checks.LEGAL_CLAIM_NOTE in finding.limitations
    assert finding.confidence == "low"                # medium -> low

    # A section number that is not cited goes even with other citations
    cited = _validate(model_finding(
        "clause-1", "red", basis=["doc-rent:v2:s3"],
        risk_reason="Section 10 of the Fictional Rent Act limits deposits. "
                    "Sections 7 and 13 also require receipts."))
    assert cited.risk_reason == "Section 10 of the Fictional Rent Act limits deposits."
    assert cited.confidence == "low"

    # Bangla: law claim removed; advice to see a lawyer (a different word) kept
    bangla = _validate(model_finding(
        "clause-1", "yellow", basis_type="contract_wording_only",
        risk_reason="জামানত ফেরতের তারিখ নেই। আইন অনুযায়ী জামানত এক মাসের বেশি হতে পারে না।",
        recommendation="প্রয়োজনে আইনজীবীর পরামর্শ নিন।"))
    assert bangla.risk_reason == "জামানত ফেরতের তারিখ নেই।"
    assert bangla.recommendation == "প্রয়োজনে আইনজীবীর পরামর্শ নিন।"

    # A clean finding is unchanged
    clean = _validate(model_finding("clause-1", "red", basis=["doc-rent:v2:s3"]))
    assert la.checks.LEGAL_CLAIM_NOTE not in clean.limitations
    assert clean.confidence == "medium"


def test_irrelevant_definition_and_unexplained_citations_are_dropped():
    short_title = item(1, section="1", heading="Section 1. Short title and commencement",
                       title="Short title and commencement",
                       excerpt="This Act may be called the Fictional Rent Act.")
    arbitration = item(2, section="12", heading="Section 12. Appointment of arbitrators",
                       title="Appointment of arbitrators",
                       excerpt="The parties may agree on a procedure for appointing "
                               "the arbitrator.")
    relevant = item(3)
    reply = model_finding("clause-1", "red", basis_type="legal_evidence")
    reply["legal_basis"] = [
        {"section_id": short_title.section_id,
         "how_it_applies": "Names the Act that governs deposits."},
        {"section_id": arbitration.section_id,
         "how_it_applies": "Disputes about the deposit go to arbitration."},
        {"section_id": relevant.section_id, "how_it_applies": "Relevant."},
    ]
    finding = _validate(reply, evidence=[short_title, arbitration, relevant])
    assert finding.legal_basis == []
    reasons = {d.section_id: d.reason for d in finding.dropped_citations}
    assert "short title" in reasons[short_title.section_id]
    assert reasons[arbitration.section_id] == "not the same topic"
    assert reasons[relevant.section_id] == "weak reason"

    # Shown on the results page as "Retrieved, not relied on" with the reason
    rows = analysis_view._evidence_rows(finding, [short_title, arbitration, relevant])
    assert {r["status"] for r in rows} == {"not_relied"}
    assert any(r["reason"] == "not the same topic" for r in rows)


def test_bangla_clause_topics_use_the_glossary():
    terms = la.checks.clause_topic_terms("অগ্রিম ও জামানত",
                                         "ভাড়াটিয়া ৪৫,০০০ টাকা জামানত দিবেন।")
    assert la.checks.section_topic_terms(item(3)) & terms      # "deposit"


def test_finished_results_are_saved_and_reload_after_restart(tmp_path):
    from app.services.analysis_jobs import JobStore, StoredIntake

    result, data = _finished()

    async def runner(job, stored):
        job.analysis_input = data.model_copy(update={"user_role": "Tenant"})
        job.result = result

    async def go():
        store = JobStore(results_dir=tmp_path)
        job = store.start("a" * 32, StoredIntake(IntakeResult(
            agreement_type="house_rent", language="en"), "text"), runner,
            user_role="Tenant")
        await job.task
        return job

    job = asyncio.run(go())
    saved = tmp_path / f"{job.job_id}.json"
    assert saved.is_file()
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["input"]["agreement_text"] == ""   # full text not kept

    restarted = JobStore(results_dir=tmp_path)        # "after a restart"
    again = restarted.get(job.job_id)
    assert again.status == "done" and again.user_role == "Tenant"
    assert again.result.model_dump() == result.model_dump()
    context = analysis_view.build_results_context(again.result, again.analysis_input)
    assert context["counts"]["red"] == 1

    # Expired from memory: read back from disk on request
    restarted._jobs.clear()
    assert restarted.get(job.job_id).status == "done"
    assert restarted.get("f" * 32) is None
    assert restarted.get("../" + job.job_id) is None


def test_saved_result_page_works_in_a_new_app(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.services.analysis_jobs import AnalysisJob, JobStore

    result, data = _finished()
    JobStore(results_dir=tmp_path).save(AnalysisJob(
        job_id="b" * 32, intake_id="", status="done",
        result=result, analysis_input=data))

    monkeypatch.setenv("TOR_LAW_ANALYSIS_RESULTS_DIR", str(tmp_path))
    with TestClient(create_app(), client=("127.0.0.1", 5000)) as client:
        page = client.get(f"/legal-analysis/jobs/{'b' * 32}/view")
    assert page.status_code == 200
    assert "Avoid signing as written" in page.text


def test_context_window_fits_the_prompt():
    small = [{"role": "user", "content": "x" * 3000}]
    assert la.num_ctx_for(small, 1400) == 4096
    bangla = [{"role": "user", "content": "ভ" * 3000}]      # 9000 bytes
    assert la.num_ctx_for(bangla, 1400) == 6144
    huge = [{"role": "user", "content": "x" * 100000}]
    assert la.num_ctx_for(huge, 1400) == la.NUM_CTX_STEPS[-1]


def test_summary_law_claims_are_filtered_too():
    data = analysis_input(evidence=[[], []])
    findings = {"findings": [model_finding("clause-1", "yellow", basis_type="evidence_gap"),
                             model_finding("clause-2", "green", basis_type="evidence_gap")]}
    claim = ("Two clauses were reviewed and one needs attention. Rent receipts "
             "are not required by law. Sources are pending legal review.")
    result = run(data, FakeChat(findings, summary_reply(claim)))
    assert result.summary_source == "model"
    assert "law" not in result.overall_summary.replace("legal", "")
    assert result.overall_summary.startswith("Two clauses were reviewed")

    # Nothing useful left: the template is used
    result = run(data, FakeChat(findings, summary_reply(
        "Under Bangladesh law this agreement is fully enforceable.")))
    assert result.summary_source == "template"


def test_fields_emptied_by_the_claim_filter_get_safe_text():
    finding = _validate(model_finding(
        "clause-1", "red", basis=["doc-rent:v2:s3"],
        recommendation="Remove it because the Act forbids it.",
        future_consequence="This is illegal."))
    assert finding.recommendation == la.EMPTY_RECOMMENDATION["red"]
    assert finding.future_consequence == ""
    html_context = analysis_view.build_results_context(
        la.AnalysisResult(overall_summary="x", risk_counts=la.RiskCounts(red=1),
                          findings=[finding], model="fake", elapsed_seconds=1,
                          evidence_mode="pending_review"), analysis_input())
    from app.config import templates
    html = templates.get_template("legal_analysis/results.html").render(
        request=None, **html_context)
    assert "Possible future issue" not in html          # empty line hidden
    assert la.EMPTY_RECOMMENDATION["red"] in html


# ------------------------------------------
# Source transparency, tone fields, example, coverage note
# ------------------------------------------

def _render(result, data):
    from app.config import templates
    context = analysis_view.build_results_context(result, data)
    return context, templates.get_template("legal_analysis/results.html").render(
        request=None, **context)


def test_trigger_quote_must_be_real_clause_words():
    clause = "The Tenant shall pay a deposit of six months' rent; the Landlord\n may  keep it for any reason."
    kept = _validate(model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                                   trigger_quote='"the Landlord may keep it for any reason"'),
                     text=clause)
    assert kept.trigger_quote == "the Landlord may keep it for any reason"

    invented = _validate(model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                                       trigger_quote="the Landlord may keep all money forever"),
                         text=clause)
    assert invented.trigger_quote is None

    result = run(analysis_input(), FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                      trigger_quote="words that are not in the clause"),
        model_finding("clause-2", "green")]}, summary_reply()))
    _, html = _render(result, analysis_input())
    assert "Clause words:" not in html
    assert "words that are not in the clause" not in html


def test_source_line_is_filled_by_code_not_by_the_model():
    data = analysis_input()
    result = run(data, FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                      title="The owner can keep your whole deposit",
                      trigger_quote="the Landlord may keep it for any reason"),
        model_finding("clause-2", "green")]}, summary_reply()))
    context, html = _render(result, data)
    red = context["findings_by_flag"]["red"][0]
    green = context["findings_by_flag"]["green"][0]
    assert red["title"] == "The owner can keep your whole deposit"
    assert red["based_on"] == [
        "Fictional Rent Act, Section 10 — Prohibition on premium "
        "(uploaded legal source, pending legal review)"]
    assert green["based_on"] == ["the clause wording"]
    assert "Based on:</strong> Fictional Rent Act, Section 10" in html
    assert "Clause words:</strong> “the Landlord may keep it for any reason”" in html

    # Expanded "Legal source" panel: code-filled details and the excerpt
    source = red["legal_evidence"][0]
    assert source["document_id"] == "doc-rent" and source["version"] == 2
    assert source["pages"] == "not recorded"
    assert "security deposit" in source["excerpt"]
    assert source["explanation"] == "It limits the security deposit a landlord may take."
    assert "Legal source" in html and "How it applies:" in html

    # A red / yellow with no accepted section says so plainly
    bare = run(data, FakeChat({"findings": [
        model_finding("clause-1", "yellow", basis_type="contract_wording_only"),
        model_finding("clause-2", "green")]}, summary_reply()))
    yellow = analysis_view.build_results_context(bare, data)["findings_by_flag"]["yellow"][0]
    assert yellow["based_on"] == [analysis_view.NO_SOURCE_LINE]


def test_rejected_sections_are_listed_under_searched_but_not_used():
    definitions = item(1, section="2", heading="Section 2. Definitions", title="Definitions",
                       excerpt="In this Act, unless the context otherwise requires, "
                               "deposit means any sum.")
    arbitration = item(2, section="12", heading="Section 12. Appointment of arbitrators",
                       title="Appointment of arbitrators",
                       excerpt="The parties may agree on the arbitrator.")
    data = analysis_input(evidence=[[item(3), definitions, arbitration], []])
    reply = model_finding("clause-1", "red", basis=["doc-rent:v2:s3"])
    reply["legal_basis"].append({"section_id": definitions.section_id,
                                 "how_it_applies": "Defines what a deposit is for this clause."})
    result = run(data, FakeChat({"findings": [reply, model_finding("clause-2", "green")]},
                                summary_reply()))
    _, html = _render(result, data)
    assert "Searched but not used (2)" in html
    assert "Section 2 — Definitions" in html and "definitions or short title section" in html
    assert "Section 12 — Appointment of arbitrators" in html
    assert "not chosen by the analysis as relevant" in html


def test_example_is_for_red_and_yellow_only_and_filtered_for_law_claims():
    green = _validate(model_finding("clause-1", "green", basis_type="contract_wording_only",
                                    example="Your cousin pays rent on time and nothing goes wrong."))
    assert green.example == ""

    yellow = _validate(model_finding(
        "clause-1", "yellow", basis_type="contract_wording_only",
        example="You pay ৳60,000 and move out. The owner keeps it all. "
                "Under Bangladesh law you are entitled to get it back."))
    assert yellow.example == "You pay ৳60,000 and move out. The owner keeps it all."
    assert la.checks.LEGAL_CLAIM_NOTE in yellow.limitations

    data = analysis_input()
    result = run(data, FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"],
                      example="You pay the deposit and the owner keeps it."),
        model_finding("clause-2", "green", example="Should not be shown.")]},
        summary_reply()))
    _, html = _render(result, data)
    assert "Example:</strong> You pay the deposit and the owner keeps it." in html
    assert "Should not be shown." not in html


def test_coverage_note_lists_topics_without_an_accepted_section():
    clauses = [
        ("Security Deposit", CLAUSES[0][1]),
        ("Subletting", "The tenant may not sublet without permission."),
        ("Alterations", "No changes to the flat without written consent."),
        ("Signatures", "Signed by both parties."),           # rule: not listed
    ]
    data = analysis_input(clauses, evidence=[[item(3)], [], [], []])
    result = run(data, FakeChat({"findings": [
        model_finding("clause-1", "red", basis=["doc-rent:v2:s3"]),
        model_finding("clause-2", "yellow", basis_type="evidence_gap")]},
        {"findings": [model_finding("clause-3", "yellow", basis_type="evidence_gap")]},
        summary_reply()))
    assert result.coverage_gaps == ["subletting", "alterations"]
    note = ("The uploaded laws had no matching section for: subletting, alterations. "
            "Uploading fuller legal sources in the admin portal may improve these findings.")
    assert note in result.limitations
    _, html = _render(result, data)
    assert note in html


def test_excerpt_puts_the_most_relevant_sentence_first():
    text = ("This Act applies to all premises. No person shall demand a security "
            "deposit in addition to the rent. The Controller may fix the rent.")
    out = la.checks.ordered_excerpt(text, "the landlord may keep the security deposit")
    assert out.startswith("No person shall demand a security deposit")
    assert len(la.checks.ordered_excerpt("word " * 400, "word", 600)) <= 602


def test_bangla_number_first_section_reference_counts_as_cited():
    assert la.checks.section_numbers_in("এটি আইনের ১৩ ধারার বিপরীত।") == {"13"}
    assert la.checks.section_numbers_in("১০ নম্বর ধারা অনুযায়ী") == {"10"}
    reply = model_finding(
        "clause-1", "red", basis=["doc-rent:v2:s3"],
        risk_reason="জামানত ফেরতের কোনো তারিখ নেই। এটি আইনের ১০ ধারার বিপরীত।")
    from app.schemas.analysis import ModelFinding
    kept = la.validate_finding(ModelFinding(**reply), "clause-1", CLAUSES[0][0],
                               CLAUSES[0][1], [item(3)], language="bn")
    assert kept.risk_reason == reply["risk_reason"]          # s.10 is cited

    emptied = la.validate_finding(ModelFinding(**model_finding(
        "clause-1", "red", basis_type="contract_wording_only",
        risk_reason="আইন অনুযায়ী এটি নিষিদ্ধ।", recommendation="আইন মেনে চলুন।",
        confidence="high")),
        "clause-1", CLAUSES[0][0], CLAUSES[0][1], [item(3)], language="bn")
    assert emptied.risk_reason == la.EMPTY_REASON_BN["red"]
    assert emptied.recommendation == la.EMPTY_RECOMMENDATION_BN["red"]


def test_excerpt_keeps_sentences_whole_and_drops_index_markers():
    text = ("Source PDF page(s): 15 No person shall demand a premium or give\n"
            "any assurance that such a sum will be received; or (b) demand a "
            "security deposit in addition to the rent.")
    out = la.checks.ordered_excerpt(text, "security deposit")
    assert "Source PDF" not in out
    assert out.startswith("or (b) demand a security deposit")
    assert "premium or give any assurance" in out          # not cut at the line break


def test_proposed_wording_is_not_treated_as_a_law_claim():
    finding = _validate(model_finding(
        "clause-1", "yellow", basis_type="contract_wording_only",
        recommendation='Ask to add: "The tenant is entitled to a refund within 30 days."',
        suggested_wording="The deposit is legally refundable within 30 days of moving out.",
        risk_reason="The owner's wording doesn't say when you get it back. "
                    "The law requires a refund."))
    assert finding.recommendation == 'Ask to add: "The tenant is entitled to a refund within 30 days."'
    assert finding.suggested_wording == ("The deposit is legally refundable within "
                                         "30 days of moving out.")
    # Outside quotes the claim still goes (apostrophes do not open quotes)
    assert finding.risk_reason == "The owner's wording doesn't say when you get it back."

    # An uncited section number is removed even from proposed wording
    numbered = _validate(model_finding(
        "clause-1", "yellow", basis_type="contract_wording_only",
        suggested_wording="As required by Section 99, the deposit is refunded."))
    assert numbered.suggested_wording is None
