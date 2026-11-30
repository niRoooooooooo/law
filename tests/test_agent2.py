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
    ("Signatures", "Signed by both parties."),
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
        "clause_id": clause_id, "relevant_section_ids": [b for b in basis],
        "risk_level": level, "risk_reason": f"Reason for {clause_id}.",
        "future_consequence": "Money may be lost.",
        "recommendation": "Ask for a refund condition.",
        "suggested_wording": "The deposit shall be refunded within 30 days."
        if level != "green" else "",
        "legal_basis": [{"section_id": b, "how_it_applies": "It limits deposits."}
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
    assert progress == [(2, 5), (4, 5), (5, 5)]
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
            chat=FakeChat({"findings": [model_finding("clause-1", "green"),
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
