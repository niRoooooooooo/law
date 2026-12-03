"""
Agent 3 (Independent Verifier): deterministic checks a-j, the rules that
apply its outcome, badges, audit trail, recount and failure handling.

Every model call is a FAKE; the repository is a small in-memory fake.
"""

import asyncio
import json

import pytest

from app.agents import verifier as v
from app.schemas.analysis import (
    AnalysisResult, Finding, LegalBasisItem, ModelVerification, RiskCounts)
from app.schemas.evidence import ClauseEvidence, EvidenceItem, EvidenceReport
from app.schemas.intake import ExtractedClause
from app.schemas.review import LegalAnalysisInput
from app.services import analysis_view


DOC = "0000aaaa-0000-4000-8000-000000000001"
S10_TEXT = ("No person shall, in consideration of the grant of a tenancy, demand or "
            "receive any premium, salami, security deposit or similar sum in addition "
            "to the rent. No person shall demand more than one month's rent in advance "
            "without the approval of the Controller.")
S18_TEXT = ("So long as the tenant pays the full amount of rent permissible under this "
            "Act, no order for recovery of possession shall be made.")
S08_TEXT = "Where the landlord makes an improvement, the rent may be increased."


class FakeRepo:
    def __init__(self, status="pending_legal_review", active=True):
        self.status, self.active = status, active
        self.sections = [
            {"heading": "Section 8. Increase of rent for improvements", "content": S08_TEXT,
             "title": "Increase of rent for improvements", "section_number": "8"},
            {"heading": "Section 10. Prohibition on premium", "content": S10_TEXT,
             "title": "Prohibition on demand of premium and similar payments",
             "section_number": "10"},
            {"heading": "Section 18. Protection against eviction", "content": S18_TEXT,
             "title": "Protection against eviction where permissible rent is paid",
             "section_number": "18"},
        ]

    def get_document(self, document_id, version=None):
        if document_id != DOC or version != 2:
            raise FileNotFoundError("no such document")
        return {"source": {"title": "Premises Rent Control Act, 1991", "is_active": self.active,
                           "archived": False, "verification_status": self.status,
                           "is_demo": False},
                "sections": self.sections}


def sid(index):
    return f"{DOC}:v2:s{index}"


def ev_item(index, *, excerpt=None, warnings=()):
    section = FakeRepo().sections[index]
    return EvidenceItem(
        source_document_id=DOC, source_title="Premises Rent Control Act, 1991", version=2,
        section_id=sid(index), section_index=index, section_heading=section["heading"],
        excerpt=excerpt if excerpt is not None else section["content"][:120],
        excerpt_is_full_section=False, relevance_score=5.0, jurisdiction="BD",
        verification_status="pending_legal_review", is_demo=False,
        source_label="UNVERIFIED source - pending legal review",
        section_number=section["section_number"], section_title=section["title"],
        conflict_warnings=list(warnings))


def data_for(clauses, evidence, context=None):
    report = EvidenceReport(
        mode="pending_review", agreement_type="house_rent", jurisdiction="BD",
        jurisdiction_status="established", jurisdiction_basis="named",
        eligible_source_count=1, excluded_by_mode_count=0,
        clauses=[ClauseEvidence(
            clause_id=f"clause-{n}", clause_title=t, clause_exact_text=x,
            clause_text_source="agreement_text", retrieved_evidence=evidence[n - 1],
            retrieval_status="evidence_found" if evidence[n - 1] else "no_relevant_evidence",
        ) for n, (t, x) in enumerate(clauses, 1)])
    return LegalAnalysisInput(
        agreement_text="", agreement_type="house_rent", agreement_language="en",
        user_role="Tenant", parties=["A", "B"],
        user_role_note="You are reviewing for the user, called 'Tenant'.",
        user_role_context=context or {"name": None, "label": "Tenant",
                                      "other_name": None, "other_label": "Landlord"},
        clauses=[ExtractedClause(title=t, exact_text=x) for t, x in clauses],
        evidence=report)


def finding(n, title, text, level="red", cites=(), **extra):
    basis = [LegalBasisItem(section_id=sid(i), source_title="Premises Rent Control Act, 1991",
                            section_number=FakeRepo().sections[i]["section_number"]
                            if isinstance(i, int) else None,
                            how_it_applies=how)
             for i, how in cites]
    values = dict(clause_id=f"clause-{n}", clause_title=title, clause_ids=[f"clause-{n}"],
                  risk_level=level, original_clause=text, headline=f"Issue {n}",
                  problem="The clause asks for too much money." if level != "green" else "",
                  risk_reason="The clause is a problem for you.",
                  recommendation="Ask to change it.", legal_basis=basis,
                  basis_type="legal_evidence" if basis else "contract_wording_only",
                  evidence_status="pending_review" if basis else "unavailable",
                  confidence="medium")
    values.update(extra)
    return Finding(**values)


DEPOSIT = ("Security Deposit", "The Tenant shall pay a security deposit of BDT 60,000.")
EVICTION = ("Eviction", "The Landlord may evict the Tenant at any time even if rent is paid.")
RENT = ("Monthly Rent", "The Tenant shall pay rent of BDT 20,000 by the 5th day of each month.")
REPAIRS = ("Repairs", "The Landlord must repair the roof; minor repairs are not specified.")
REPLACE = ("Replacement", "If the flat is unusable the Landlord has to provide another flat.")


class FakeVerifier:
    """Queued ModelVerification replies (dicts / strings / exceptions)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, messages, schema, model, num_predict):
        self.calls.append(json.loads(messages[1]["content"]))
        reply = self.replies.pop(0) if self.replies else RuntimeError("no reply")
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def ok(citations=(), flag="yes", rec=True, over=False, side="not_applicable",
       reason="The section supports the claim."):
    return {"citations": [{"section_id": s, "support": sup, "quote": q}
                          for s, sup, q in citations],
            "flag_justified": flag, "recommendation_consistent": rec,
            "overconfident": over, "explains_correct_side": side, "reason": reason}


def result_of(findings):
    return AnalysisResult(
        overall_summary="x", risk_counts=v.recount(findings), findings=findings,
        model="fake", elapsed_seconds=1, evidence_mode="pending_review")


def verify(findings, data, chat, repo=None):
    return asyncio.run(v.verify_result(result_of(findings), data, repository=repo or FakeRepo(),
                                       chat=chat, model="fake"))


S10_QUOTE = ("No person shall, in consideration of the grant of a tenancy, demand or receive "
             "any premium, salami, security deposit or similar sum in addition to the rent.")


# ------------------------------------------
# Deterministic checks
# ------------------------------------------

def test_a_citation_missing_is_removed_and_red_becomes_yellow_with_audit_trail():
    data = data_for([DEPOSIT], [[ev_item(1)]])
    f = finding(1, *DEPOSIT, cites=[(1, "Section 10 limits deposits.")])
    f.legal_basis.append(LegalBasisItem(section_id=f"{DOC}:v2:s99", source_title="Act",
                                        section_number="99", how_it_applies="Made up."))
    out = verify([f], data, FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)]))).findings[0]
    assert [b.section_id for b in out.legal_basis] == [sid(1)]
    assert "citation_missing" in out.verification.issues
    assert out.verification.status == "adjusted"
    assert [b.section_id for b in out.verification.original_legal_basis] == [sid(1), f"{DOC}:v2:s99"]
    assert out.risk_level == "red"          # one valid citation left

    # Old version / unknown document: every citation gone -> red becomes yellow
    lone = finding(1, *DEPOSIT, cites=[(1, "Section 10 limits deposits.")])
    gone = verify([lone], data, FakeVerifier(ok()), repo=FakeRepo(active=False)).findings[0]
    assert gone.legal_basis == [] and gone.risk_level == "yellow"
    assert gone.verification.original_risk_level == "red"
    assert gone.verification.original_confidence == "medium"
    assert v.NOTE_RED_LOST_CITATIONS in gone.verification.notes


def test_b_excerpt_mismatch_is_removed():
    data = data_for([DEPOSIT], [[ev_item(1, excerpt="No person shall ever take a deposit "
                                                     "larger than two months of rent.")]])
    out = verify([finding(1, *DEPOSIT, cites=[(1, "Section 10 limits deposits.")])],
                 data, FakeVerifier(ok())).findings[0]
    assert "excerpt_mismatch" in out.verification.issues and out.legal_basis == []


def test_b_excerpt_match_ignores_whitespace_and_cut_marks():
    assert v.contains_text(S10_TEXT, "No  person shall,\nin consideration of the grant …")
    assert not v.contains_text(S10_TEXT, "No person shall ever")


def test_c_status_mismatch_adds_a_note():
    data = data_for([DEPOSIT], [[ev_item(1)]])
    out = verify([finding(1, *DEPOSIT, cites=[(1, "Section 10 limits deposits.")])], data,
                 FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)])),
                 repo=FakeRepo(status="demo")).findings[0]
    assert "status_mismatch" in out.verification.issues
    assert any("now 'demo'" in n for n in out.verification.notes)


def test_d_hidden_warning_is_added():
    warning = "An amended version of this section exists."
    data = data_for([DEPOSIT], [[ev_item(1, warnings=[warning])]])
    out = verify([finding(1, *DEPOSIT, cites=[(1, "Section 10 limits deposits.")])], data,
                 FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)]))).findings[0]
    assert "warning_not_shown" in out.verification.issues
    assert warning in out.limitations
    # Only a note was added (no flag / citation / visible text change): ✅ with the note
    assert out.verification.status == "confirmed"
    assert any(warning in n for n in out.verification.notes)


def test_e_trigger_quote_not_in_clause_is_removed():
    data = data_for([RENT], [[]])
    f = finding(1, *RENT, level="green", trigger_quote="pay whatever the landlord asks")
    out = verify([f], data, FakeVerifier()).findings[0]
    assert out.trigger_quote is None and "trigger_not_in_clause" in out.verification.issues


def test_f_red_with_duty_on_the_other_side_becomes_yellow():
    data = data_for([REPLACE], [[]])
    out = verify([finding(1, *REPLACE, problem="The landlord has to give another flat.")],
                 data, FakeVerifier(ok(side="yes"))).findings[0]
    assert "role_mismatch" in out.verification.issues
    assert out.risk_level == "yellow" and out.verification.original_risk_level == "red"


def test_g_topic_mismatch_on_stored_title_is_removed():
    data = data_for([RENT, REPAIRS], [[ev_item(2)], [ev_item(0)]])
    rent = finding(1, *RENT, level="yellow", cites=[(2, "Section 18 protects tenants who pay rent.")])
    repairs = finding(2, *REPAIRS, level="yellow", cites=[(0, "Section 8 covers improvements.")])
    out = verify([rent, repairs], data, FakeVerifier(ok(), ok())).findings
    assert all("topic_mismatch" in f.verification.issues for f in out)
    assert all(f.legal_basis == [] for f in out)
    assert all(f.risk_level == "yellow" for f in out)      # never stricter


def test_h_law_statement_without_citation_is_removed():
    data = data_for([RENT], [[]])
    f = finding(1, *RENT, level="green",
                risk_reason="The rent and date are clear. The law requires payment by bank transfer.")
    out = verify([f], data, FakeVerifier()).findings[0]
    assert out.risk_reason == "The rent and date are clear."
    assert "legal_claim_unsupported" in out.verification.issues


def test_i_counts_and_verdict_are_recomputed():
    data = data_for([REPLACE, RENT], [[], []])
    findings = [finding(1, *REPLACE), finding(2, *RENT, level="green")]
    before = result_of(findings)
    assert analysis_view.overall_verdict(before)["label"] == "High Risk"
    after = asyncio.run(v.verify_result(before, data, repository=FakeRepo(),
                                        chat=FakeVerifier(ok(side="yes")), model="fake"))
    assert after.risk_counts.model_dump() == {"red": 0, "yellow": 1, "green": 1, "not_analysed": 0}
    assert analysis_view.overall_verdict(after)["label"] == "Needs Changes"


def test_j_wrong_side_wording_is_replaced_by_code():
    renter = {"name": "Mr. Alpha", "label": "First Party",
              "other_name": "Mr. Oscar", "other_label": "Second Party"}
    clause = ("Replacement", "If the vehicles are not available the second party has to "
                             "provide replacement.")
    data = data_for([clause], [[]], context=renter)
    f = finding(1, *clause, level="yellow",
                headline="You must provide replacement vehicles",
                problem="You have to supply replacements with no limit on cost.",
                risk_reason="You must find and pay for replacement vehicles.",
                example="Your car breaks down and you must rent another one.",
                future_consequence="You may face high costs.",
                recommendation="Ask to cap what you must pay for replacements.")
    out = verify([f], data, FakeVerifier(ok(side="no"))).findings[0]
    assert out.headline == "This duty is on Second Party, not on you"
    assert out.risk_reason == ("This clause requires Second Party (Mr. Oscar) to provide "
                               "replacement. It does not put this duty on you.")
    assert out.example == "" and out.future_consequence == ""
    assert out.risk_level == "green"                       # problem was the other side's duty
    assert v.NOTE_WRONG_SIDE_GREEN in out.verification.notes
    assert out.verification.original_risk_level == "yellow"
    assert out.verification.original_headline == "You must provide replacement vehicles"
    assert out.recommendation.startswith("No change needed for you")

    # A real problem for the user remains: stays yellow, text still corrected
    keep = finding(1, *clause, level="yellow", headline="You must provide replacements",
                   problem="The clause does not say how fast a replacement must arrive.")
    kept = verify([keep], data, FakeVerifier(ok(side="no"))).findings[0]
    assert kept.risk_level == "yellow" and kept.headline.startswith("This duty is on")

    # duty_on not "other side" (code): never changed by the model alone
    own = ("Payment", "The first party will pay the monthly rent.")
    mine = verify([finding(1, *own, level="yellow", headline="You must pay rent")],
                  data_for([own], [[]], context=renter), FakeVerifier(ok(side="no"))).findings[0]
    assert mine.headline == "You must pay rent" and mine.risk_level == "yellow"


def test_correct_finding_is_confirmed_and_unchanged():
    data = data_for([DEPOSIT, EVICTION], [[ev_item(1)], [ev_item(2)]])
    deposit = finding(1, *DEPOSIT, cites=[(1, "Section 10 bars a deposit on top of rent.")])
    eviction = finding(2, *EVICTION, cites=[(2, "Section 18 bars eviction while rent is paid.")])
    chat = FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)]),
                        ok([(sid(2), "supports", S18_TEXT)]))
    out = verify([deposit, eviction], data, chat).findings
    for before, after in zip([deposit, eviction], out):
        assert after.verification.status == "confirmed"
        assert after.risk_level == before.risk_level == "red"
        assert after.legal_basis == before.legal_basis and after.confidence == "medium"
    # The model saw the STORED text and no example / summary / confidence
    sent = chat.calls[0]
    assert sent["sections"][0]["text"] == " ".join(S10_TEXT.split())
    assert "example" not in json.dumps(sent["claim"]) and "confidence" not in sent["claim"]


# ------------------------------------------
# Model outcome rules
# ------------------------------------------

def _one(outcome, level="red", how="Section 10 bars a deposit on top of rent."):
    data = data_for([DEPOSIT], [[ev_item(1)]])
    return verify([finding(1, *DEPOSIT, level=level, cites=[(1, how)])], data,
                  FakeVerifier(outcome)).findings[0]


@pytest.mark.parametrize("support", ["does_not_support", "unrelated"])
def test_unsupported_or_unrelated_citation_is_removed(support):
    out = _one(ok([(sid(1), support, "")], reason="Section 10 says nothing about returning deposits."))
    assert out.legal_basis == [] and out.risk_level == "yellow"
    # The reason never mentions the internal check (users may see it)
    assert "second check" not in out.verification.removed_citations[0].reason.lower()
    assert out.verification.removed_citations[0].reason
    assert out.dropped_citations[-1].section_id == sid(1)


def test_partly_supported_or_unquoted_citation_lowers_confidence():
    out = _one(ok([(sid(1), "partly", S10_QUOTE)]))
    assert out.legal_basis and out.confidence == "low" and v.NOTE_PARTLY in out.verification.notes
    invented = _one(ok([(sid(1), "supports", "Deposits must be returned in 30 days.")]))
    assert invented.confidence == "low" and "quote_not_found" in invented.verification.issues


@pytest.mark.parametrize("flag", ["too_severe", "wrong_side"])
def test_too_severe_or_wrong_side_makes_red_yellow_never_green(flag):
    # Red without a confirmed citation: becomes yellow
    data = data_for([EVICTION], [[]])
    red = verify([finding(1, *EVICTION)], data, FakeVerifier(ok(flag=flag))).findings[0]
    assert red.risk_level == "yellow" and red.verification.original_risk_level == "red"
    partly = _one(ok([(sid(1), "partly", S10_QUOTE)], flag=flag))
    assert partly.risk_level == "yellow"
    yellow = _one(ok([(sid(1), "supports", S10_QUOTE)], flag=flag), level="yellow")
    assert yellow.risk_level == "yellow"


def test_red_backed_by_a_confirmed_citation_is_not_downgraded_for_too_severe():
    out = _one(ok([(sid(1), "supports", S10_QUOTE)], flag="too_severe", over=True))
    assert out.risk_level == "red" and out.confidence == "medium"
    assert out.verification.status == "closer_look"
    assert v.NOTE_CLOSER_LOOK in out.verification.notes
    # wrong_side is still applied even with a citation
    side = _one(ok([(sid(1), "supports", S10_QUOTE)], flag="wrong_side"))
    assert side.risk_level == "yellow"


def test_too_mild_only_suggests_a_closer_look():
    out = _one(ok([(sid(1), "supports", S10_QUOTE)], flag="too_mild"), level="yellow")
    assert out.risk_level == "yellow" and out.verification.status == "closer_look"
    assert v.NOTE_CLOSER_LOOK in out.verification.notes


def test_overconfident_and_inconsistent_recommendation():
    out = _one(ok([(sid(1), "partly", S10_QUOTE)], over=True, rec=False))
    assert out.confidence == "low"
    assert v.NOTE_OVERCONFIDENT in out.verification.notes
    assert v.NOTE_RECOMMENDATION in out.verification.notes
    assert out.risk_level == "red"


def test_only_reds_cited_contradictions_and_other_side_duties_go_to_the_model():
    utilities = ("Utilities", "Water and gas charges are not specified.")
    data = data_for([DEPOSIT, RENT, REPLACE, utilities],
                    [[ev_item(1)], [], [], []])
    findings = [finding(1, *DEPOSIT, level="yellow", cites=[(1, "Section 10 bars a deposit.")]),
                finding(2, *RENT, level="green"),
                finding(3, *REPLACE, level="yellow", problem="The timing is vague."),
                finding(4, *utilities, level="yellow"),
                finding(5, "Rent / Notice", "x", kind="contradiction", clause_ids=[])]
    chat = FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)]), ok(side="yes"), ok())
    out = verify(findings, data, chat).findings
    assert len(chat.calls) == 3
    assert [f.verification.checked_by for f in out] == ["model", "rules", "model", "rules", "model"]
    assert out[1].verification.status == "rules_only"


def test_bad_json_twice_gives_not_checked_but_rules_still_apply():
    data = data_for([RENT], [[]])
    f = finding(1, *RENT, risk_reason="It is unclear. The law requires a receipt.")
    out = verify([f], data, FakeVerifier("not json", "{}")).findings[0]
    assert out.verification.checked_by == "rules"
    assert out.risk_reason == "It is unclear."          # rule check h still applied
    assert out.verification.status == "adjusted"
    plain = verify([finding(1, *RENT)], data, FakeVerifier("x", "y")).findings[0]
    assert plain.verification.status == "not_checked" and plain.risk_level == "red"


def test_total_failure_keeps_agent2_results_with_a_note():
    class Broken:
        def get_document(self, *_):
            raise RuntimeError("disk gone")
    data = data_for([DEPOSIT], [[ev_item(1)]])
    f = finding(1, *DEPOSIT, cites=[(1, "Section 10 bars a deposit.")])

    def boom(*_args, **_kwargs):
        raise RuntimeError("verifier crashed")
    import unittest.mock as mock
    with mock.patch.object(v, "deterministic_checks", boom):
        out = asyncio.run(v.verify_result(result_of([f]), data, repository=Broken(),
                                          chat=FakeVerifier(), model="fake"))
    assert out.verification_status == "failed"
    assert out.findings[0].risk_level == "red" and out.findings[0].legal_basis == f.legal_basis
    # Logged only: Agent 2's results are shown normally, with no note
    assert v.FAILED_NOTE not in out.limitations
    assert out.findings[0].verification.status == "not_checked"
    from app.config import templates
    html = templates.get_template("legal_analysis/results.html").render(
        request=None, **analysis_view.build_results_context(out, data))
    assert "Avoid signing as written" in html
    assert "second check" not in html.lower()


# ------------------------------------------
# Badges, summary line, rendering, job flow
# ------------------------------------------

@pytest.mark.parametrize("status, icon, text", [
    ("confirmed", "✅", "Checked: citation supports this finding"),
    ("adjusted", "⚠️", "Adjusted after a second check"),
    ("closer_look", "🔎", "Second check suggests a closer look"),
    ("rules_only", "⚪", "Checked by rules only"),
    ("not_checked", "⏸", "Second check could not run"),
])
def test_badge_per_outcome(status, icon, text):
    from app.schemas.analysis import Verification
    f = finding(1, *DEPOSIT, level="yellow", cites=[(1, "Section 10.")],
                verification=Verification(status=status, original_risk_level="red",
                                          notes=["Changed from red to yellow."]))
    badge = analysis_view.verification_badge(f)
    assert (badge["icon"], badge["text"]) == (icon, text)
    assert badge["originally"] == "Red"


def test_summary_line_and_rendered_badges():
    data = data_for([DEPOSIT, REPLACE, RENT], [[ev_item(1)], [], []])
    findings = [finding(1, *DEPOSIT, cites=[(1, "Section 10 bars a deposit on top of rent.")]),
                finding(2, *REPLACE),
                finding(3, *RENT, level="green")]
    result = verify(findings, data, FakeVerifier(ok([(sid(1), "supports", S10_QUOTE)]),
                                                 ok(side="yes")))
    assert result.verification_summary == (
        "Second check: 1 confirmed, 1 adjusted, 1 checked by rules only.")
    from app.config import templates
    # Users never see the internal check ...
    html = templates.get_template("legal_analysis/results.html").render(
        request=None, **analysis_view.build_results_context(result, data))
    for hidden in ("Second check", "second check", "Checked:", "Adjusted after",
                   "Originally:", "✅", "⚠️", "🔎", "⚪", "⏸", "Agent 3", "verifier"):
        assert hidden not in html, hidden
    # ... except in the local-only debug view
    debug = templates.get_template("legal_analysis/results.html").render(
        request=None, **analysis_view.build_results_context(result, data, debug=True))
    assert "✅ Checked: citation supports this finding" in debug
    assert "⚠️ Adjusted after a second check</strong> — Originally: Red" in debug


def test_job_runs_agent2_then_agent3(monkeypatch):
    from tests.test_agent2 import (AGREEMENT, FakeChat, _fake_intake, _wait_done,
                                   model_finding, part_b_reply, summary_reply)
    from tests.test_security import make_client
    from app.agents import legal_analysis as la

    _fake_intake(monkeypatch)
    monkeypatch.setattr(la, "chat_with_ollama", FakeChat(
        {"findings": [model_finding("clause-1", "red")]},
        {"findings": [model_finding("clause-2", "green")]},
        part_b_reply(), summary_reply()))
    monkeypatch.setattr(v, "chat_with_ollama", FakeVerifier(ok()))
    with make_client(client_host="127.0.0.1") as client:
        page = client.post("/intake/analyze", data={
            "agreement_type": "house_rent", "agreement_text": AGREEMENT}).text
        intake_id = page.split('name="intake_id" value="')[1].split('"')[0]
        started = client.post("/legal-analysis/jobs", data={"intake_id": intake_id},
                              headers={"Accept": "application/json"}).json()
        status = _wait_done(client, started["status_url"])
        assert status["status"] == "done" and status["phase"] == "finishing"
        assert status["result"]["verification_status"] == "done"
        html = client.get(started["view_url"]).text
    assert "Second check:" not in html               # runs silently


def test_progress_text_for_the_last_step():
    from app.services.analysis_flow import progress_view
    from types import SimpleNamespace
    job = SimpleNamespace(status="running", phase="finishing", done=2, total=9)
    assert progress_view(job) == {"text": "Finishing up…", "percent": 95}


def test_j_headline_saying_you_lose_on_an_other_side_duty_is_corrected():
    renter = {"name": "Mr. Alpha", "label": "First Party",
              "other_name": "Mr. Oscar", "other_label": "Second Party"}
    clause = ("Documents", "If not, the second party has to accept any decision the first "
                           "party takes.")
    data = data_for([clause], [[]], context=renter)
    f = finding(1, *clause, level="yellow", headline="You lose control if documents are late",
                problem="The clause gives you unlimited power without a fair process.",
                risk_reason="This rule lets you take any action if documents are late.")
    out = verify([f], data, FakeVerifier(ok(side="yes"))).findings[0]
    assert out.headline == "This duty is on Second Party, not on you"
    assert "accept any decision the first party takes" in out.risk_reason
    assert out.risk_level == "yellow"        # a problem remains: not turned green



# ------------------------------------------
# Small fixes: contradictions, badge accuracy, too_mild, status line
# ------------------------------------------

def test_1_model_never_downgrades_a_contradiction():
    data = data_for([("Termination", "The Landlord may terminate at any time."),
                     ("Notice", "Either party must give 30 days' written notice.")], [[], []])
    for flag in ("too_severe", "wrong_side"):
        c = finding(9, "Termination / Notice", "x", kind="contradiction",
                    clause_ids=["clause-1", "clause-2"])
        out = verify([c], data, FakeVerifier(ok(flag=flag))).findings[0]
        assert out.risk_level == "red"
        assert out.verification.status == "closer_look"
        assert v.NOTE_CLOSER_LOOK in out.verification.notes


def test_2_badge_is_check_mark_when_only_notes_or_confidence_changed():
    # Confirmed citation, but the model adds a recommendation note: still ✅
    noted = _one(ok([(sid(1), "supports", S10_QUOTE)], rec=False))
    assert noted.verification.status == "confirmed"
    assert v.NOTE_RECOMMENDATION in noted.verification.notes
    badge = analysis_view.verification_badge(noted)
    assert badge["icon"] == "✅" and badge["notes"]
    # Partly supported: confidence lowered only -> still ✅ (not ⚠️)
    partly = _one(ok([(sid(1), "partly", S10_QUOTE)]))
    assert partly.confidence == "low" and partly.verification.status == "confirmed"
    # Uncited and confirmed
    data = data_for([EVICTION], [[]])
    uncited = verify([finding(1, *EVICTION)], data, FakeVerifier(ok())).findings[0]
    assert analysis_view.verification_badge(uncited)["text"] == "Checked by a second check"
    # A real change (citation removed) is ⚠️
    removed = _one(ok([(sid(1), "unrelated", "")]))
    assert removed.verification.status == "adjusted"


def test_3_too_mild_is_ignored_on_the_other_sides_duty():
    data = data_for([REPLACE], [[]])
    out = verify([finding(1, *REPLACE, level="yellow", problem="The timing is vague.")],
                 data, FakeVerifier(ok(flag="too_mild", side="yes"))).findings[0]
    assert out.verification.status == "confirmed"
    assert v.NOTE_CLOSER_LOOK not in out.verification.notes
    # Elsewhere too_mild still asks for a closer look
    other = verify([finding(1, *RENT, level="yellow")], data_for([RENT], [[]]),
                   FakeVerifier(ok(flag="too_mild"))).findings[0]
    assert other.verification.status in ("closer_look", "rules_only")


def test_4_status_line_shows_both_agents():
    data = data_for([DEPOSIT, EVICTION], [[ev_item(1)], []])
    findings = [finding(1, *DEPOSIT, cites=[(1, "Section 10 bars a deposit on top of rent.")]),
                finding(2, *EVICTION)]
    base = result_of(findings).model_copy(update={"model_calls": 9, "elapsed_seconds": 493.0})
    out = asyncio.run(v.verify_result(base, data, repository=FakeRepo(), model="fake",
                                      chat=FakeVerifier("bad", ok([(sid(1), "supports", S10_QUOTE)]),
                                                        ok())))
    assert out.verifier_calls == 3                       # includes the retry
    status = analysis_view.build_results_context(out, data)["agreement"]["analysis_status"]
    assert status.startswith("Agent 2: 9 calls, 493 s (fake) · Second check: 3 calls, ")
    failed = v.mark_failed(base, "fake")
    assert "Second check: did not run" in analysis_view.build_results_context(
        failed, data)["agreement"]["analysis_status"]
