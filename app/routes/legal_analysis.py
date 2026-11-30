"""
Phase 2A.2: flag-based Legal Analysis results page (UI preview only).

GET /legal-analysis/preview renders the Agent 2 results page with
FICTIONAL mock data. Nothing here calls Ollama, runs Agent 1 or
Agent 2, retrieves evidence, reads uploaded agreements or touches the
legal repository / storage.

The preview is local-only, using the same rule as the AI routes
(app.security.is_direct_local_request): loopback client and no
proxy / tunnel headers. Anything else gets 404.

The finding structure below is a provisional frontend shape, not the
final Agent 2 schema.
"""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from app.config import templates
from app.security import is_direct_local_request, scope_headers


router = APIRouter()

FLAG_TYPES = ("red", "yellow", "green")

FLAG_META = {
    "red": {
        "label": "Red Flags",
        "tagline": "High Risk",
        "why_label": "Why risky",
        "future_label": "Possible future issue",
        "empty": "No high-risk findings were identified in this analysis.",
    },
    "yellow": {
        "label": "Yellow Flags",
        "tagline": "Requires Attention",
        "why_label": "Why concerning",
        "future_label": "Possible future issue",
        "empty": "No findings requiring attention were identified in this analysis.",
    },
    "green": {
        "label": "Green Flags",
        "tagline": "Positive Terms",
        "why_label": "Why positive",
        "future_label": "Benefit",
        "empty": "No positive terms were identified in this analysis.",
    },
}

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient verified legal evidence to determine statutory compliance."
)
VERIFICATION_PENDING = "Pending — Agent 3 not implemented."
DEMO_NOTICE = (
    "Demonstration — fictional analysis results. "
    "No actual AI legal analysis has been performed."
)
DEMO_SOURCE_LABEL = "DEMO — NOT REAL LAW"


# ------------------------------------------
# Fictional mock agreement (8 clauses)
# ------------------------------------------

MOCK_AGREEMENT = {
    "title": "Sample House Rent Agreement (Fictional)",
    "agreement_type": "House rent",
    "jurisdiction": "Bangladesh (Dhaka named in the agreement)",
    "user_role": "Tenant",
    "analysis_status": "Demonstration only — mock results",
}

MOCK_CLAUSES = {
    1: {"title": "Monthly Rent", "page": 1, "text": (
        "The Tenant shall pay a monthly rent of BDT 18,000 to the "
        "Landlord by bank transfer.")},
    2: {"title": "Security Deposit", "page": 1, "text": (
        "The Tenant shall pay a security deposit of BDT 90,000 before "
        "moving in. The Landlord may keep the deposit at the end of the "
        "tenancy for any reason.")},
    3: {"title": "Agreement Period", "page": 1, "text": (
        "The tenancy begins on 1 January 2027 and ends on 31 December "
        "2027.")},
    4: {"title": "Termination by Landlord", "page": 1, "text": (
        "The Landlord may terminate this agreement at any time.")},
    5: {"title": "Repairs", "page": 2, "text": (
        "The Tenant is responsible for all repairs to the premises, "
        "including structural repairs.")},
    6: {"title": "Utilities", "page": 2, "text": (
        "Electricity and water bills shall be paid by the Tenant. "
        "Responsibility for gas and building service charges is not "
        "stated.")},
    7: {"title": "Notice Period", "page": 2, "text": (
        "Either party must give 30 days written notice before ending "
        "this agreement.")},
    8: {"title": "Use of Premises", "page": 2, "text": (
        "The premises shall be used only as a family residence.")},
}


def _clauses(*numbers: int) -> list[dict]:
    return [{"number": n, **MOCK_CLAUSES[n]} for n in numbers]


def _pages(*numbers: int) -> list[int]:
    return sorted({MOCK_CLAUSES[n]["page"] for n in numbers})


# Fictional evidence. Excerpts are copied verbatim from the fictional
# "Demo House Rent Law" test document (tests/fixtures/
# demo_rent_law_sections.json); the repository is not read here.
_DEMO_DEPOSIT_EVIDENCE = {
    "status": "demo_supporting",
    "source_title": "Demo House Rent Law (fictional test document)",
    "section": "Section 4: Security deposit and return",
    "excerpt": (
        "(1) For this fictional test, the initial security deposit must "
        "not exceed two months of base rent.\n"
        "[…]\n"
        "(4) A term allowing the landlord to keep every deposit "
        "regardless of circumstances conflicts with this fictional "
        "Section 4."
    ),
    "document_id": "MOCK-DEMO-RENT-001",
    "version": 1,
    "verification_status": "Demo / unverified",
    "is_demo": True,
    "jurisdiction": "BD (simulated only)",
    "relevance": "High — the section addresses deposit amount and retention.",
    "applicability": (
        "Not applicable as law: fictional demonstration source only."
    ),
    "explanation": (
        "Clause 2 sets a deposit of five months' rent and lets the "
        "Landlord keep it for any reason. The fictional section caps "
        "deposits at two months and treats keep-for-any-reason terms as "
        "conflicting. This illustrates how real evidence would be shown; "
        "it says nothing about Bangladesh law."
    ),
}

_REJECTED_UTILITIES_EVIDENCE = {
    "status": "rejected",
    "source_title": "Fictional India Rent Rules (test document)",
    "section": "Section 2: Utilities",
    "excerpt": (
        "(1) Electricity and water bills are paid by the tenant under "
        "these fictional Indian rules."
    ),
    "document_id": "MOCK-DEMO-IN-002",
    "version": 1,
    "verification_status": "Demo / unverified",
    "is_demo": True,
    "jurisdiction": "IN (simulated only)",
    "relevance": "Topic matches (utilities).",
    "applicability": "Rejected — different jurisdiction from the agreement.",
    "explanation": (
        "The retrieved text concerns another country's (fictional) rules, "
        "so it cannot support a finding about an agreement made in "
        "Bangladesh. It is shown only to illustrate rejected evidence."
    ),
}


def _finding(**fields) -> dict:
    fields.setdefault("legal_evidence", [])
    fields.setdefault("suggested_amendment", None)
    fields.setdefault("verification_status", VERIFICATION_PENDING)
    fields.setdefault("jurisdiction", MOCK_AGREEMENT["jurisdiction"])
    refs = fields["clause_references"]
    fields["original_clause"] = _clauses(*refs)
    fields["page_references"] = _pages(*refs)
    return fields


MOCK_FINDINGS = [
    # ---------------- Red ----------------
    _finding(
        finding_id="F-01",
        flag_type="red",
        basis="Contractual observation",
        title="Termination Without Prior Notice",
        clause_references=[4],
        short_explanation=(
            "The landlord may end the agreement at any time, with no "
            "notice period stated."),
        future_implication=(
            "The tenant may face sudden displacement or a termination "
            "dispute."),
        detailed_reasoning={
            "why": (
                "Clause 4 gives the Landlord an unrestricted right to end "
                "the tenancy, with no notice, reason or timeline."),
            "obligations": (
                "No obligation on the Landlord to give notice or a reason "
                "before terminating."),
            "consequences": (
                "The Tenant could be asked to leave immediately, with "
                "little time to find another home."),
            "uncertainties": (
                "Clause 7 sets a 30-day notice period for either party, "
                "which may or may not override Clause 4 (see the "
                "conflicting-terms finding)."),
        },
        affected_party="Tenant",
        legal_applicability=(
            "Possible contractual risk. Whether it conflicts with "
            "Bangladesh law has not been determined."),
        recommendation=(
            "Ask for Clause 4 to require written notice and to match the "
            "30-day period in Clause 7."),
        suggested_amendment=(
            "The Landlord may terminate this agreement by giving the "
            "Tenant at least 30 days' written notice."),
    ),
    _finding(
        finding_id="F-02",
        flag_type="red",
        basis="Potential legal issue",
        title="Deposit Can Be Kept for Any Reason",
        clause_references=[2],
        short_explanation=(
            "The landlord may keep the whole deposit (five months' rent) "
            "without any condition."),
        future_implication=(
            "The tenant could lose BDT 90,000 even after leaving the "
            "premises in good condition."),
        detailed_reasoning={
            "why": (
                "Clause 2 allows the Landlord to retain the deposit "
                "\"for any reason\", with no inspection, deduction list "
                "or return date."),
            "obligations": (
                "Tenant pays BDT 90,000 before moving in; the Landlord has "
                "no stated duty to return it."),
            "consequences": (
                "Significant financial exposure for the Tenant and a likely "
                "dispute at the end of the tenancy."),
            "uncertainties": (
                "No verified legal source on deposit limits or return has "
                "been reviewed yet."),
        },
        affected_party="Tenant",
        legal_evidence=[_DEMO_DEPOSIT_EVIDENCE],
        legal_applicability=(
            "Only fictional demonstration evidence is available. It cannot "
            "establish a statutory violation."),
        recommendation=(
            "Ask for the deposit to be returned within a fixed period, "
            "with deductions only for documented unpaid rent or damage."),
        suggested_amendment=(
            "The Landlord shall return the security deposit within 14 days "
            "after the Tenant vacates, less any documented deductions for "
            "unpaid rent or damage beyond ordinary wear and tear."),
    ),
    _finding(
        finding_id="F-03",
        flag_type="red",
        basis="Contractual observation",
        title="Tenant Pays for Structural Repairs",
        clause_references=[5],
        short_explanation=(
            "All repairs, including structural ones, are placed on the "
            "tenant."),
        future_implication=(
            "The tenant may face large repair bills for problems they did "
            "not cause."),
        detailed_reasoning={
            "why": (
                "Clause 5 is highly one-sided: structural repairs (roof, "
                "walls, main plumbing) are usually linked to the owner's "
                "property, yet the Tenant bears all of them."),
            "obligations": "Tenant repairs everything, at their own cost.",
            "consequences": (
                "Unexpected major costs for the Tenant; disputes over the "
                "cause of damage."),
            "uncertainties": (
                "No legal source was found on how repair duties are "
                "allocated, so legal applicability is unknown."),
        },
        affected_party="Tenant",
        legal_applicability=(
            "No relevant legal evidence was retrieved for this clause."),
        recommendation=(
            "Limit the Tenant's duty to minor repairs and damage they "
            "cause; keep structural repairs with the Landlord."),
        suggested_amendment=(
            "The Tenant shall carry out minor day-to-day repairs. The "
            "Landlord shall be responsible for structural repairs not "
            "caused by the Tenant."),
    ),
    # ---------------- Yellow ----------------
    _finding(
        finding_id="F-04",
        flag_type="yellow",
        basis="Contractual observation",
        title="Undefined Payment Deadline",
        clause_references=[1],
        short_explanation=(
            "The monthly rent is stated, but not the day it must be paid."),
        future_implication=(
            "Disagreements may arise over late payments."),
        detailed_reasoning={
            "why": (
                "Clause 1 specifies the amount and method but no due date "
                "or grace period."),
            "obligations": "Tenant pays BDT 18,000 monthly by bank transfer.",
            "consequences": (
                "Either side may consider a payment late or on time "
                "differently."),
            "uncertainties": "Whether any late fee applies is not stated.",
        },
        affected_party="Both parties",
        legal_applicability="Missing contractual information.",
        recommendation="Agree on a fixed due date and write it into Clause 1.",
        suggested_amendment=(
            "The Tenant shall pay a monthly rent of BDT 18,000 by bank "
            "transfer on or before the 5th day of each month."),
    ),
    _finding(
        finding_id="F-05",
        flag_type="yellow",
        basis="Contractual observation",
        title="Conflicting Termination Terms",
        clause_references=[4, 7],
        short_explanation=(
            "Clause 4 allows termination at any time, but Clause 7 "
            "requires 30 days' notice."),
        future_implication=(
            "The parties may disagree about which clause applies when the "
            "tenancy ends."),
        detailed_reasoning={
            "why": (
                "The two clauses give different rules for ending the same "
                "agreement, and nothing says which one prevails."),
            "obligations": (
                "Clause 4: none for the Landlord. Clause 7: 30 days' "
                "written notice for either party."),
            "consequences": "Uncertainty and a possible dispute at termination.",
            "uncertainties": (
                "How the conflict would be resolved depends on "
                "interpretation and applicable law, neither assessed here."),
        },
        affected_party="Both parties",
        legal_applicability="Ambiguity between clauses; legal effect not assessed.",
        recommendation=(
            "Remove the conflict so that one notice rule applies to both "
            "parties."),
    ),
    _finding(
        finding_id="F-06",
        flag_type="yellow",
        basis="Contractual observation",
        title="Unassigned Gas and Service Charges",
        clause_references=[6],
        short_explanation=(
            "The agreement does not say who pays gas and building service "
            "charges."),
        future_implication=(
            "Unexpected bills may lead to disagreement during the tenancy."),
        detailed_reasoning={
            "why": (
                "Clause 6 assigns electricity and water but expressly leaves "
                "gas and service charges unassigned."),
            "obligations": "Tenant pays electricity and water bills.",
            "consequences": "Disputes over who pays the remaining charges.",
            "uncertainties": (
                "The only retrieved source was rejected as inapplicable."),
        },
        affected_party="Both parties",
        legal_evidence=[_REJECTED_UTILITIES_EVIDENCE],
        legal_applicability=(
            "Retrieved evidence was rejected; no applicable source remains."),
        recommendation=(
            "Agree in writing who pays gas and building service charges."),
    ),
    # ---------------- Green ----------------
    _finding(
        finding_id="F-07",
        flag_type="green",
        basis="Contractual observation",
        title="Clearly Defined Rental Amount",
        clause_references=[1],
        short_explanation=(
            "The agreement states the monthly rent and how it is paid."),
        future_implication=(
            "Reduces the likelihood of disputes about payment amounts."),
        detailed_reasoning={
            "why": "Clause 1 names an exact amount (BDT 18,000) and method.",
            "obligations": "Tenant pays BDT 18,000 monthly by bank transfer.",
            "consequences": (
                "Bank transfers also leave a payment record for both sides."),
            "uncertainties": (
                "The due date is missing (see the yellow finding for "
                "Clause 1)."),
        },
        affected_party="Both parties",
        legal_applicability="Positive contractual term; not a compliance finding.",
        recommendation=(
            "Keep the stated amount and payment method; add a due date."),
    ),
    _finding(
        finding_id="F-08",
        flag_type="green",
        basis="Contractual observation",
        title="Clear Fixed Tenancy Period",
        clause_references=[3],
        short_explanation="Start and end dates of the tenancy are stated.",
        future_implication=(
            "Both parties know exactly how long the tenancy lasts."),
        detailed_reasoning={
            "why": "Clause 3 gives exact start and end dates (12 months).",
            "obligations": "Tenancy runs from 1 January to 31 December 2027.",
            "consequences": "Planning certainty for both parties.",
            "uncertainties": "Renewal terms are not stated.",
        },
        affected_party="Both parties",
        legal_applicability="Positive contractual term; not a compliance finding.",
        recommendation=(
            "Keep this clause; consider adding how renewal is agreed."),
    ),
    _finding(
        finding_id="F-09",
        flag_type="green",
        basis="Contractual observation",
        title="Mutual Written Notice Period",
        clause_references=[7],
        short_explanation=(
            "Both parties must give 30 days' written notice before ending "
            "the agreement."),
        future_implication=(
            "Gives the tenant time to find a new home and the landlord "
            "time to find a new tenant."),
        detailed_reasoning={
            "why": (
                "Clause 7 applies the same, written notice rule to both "
                "parties."),
            "obligations": "30 days' written notice by either party.",
            "consequences": "A predictable, documented end to the tenancy.",
            "uncertainties": (
                "Its benefit is weakened while Clause 4 conflicts with it."),
        },
        affected_party="Both parties",
        legal_applicability="Positive contractual term; not a compliance finding.",
        recommendation=(
            "Keep this clause and make Clause 4 consistent with it."),
    ),
]


def _validate_mock(findings: list[dict]) -> None:
    """Fail fast if the mock data drifts from the expected shape."""
    ids = [f["finding_id"] for f in findings]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate mock finding_id.")
    for f in findings:
        if f["flag_type"] not in FLAG_TYPES:
            raise ValueError(f"Unknown flag type in {f['finding_id']}.")
        if not all(n in MOCK_CLAUSES for n in f["clause_references"]):
            raise ValueError(f"Unknown clause in {f['finding_id']}.")
        for item in f["legal_evidence"]:
            # Mock evidence is always fictional and must be labelled so
            if not item["is_demo"]:
                raise ValueError(f"Non-demo evidence in {f['finding_id']}.")


_validate_mock(MOCK_FINDINGS)


def build_preview_context() -> dict:
    grouped = {
        flag: [f for f in MOCK_FINDINGS if f["flag_type"] == flag]
        for flag in FLAG_TYPES
    }
    analysed = {n for f in MOCK_FINDINGS for n in f["clause_references"]}
    return {
        "agreement": {
            **MOCK_AGREEMENT,
            "total_clauses": len(MOCK_CLAUSES),
            "analysed_clauses": len(MOCK_CLAUSES),
            "clauses_with_findings": len(analysed),
        },
        "flag_types": FLAG_TYPES,
        "flag_meta": FLAG_META,
        "findings_by_flag": grouped,
        "counts": {flag: len(items) for flag, items in grouped.items()},
        "demo_notice": DEMO_NOTICE,
        "demo_source_label": DEMO_SOURCE_LABEL,
        "insufficient_evidence_message": INSUFFICIENT_EVIDENCE_MESSAGE,
    }


@router.get("/legal-analysis/preview", response_class=HTMLResponse)
def legal_analysis_preview(request: Request):
    # Local-only, same rule as the AI routes; 404 hides the route
    host = request.client.host if request.client else None
    if not is_direct_local_request(host, scope_headers(request.scope)):
        raise HTTPException(status_code=404)

    return templates.TemplateResponse(
        request=request,
        name="legal_analysis/results.html",
        context=build_preview_context(),
        headers={"Cache-Control": "no-store"},
    )
