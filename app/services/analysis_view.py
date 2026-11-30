"""
Adapter: Agent 2 AnalysisResult -> the existing results-page fields
(templates/legal_analysis/*). The UI field names are kept; this module
only maps the backend output onto them.
"""

from app.schemas.analysis import EVIDENCE_GAP_SENTENCE, AnalysisResult, Finding
from app.schemas.review import LegalAnalysisInput
from app.services.analysis_checks import ordered_excerpt
from app.services.review_pipeline import citation_text


FLAG_TYPES = ("red", "yellow", "green", "not_analysed")

FLAG_META = {
    "red": {
        "label": "Red Flags",
        "tagline": "Avoid signing as written",
        "why_label": "What this means",
        "future_label": "What could go wrong",
        "empty": "No high-risk findings were identified in this analysis.",
    },
    "yellow": {
        "label": "Yellow Flags",
        "tagline": "Requires Attention",
        "why_label": "What this means",
        "future_label": "What could go wrong",
        "empty": "No findings requiring attention were identified in this analysis.",
    },
    "green": {
        "label": "Green Flags",
        "tagline": "No material issue found",
        "why_label": "What this means",
        "future_label": "If you sign as written",
        "empty": "No clause was assessed as acceptable in this analysis.",
    },
    "not_analysed": {
        "label": "Not Analysed",
        "tagline": "Review these yourself",
        "why_label": "Status",
        "future_label": "Note",
        "empty": "Every clause was analysed.",
    },
}

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient verified legal evidence to determine statutory compliance."
)
VERIFICATION_PENDING = "Pending — Agent 3 not implemented."
ANALYSIS_NOTICE = (
    "AI analysis based on legal sources pending legal review "
    "(unverified, some are unofficial translations). This is not legal "
    "advice; green does not mean legally guaranteed."
)
DEMO_SOURCE_LABEL = "DEMO — NOT REAL LAW"

TYPE_LABELS = {"house_rent": "House rent", "employment": "Employment",
               "service": "Service / freelance", "unknown": "Unknown"}

BASIS_LABELS = {
    "legal_evidence": "Legal evidence (pending legal review)",
    "contract_wording_only": "Contractual observation (wording only)",
    "evidence_gap": "Evidence gap",
}

EVIDENCE_STATUS_LABELS = {
    "pending_review": "Based on sources pending legal review",
    "conflicting": "Sources pending review — conflicting or amended wording",
    "unavailable": "No relevant legal source in the repository",
}


def _jurisdiction(data: LegalAnalysisInput) -> str:
    report = data.evidence
    name = "Bangladesh" if report.jurisdiction == "BD" else report.jurisdiction
    if report.jurisdiction_status == "established":
        return f"{name} (named in the agreement)"
    return f"{name} (not confirmed by the agreement)"


def _applicability(finding: Finding) -> str:
    if finding.basis_type == "legal_evidence":
        return ("Supported by the cited section(s) below, from sources "
                "pending legal review (not verified law).")
    if finding.basis_type == "contract_wording_only":
        return "Assessed from the contract wording only. " + EVIDENCE_GAP_SENTENCE
    return EVIDENCE_GAP_SENTENCE


SOURCE_NOTE = "uploaded legal source, pending legal review"
NO_SOURCE_LINE = ("the clause wording only — no matching section was found "
                  "in the uploaded Bangladesh laws.")
EXCERPT_CHARS = 600


def _section_label(item) -> str:
    title = item.section_title or item.section_heading
    if item.section_number:
        return f"Section {item.section_number} — {title}" if title else \
            f"Section {item.section_number}"
    return title or "Unnumbered provision"


def _pages(item) -> str:
    if item.page_start and item.page_end and item.page_end != item.page_start:
        return f"pages {item.page_start}–{item.page_end}"
    if item.page_start:
        return f"page {item.page_start}"
    return "not recorded"


def _evidence_rows(finding: Finding, supplied) -> list[dict]:
    """Every supplied section: relied on (with how it applies) or not."""
    cited = {b.section_id: b for b in finding.legal_basis}
    dropped = {d.section_id: d.reason for d in finding.dropped_citations}
    rows = []
    for item in supplied:
        basis = cited.get(item.section_id)
        focus = f"{finding.original_clause} {basis.how_it_applies if basis else ''}"
        rows.append({
            "status": "pending_supporting" if basis else "not_relied",
            "is_demo": item.is_demo,
            "source_title": item.source_title,
            "section": _section_label(item),
            "section_id": item.section_id,
            "document_id": item.source_document_id,
            "version": item.version,
            "pages": _pages(item),
            "verification_status": item.source_label,
            "jurisdiction": item.jurisdiction,
            "relevance": f"Keyword relevance {item.relevance_score}",
            "applicability": ("Relied on by the analysis" if basis
                              else "Searched but not used"),
            "excerpt": ordered_excerpt(citation_text(item), focus, EXCERPT_CHARS),
            "explanation": basis.how_it_applies if basis else None,
            # Short reason it was not used
            "reason": (None if basis else dropped.get(item.section_id)
                       or "not chosen by the analysis as relevant"),
        })
    rows.sort(key=lambda r: r["status"] != "pending_supporting")
    return rows


def _based_on(finding: Finding, supplied) -> list[str]:
    """Card-face source line(s), from the evidence items (never the model)."""
    by_id = {i.section_id: i for i in supplied}
    lines = []
    for basis in finding.legal_basis:
        item = by_id.get(basis.section_id)
        if item is not None:
            lines.append(f"{item.source_title}, {_section_label(item)} ({SOURCE_NOTE})")
    if lines:
        return lines
    if finding.risk_level == "green":
        return ["the clause wording" + (" (formal clause, checked by a fixed rule)"
                                        if finding.assessed_by == "rule" else "")]
    return [NO_SOURCE_LINE]


def build_results_context(result: AnalysisResult, data: LegalAnalysisInput) -> dict:
    evidence_by_id = {c.clause_id: c for c in data.evidence.clauses}
    ui_findings = []
    for number, finding in enumerate(result.findings, start=1):
        clause_number = int(finding.clause_id.split("-")[-1])
        ev = evidence_by_id.get(finding.clause_id)
        supplied = (ev.retrieved_evidence[:3] if ev else [])
        ui_findings.append({
            "finding_id": f"F-{number:02d}",
            "flag_type": finding.risk_level,
            "basis": BASIS_LABELS[finding.basis_type],
            "title": finding.headline or finding.clause_title,
            "clause_title": finding.clause_title,
            "trigger_quote": finding.trigger_quote,
            "example": finding.example if finding.risk_level in ("red", "yellow") else "",
            "based_on": _based_on(finding, supplied),
            "clause_references": [clause_number],
            "original_clause": [{"number": clause_number,
                                 "title": finding.clause_title,
                                 "page": None,
                                 "text": finding.original_clause}],
            "page_references": [],
            "short_explanation": finding.risk_reason,
            "assessed_by_rule": finding.assessed_by == "rule",
            "future_implication": finding.future_consequence,
            "detailed_reasoning": {
                "why": finding.risk_reason,
                "obligations": None,
                "consequences": finding.future_consequence,
                "uncertainties": " ".join(finding.limitations) or None,
            },
            "affected_party": (data.user_role if data.user_role not in ("", "unknown")
                               else "Not provided"),
            "legal_applicability": _applicability(finding),
            "evidence_status": EVIDENCE_STATUS_LABELS[finding.evidence_status],
            "confidence": finding.confidence,
            "recommendation": finding.recommendation,
            "suggested_amendment": finding.suggested_wording,
            "legal_evidence": _evidence_rows(finding, supplied),
            "verification_status": VERIFICATION_PENDING,
            "jurisdiction": _jurisdiction(data),
        })

    grouped = {flag: [f for f in ui_findings if f["flag_type"] == flag]
               for flag in FLAG_TYPES}
    flags = [f for f in FLAG_TYPES if f != "not_analysed" or grouped[f]]
    counts = result.risk_counts
    return {
        "agreement": {
            "title": "Agreement analysis",
            "agreement_type": TYPE_LABELS.get(data.agreement_type, data.agreement_type),
            "jurisdiction": _jurisdiction(data),
            "user_role": data.user_role if data.user_role != "unknown" else None,
            "total_clauses": len(result.findings),
            "analysed_clauses": len(result.findings) - counts.not_analysed,
            "clauses_with_findings": counts.red + counts.yellow,
            "analysis_status": (
                f"Completed in {result.elapsed_seconds:.0f} s with "
                f"{result.model} ({result.model_calls} model call(s)); "
                f"evidence mode: {result.evidence_mode}"),
        },
        "overall_summary": result.overall_summary,
        "overall_limitations": result.limitations,
        "flag_types": flags,
        "flag_meta": FLAG_META,
        "findings_by_flag": grouped,
        "counts": counts.model_dump(),
        "demo_notice": ANALYSIS_NOTICE,
        "demo_source_label": DEMO_SOURCE_LABEL,
        "insufficient_evidence_message": INSUFFICIENT_EVIDENCE_MESSAGE,
    }


# ------------------------------------------
# User role (asked on the intake page when Agent 1 could not tell)
# ------------------------------------------

ROLE_PAIRS = {
    "house_rent": (("tenant", "Tenant"), ("landlord", "Landlord")),
    "employment": (("employee", "Employee / worker"), ("employer", "Employer")),
    "service": (("client", "Client"), ("service_provider", "Service provider")),
}
_UNKNOWN_ROLES = {"", "unknown", "none", "not specified", "not stated", "n/a"}


def role_needed(user_role: str | None) -> bool:
    return (user_role or "").strip().lower() in _UNKNOWN_ROLES


def role_options(agreement_type: str, parties: list[str]) -> list[dict]:
    """Dropdown options: roles for the agreement type, then party names."""
    pairs = ROLE_PAIRS.get(agreement_type) or tuple(
        role for pair in ROLE_PAIRS.values() for role in pair)
    options = [{"value": key, "label": label, "role": label.split(" /")[0]}
               for key, label in pairs]
    for index, party in enumerate(parties[:6]):
        name = " ".join(str(party).split())[:120]
        if name:
            options.append({"value": f"party-{index}",
                            "label": f"I am {name}",
                            "role": f"{name} (a party named in the agreement)"})
    return options


def resolve_role(value: str | None, agreement_type: str,
                 parties: list[str]) -> str | None:
    """The role text for a submitted option value; None when invalid."""
    for option in role_options(agreement_type, parties):
        if option["value"] == (value or "").strip():
            return option["role"]
    return None
