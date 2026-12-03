"""
Adapter: Agent 2 AnalysisResult -> the existing results-page fields
(templates/legal_analysis/*). The UI field names are kept; this module
only maps the backend output onto them.
"""

from app.schemas.analysis import EVIDENCE_GAP_SENTENCE, AnalysisResult, Finding
from app.schemas.review import LegalAnalysisInput
from app.services.analysis_checks import excerpt_parts, excerpt_text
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
VERIFICATION_PENDING = "Not double-checked (saved before the second check existed)."
BADGES = {
    "confirmed": ("✅", "Checked: citation supports this finding", "la-badge-verified"),
    "adjusted": ("⚠️", "Adjusted after a second check", "la-badge-adjusted"),
    "closer_look": ("🔎", "Second check suggests a closer look", "la-badge-pending"),
    "rules_only": ("⚪", "Checked by rules only", "la-badge-basis"),
    "not_checked": ("⏸", "Second check could not run", "la-badge-pending"),
}
FLAG_NAMES = {"red": "Red", "yellow": "Yellow", "green": "Green",
              "not_analysed": "Not analysed"}


def verification_badge(finding: Finding) -> dict:
    """Badge, short reason and original flag for a finding's Agent 3 check."""
    v = finding.verification
    if v is None:
        return {"icon": "⏸", "text": VERIFICATION_PENDING, "css": "la-badge-pending",
                "notes": [], "originally": None, "status": None}
    icon, text, css = BADGES[v.status]
    if v.status == "confirmed" and not finding.legal_basis:
        text = "Checked by a second check"
    originally = (FLAG_NAMES.get(v.original_risk_level)
                  if v.original_risk_level and v.original_risk_level != finding.risk_level
                  else None)
    return {"icon": icon, "text": text, "css": css, "notes": v.notes,
            "originally": originally, "status": v.status,
            "reason": v.notes[0] if v.notes else (v.reason or "")}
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


CLOSEST_NOTE = "not a direct match; uploaded source, pending legal review"
NO_RELATED_LAW = "No related law found in the uploaded sources."


def _row(item, status, focus, explanation=None, reason=None) -> dict:
    return {
        "status": status,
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
        "applicability": {"pending_supporting": "Relied on by the analysis",
                          "closest": "Closest related law (not a direct match)"}
                         .get(status, "Found by the search, not used"),
        "excerpt_parts": (parts := excerpt_parts(citation_text(item), focus, EXCERPT_CHARS)),
        "excerpt": excerpt_text(parts),
        "explanation": explanation,
        "reason": reason,
    }


def _evidence_rows(finding: Finding, supplied, closest=None) -> list[dict]:
    """
    Cited sections, the closest related section (display only) and the
    other sections the search found (with a short reason).
    """
    cited = {b.section_id: b for b in finding.legal_basis}
    dropped = {d.section_id: d.reason for d in finding.dropped_citations}
    rows = []
    for item in supplied:
        basis = cited.get(item.section_id)
        focus = f"{finding.original_clause} {basis.how_it_applies if basis else ''}"
        if basis:
            rows.append(_row(item, "pending_supporting", focus, basis.how_it_applies))
        elif closest is not None and item.section_id == closest.section_id:
            continue
        else:
            rows.append(_row(item, "not_relied", focus, reason=(
                dropped.get(item.section_id) or "not chosen by the analysis as relevant")))
    if closest is not None:
        rows.append(_row(closest, "closest", finding.original_clause or finding.headline))
    order = {"pending_supporting": 0, "closest": 1}
    rows.sort(key=lambda r: order.get(r["status"], 2))
    return rows


def _source_lines(finding: Finding, supplied, closest) -> list[dict]:
    """Card-face source lines, filled from the evidence items (never the model)."""
    by_id = {i.section_id: i for i in supplied}
    lines = []
    for basis in finding.legal_basis:
        item = by_id.get(basis.section_id)
        if item is not None:
            lines.append({"label": "Based on", "text":
                          f"{item.source_title}, {_section_label(item)} ({SOURCE_NOTE})"})
    if lines:
        return lines
    if finding.assessed_by == "rule":
        return [{"label": "Based on",
                 "text": "the clause wording (formal clause, checked by a fixed rule)"}]
    wording = {"missing": "the agreement as a whole (this topic is not covered)",
               "contradiction": "the wording of the clauses listed"}.get(
                   finding.kind, "the clause wording")
    lines.append({"label": "Based on", "text": wording})
    if closest is not None:
        lines.append({"label": "Closest related law", "text":
                      f"{closest.source_title}, {_section_label(closest)} ({CLOSEST_NOTE})"})
    else:
        lines.append({"label": None, "text": NO_RELATED_LAW})
    return lines


def _clause_list(finding: Finding, clause_by_id: dict) -> list[dict]:
    ids = finding.clause_ids or ([finding.clause_id] if finding.kind == "clause" else [])
    out = []
    for clause_id in ids:
        number = int(clause_id.split("-")[-1])
        title, text = clause_by_id.get(clause_id, (finding.clause_title, finding.original_clause))
        if finding.kind == "clause":
            text = finding.original_clause          # full recovered wording
        out.append({"number": number, "title": title, "page": None, "text": text})
    return out


VERDICT_DISCLAIMER = ("This is AI assistance based on legal sources pending legal "
                      "review, not legal advice.")
SERIOUS_TOPICS = {"deposit", "eviction", "wages and salary"}


def overall_verdict(result: AnalysisResult) -> dict:
    """
    Code-only verdict for the top of the results page (no model call):
    Consult a Lawyer: 3+ reds, or a red that cites a section about a
      deposit, eviction or wages;
    High Risk: 1-2 reds; Needs Changes: no reds, 1+ yellow (or clauses
    not analysed); Looks Fine: only green.
    """
    from app.services.analysis_checks import clause_topic_terms

    findings = result.findings
    reds = [f for f in findings if f.risk_level == "red"]
    yellows = [f for f in findings if f.risk_level == "yellow"]
    greens = [f for f in findings if f.risk_level == "green"]
    skipped = [f for f in findings if f.risk_level == "not_analysed"]
    serious = [f for f in reds if f.legal_basis and SERIOUS_TOPICS & clause_topic_terms(
        f.clause_title, f.original_clause)]

    counts = (f"{len(reds)} red, {len(yellows)} yellow and {len(greens)} green "
              f"finding{'s' if len(findings) != 1 else ''}")
    if len(reds) >= 3 or serious:
        level, label = "consult", "Consult a Lawyer"
        main = serious[0] if serious else reds[0]
        why = f"{counts}. Main issue: {main.headline or main.clause_title}"
        why += (" (a red flag backed by an uploaded legal source)." if serious else ".")
    elif reds:
        level, label = "high", "High Risk"
        why = f"{counts}. Main issue: {reds[0].headline or reds[0].clause_title}."
    elif yellows or skipped:
        level, label = "changes", "Needs Changes"
        if yellows:
            why = f"{counts}. Main issue: {yellows[0].headline or yellows[0].clause_title}."
        else:
            why = f"{counts}; {len(skipped)} clause(s) could not be analysed."
    else:
        level, label = "fine", "Looks Fine"
        why = f"All {len(greens)} findings are green: no material issue was found."
    return {"level": level, "label": label, "reason": why,
            "disclaimer": VERDICT_DISCLAIMER}


def affected_party(data: LegalAnalysisInput) -> str:
    """'You — Fictional Ltd (First Party)': short name plus the agreement's
    label; never Agent 1's full name-and-address block."""
    from app.services.party_roles import short_name

    context = data.user_role_context or {}
    name, label = context.get("name"), context.get("label")
    if name and label:
        return f"You — {name} ({label})"
    if label:
        return f"You ({label})"
    role = (data.user_role or "").strip()
    if not role or role.lower() == "unknown":
        return "Not provided"
    role = role.replace(" (a party named in the agreement)", "")
    return f"You — {short_name(role)}"


LANGUAGE_LABELS = {"bn": "Bangla", "en": "English", "mixed": "Bangla and English",
                   "unknown": "Not detected"}


_ROLE_QUESTION = __import__("re").compile(
    r"which (?:party|side)|do you represent|your role|are you the", __import__("re").IGNORECASE)


def agreement_summary(data: LegalAnalysisInput, intake=None) -> dict:
    """Agent 1's extraction for the optional "See agreement summary"
    section (short party names, full details under a toggle)."""
    from app.services.party_roles import short_party_name

    context = data.user_role_context or {}
    if context.get("label"):
        you_are = (f"{context['label']} — {context['name']}" if context.get("name")
                   else context["label"])
    else:
        you_are = data.user_role if data.user_role not in ("", "unknown") else "Not provided"
    questions = [c.question for c in data.clarifications] or list(
        getattr(intake, "clarification_questions", []) or [])
    # The user's side was already answered by the one role question
    questions = [q for q in questions if not _ROLE_QUESTION.search(q)]
    return {
        "agreement_type": TYPE_LABELS.get(data.agreement_type, data.agreement_type),
        "language": LANGUAGE_LABELS.get(data.agreement_language, data.agreement_language),
        "parties": [{"short": short_party_name(p), "full": " ".join(p.split())}
                    for p in data.parties],
        "you_are": you_are,
        "clauses": [{"title": c.title, "text": c.exact_text} for c in data.clauses],
        "questions": questions,
    }


def build_results_context(result: AnalysisResult, data: LegalAnalysisInput,
                          intake=None, debug: bool = False) -> dict:
    """
    Results page context. The internal check (Agent 3) is applied to the
    findings but never shown, except with the local-only debug view.
    """
    evidence_by_id = {c.clause_id: c for c in data.evidence.clauses}
    all_items = {i.section_id: i for c in data.evidence.clauses
                 for i in c.retrieved_evidence}
    clause_by_id = {}
    for number, clause in enumerate(data.clauses, start=1):
        ev = evidence_by_id.get(f"clause-{number}")
        clause_by_id[f"clause-{number}"] = (
            clause.title, ev.clause_exact_text if ev else clause.exact_text)

    ui_findings = []
    for number, finding in enumerate(result.findings, start=1):
        ev = evidence_by_id.get(finding.clause_id) if finding.kind == "clause" else None
        supplied = (ev.retrieved_evidence[:3] if ev else [])
        closest = (all_items.get(finding.closest_reference)
                   if finding.closest_reference and not finding.legal_basis else None)
        clauses = _clause_list(finding, clause_by_id)
        ui_findings.append({
            "finding_id": f"F-{number:02d}",
            "kind": finding.kind,
            "flag_type": finding.risk_level,
            "basis": BASIS_LABELS[finding.basis_type],
            "title": finding.headline or finding.clause_title,
            "clause_title": finding.clause_title if finding.kind == "clause" else "",
            "trigger_quote": finding.trigger_quote,
            "example": finding.example if finding.risk_level in ("red", "yellow") else "",
            "source_lines": _source_lines(finding, supplied, closest),
            "clause_references": [c["number"] for c in clauses],
            "original_clause": clauses,
            "page_references": [],
            "short_explanation": finding.risk_reason,
            "assessed_by_rule": finding.assessed_by == "rule",
            "future_implication": finding.future_consequence,
            "detailed_reasoning": {
                "why": finding.risk_reason,
                "obligations": finding.problem or None,
                "consequences": finding.future_consequence,
                "uncertainties": " ".join(finding.limitations) or None,
            },
            "affected_party": affected_party(data),
            "legal_applicability": _applicability(finding),
            "evidence_status": EVIDENCE_STATUS_LABELS[finding.evidence_status],
            "confidence": finding.confidence,
            "recommendation": finding.recommendation,
            "suggested_amendment": finding.suggested_wording,
            "legal_evidence": _evidence_rows(finding, supplied, closest),
            "verification_status": None,
            "verification": verification_badge(finding) if debug else None,
            "jurisdiction": _jurisdiction(data),
        })

    grouped = {flag: [f for f in ui_findings if f["flag_type"] == flag]
               for flag in FLAG_TYPES}
    flags = [f for f in FLAG_TYPES if f != "not_analysed" or grouped[f]]
    counts = result.risk_counts
    clause_findings = [f for f in result.findings if f.kind == "clause"]
    extra = len(result.findings) - len(clause_findings)
    return {
        "agreement": {
            "title": "Agreement analysis",
            "agreement_type": TYPE_LABELS.get(data.agreement_type, data.agreement_type),
            "jurisdiction": _jurisdiction(data),
            "user_role": (affected_party(data)
                          if data.user_role not in ("", "unknown") else None),
            "total_clauses": len(clause_findings),
            "analysed_clauses": len(clause_findings) - counts.not_analysed,
            "clauses_with_findings": counts.red + counts.yellow,
            "analysis_status": (
                f"Agent 2: {result.model_calls} call{'s' if result.model_calls != 1 else ''}, "
                f"{result.elapsed_seconds:.0f} s ({result.model})"
                + (f" · Second check: {result.verifier_calls} "
                   f"call{'s' if result.verifier_calls != 1 else ''}, "
                   f"{result.verifier_seconds:.0f} s ({result.verifier_model})"
                   if result.verification_status == "done" else
                   " · Second check: did not run" if result.verification_status == "failed"
                   else "")
                + f"; evidence mode: {result.evidence_mode}"
                + (f"; {extra} agreement-level finding(s)" if extra else "")),
        },
        "verdict": overall_verdict(result),
        "agreement_summary": agreement_summary(data, intake),
        "debug_verification": ({"summary": result.verification_summary or
                                f"Internal check: {result.verification_status}"}
                               if debug else None),
        "overall_summary": result.overall_summary,
        "overall_limitations": [item for item in result.limitations
                                if not _ROLE_QUESTION.search(item)],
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


def label_choices(agreement_text: str) -> list[str]:
    """Second dropdown: First / Second Party plus labels used in the text."""
    from app.services.party_roles import FALLBACK_LABELS, labels_in_text

    out = list(FALLBACK_LABELS)
    for label in labels_in_text(agreement_text):
        if label not in out:
            out.append(label)
    return out[:8]


def role_options_with_labels(agreement_type: str, parties: list[str],
                             agreement_text: str) -> list[dict]:
    """Role options, each with the label the agreement uses (or None)."""
    from app.services.party_roles import role_context

    options = role_options(agreement_type, parties)
    for option in options:
        context = role_context(option["value"], agreement_type, parties, agreement_text)
        option["agreement_label"] = context["label"]
    return options


def resolve_role(value: str | None, agreement_type: str,
                 parties: list[str]) -> str | None:
    """The role text for a submitted option value; None when invalid."""
    for option in role_options(agreement_type, parties):
        if option["value"] == (value or "").strip():
            return option["role"]
    return None
