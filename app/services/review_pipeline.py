"""
Pre-Agent 2: assembles the input for the future Legal Analysis Agent.

    data = await prepare_legal_analysis_input(intake, agreement_text,
                                              mode="pending_review")
    more = request_more_evidence("notice period for eviction",
                                 "house_rent", mode="pending_review")

No legal reasoning, risk flags or recommendations happen here; the
Agent 2 preview UI is not connected to this module.
"""

import asyncio
import re

from app.schemas.evidence import ClauseEvidence, EvidenceReport, RetrievalMode
from app.schemas.intake import IntakeResult
from app.schemas.review import (
    ClarificationItem,
    LegalAnalysisInput,
    MissingInformation,
)
from app.services import evidence_retrieval
from app.services.query_preparation import prepare_for_retrieval


def build_legal_analysis_input(
    intake: IntakeResult,
    agreement_text: str,
    evidence: EvidenceReport,
    clarification_answers: dict[str, str] | None = None,
) -> LegalAnalysisInput:
    """
    Combine Agent 1's result and the evidence report. `clarification_
    answers` maps an Agent 1 question to the user's answer (only exact
    questions are matched; nothing is inferred).
    """
    answers = clarification_answers or {}
    clarifications = [
        ClarificationItem(question=q, answer=(answers.get(q) or None))
        for q in intake.clarification_questions
    ]

    missing: list[MissingInformation] = [
        MissingInformation(item=c.question, kind="clarification")
        for c in clarifications if c.answer is None
    ]
    if intake.user_role in ("", "unknown"):
        missing.append(MissingInformation(
            item="Which party the user represents is not known.",
            kind="user_role"))
    if evidence.jurisdiction_status != "established":
        missing.append(MissingInformation(
            item=f"Jurisdiction not confirmed: {evidence.jurisdiction_basis}",
            kind="jurisdiction"))

    warnings: list[str] = []
    for clause in evidence.clauses:
        if clause.retrieval_status == "no_eligible_sources":
            missing.append(MissingInformation(
                item=clause.note or "No legal sources to search.",
                kind="no_eligible_sources", clause_id=clause.clause_id))
        elif clause.retrieval_status == "no_relevant_evidence":
            missing.append(MissingInformation(
                item=clause.note or "No relevant legal evidence retrieved.",
                kind="no_relevant_evidence", clause_id=clause.clause_id))
        prep = clause.query_preparation
        if prep and prep.translation_status == "failed":
            missing.append(MissingInformation(
                item="Machine translation for legal search failed.",
                kind="translation", clause_id=clause.clause_id))
        for warning in (prep.warnings if prep else []):
            if warning not in warnings:
                warnings.append(warning)
        for item in clause.retrieved_evidence:
            for warning in [item.source_label, *item.conflict_warnings]:
                if warning not in warnings:
                    warnings.append(warning)
    if evidence.error and evidence.error not in warnings:
        warnings.append(evidence.error)

    return LegalAnalysisInput(
        agreement_text=agreement_text,
        agreement_type=intake.agreement_type,
        agreement_language=intake.language,
        user_role=intake.user_role,
        parties=list(intake.parties),
        clauses=list(intake.clauses),
        clarifications=clarifications,
        evidence=evidence,
        evidence_warnings=warnings,
        missing_information=missing,
    )


async def prepare_legal_analysis_input(
    intake: IntakeResult,
    agreement_text: str,
    *,
    mode: RetrievalMode | None = None,
    clarification_answers: dict[str, str] | None = None,
    limiter=None,
    repository=None,
) -> LegalAnalysisInput:
    """Query preparation + retrieval + assembly (never raises on
    retrieval failure: the report carries `error`)."""
    mode = mode or evidence_retrieval.retrieval_mode_from_env()
    prepared = await prepare_for_retrieval(
        intake, agreement_text, mode=mode, limiter=limiter,
        repository=repository)
    kwargs = {"mode": mode, "prepared_queries": prepared}
    if repository is not None:
        kwargs["repository"] = repository
    evidence = await asyncio.to_thread(
        evidence_retrieval.retrieve_clause_evidence_safely,
        intake, agreement_text, **kwargs)
    return build_legal_analysis_input(
        intake, agreement_text, evidence, clarification_answers)


def request_more_evidence(
    query: str,
    agreement_type: str,
    *,
    mode: RetrievalMode = "verified",
    jurisdiction: str = evidence_retrieval.DEFAULT_JURISDICTION,
    limit: int = evidence_retrieval.DEFAULT_PER_CLAUSE_LIMIT,
    repository=None,
) -> ClauseEvidence:
    """Agent 2 follow-up search through the same retrieval service
    (same modes, labels and duplicate / conflict handling)."""
    return evidence_retrieval.retrieve_additional_evidence(
        query, agreement_type, mode=mode, jurisdiction=jurisdiction,
        per_query_limit=limit, repository=repository)


# ------------------------------------------
# Display-level excerpt fix (Agent 2 input and UI citations)
# ------------------------------------------

_SECTION_PREFIX = re.compile(
    r"^\s*(?:(?:Section|SECTION|Sec\.|ধারা)\s*)?"
    r"[\d০-৯]{1,3}[A-Zক-হ]{0,2}\s*[.)।]\s*"
)
_SEPARATORS = re.compile(r"^[\s.,:;_\-–—]+")
_MIN_HEADING_TEXT = 15


def heading_provision_text(heading: str, title: str | None) -> str:
    """
    Provision text that ingestion left on the heading line (e.g.
    "1. Short title.-(1) This Act may be called ..."): the heading
    minus its section number and title. "" when the heading holds only
    the number / title. The stored index is not changed.
    """
    rest = " ".join((heading or "").split())
    rest = _SECTION_PREFIX.sub("", rest)
    if title:
        clean_title = " ".join(title.split())
        position = rest.find(clean_title)
        if 0 <= position <= 3:
            rest = rest[position + len(clean_title):]
    rest = _SEPARATORS.sub("", rest)
    rest = _SECTION_PREFIX.sub("", rest)      # "Short title  1. This Act ..."
    rest = _SEPARATORS.sub("", rest).strip()
    return rest if len(rest) >= _MIN_HEADING_TEXT else ""


def citation_text(item) -> str:
    """
    Excerpt to show / send for an EvidenceItem: the heading's provision
    text (when the provision starts on the heading line) followed by
    the verbatim excerpt. Both parts are verbatim indexed text.
    """
    lead = heading_provision_text(item.section_heading, _section_title(item))
    excerpt = item.excerpt or ""
    if lead and not excerpt.startswith(lead[:40]):
        return f"{lead}\n{excerpt}" if excerpt else lead
    return excerpt


def _section_title(item) -> str | None:
    return getattr(item, "section_title", None)
