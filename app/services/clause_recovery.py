"""
Phase F2: deterministic clause recovery after Agent 1.

Agent 1 (Qwen + numbered-heading rule) is not modified. This layer
compares its clauses with the source-grounded segmentation and
chooses, per document:

  agent1        Agent 1's numbered extraction already found the same
                clauses (same count and titles) -> kept unchanged.
  segmentation  Agent 1 found no clauses, or its simple numbered rule
                picked up something different (e.g. attribute lists or
                partial lines) -> segmented clauses are used instead.
  qwen          Segmentation found no clause structure -> Agent 1's
                verified Qwen quotations are kept.
  none          Nothing could be extracted -> extraction incomplete.

It never invents clauses; recovered text is always a source slice.
Log lines contain counts only, never document content.
"""

import logging
import re
from dataclasses import dataclass, field

from app.agents.intake import extract_numbered_clauses
from app.schemas.intake import ExtractedClause, IntakeResult
from app.services.clause_segmentation import (
    DetailBlock,
    SegmentationResult,
)


logger = logging.getLogger(__name__)

# Same missing-information rule and wording as Agent 1
_MISSING = re.compile(
    r"\b(not specified|not included|not stated|does not specify|"
    r"have not been included|has not been included|missing)\b",
    re.IGNORECASE,
)
_MISSING_QUESTION = re.compile(
    r"^Could you clarify the missing details in the '.*' clause\?$"
)


@dataclass
class RecoveryReport:
    source: str                       # agent1 | segmentation | qwen | none
    agent1_clause_count: int
    segmented_clause_count: int
    final_clause_count: int
    incomplete: bool
    message: str | None = None
    clause_pages: list[int | None] = field(default_factory=list)
    details: list[DetailBlock] = field(default_factory=list)


def _titles(clauses) -> list[str]:
    return [" ".join(c.title.split()).casefold() for c in clauses]


def _missing_questions(clauses: list[ExtractedClause]) -> list[str]:
    return [
        f"Could you clarify the missing details in the '{c.title}' clause?"
        for c in clauses
        if _MISSING.search(c.exact_text)
    ]


def recover_clauses(
    intake: IntakeResult,
    agreement_text: str,
    segmentation: SegmentationResult,
) -> tuple[IntakeResult, RecoveryReport]:
    """Return a (possibly) updated copy of `intake`; never mutates it."""

    agent1_numbered = extract_numbered_clauses(agreement_text)
    agent1_used_numbered = (
        len(agent1_numbered) >= 2
        and _titles(intake.clauses) == _titles(agent1_numbered)
    )
    segmented = segmentation.clauses

    def report(source, final, incomplete=False, message=None, pages=None):
        return RecoveryReport(
            source=source,
            agent1_clause_count=len(intake.clauses),
            segmented_clause_count=len(segmented),
            final_clause_count=len(final),
            incomplete=incomplete,
            message=message,
            clause_pages=pages or [None] * len(final),
            details=segmentation.details,
        )

    # 1. Agent 1 already found the same structure: keep it unchanged
    if agent1_used_numbered and _titles(agent1_numbered) == _titles(segmented):
        pages = [c.page for c in segmented]
        return intake, report("agent1", intake.clauses, pages=pages)

    # 2. Segmentation found the contractual structure
    if len(segmented) >= 2 or (segmented and not intake.clauses):
        clauses = [
            ExtractedClause(title=c.title, exact_text=c.text) for c in segmented
        ]
        kept_questions = [
            q for q in intake.clarification_questions
            if not _MISSING_QUESTION.match(q)
        ]
        questions = kept_questions + [
            q for q in _missing_questions(clauses) if q not in kept_questions
        ]
        updated = intake.model_copy(update={
            "clauses": clauses,
            "clarification_questions": questions,
        })
        logger.info(
            "Clause recovery: segmentation used (agent1=%d, segmented=%d)",
            len(intake.clauses), len(segmented),
        )
        return updated, report(
            "segmentation", clauses,
            message=(
                "Clauses were identified from the document's own numbered "
                "structure because the AI extraction was incomplete. Titles "
                "marked as generated are short labels; the clause text is "
                "quoted from the document."
            ),
            pages=[c.page for c in segmented],
        )

    # 3. No structure found: keep Agent 1 (verified Qwen quotations)
    if intake.clauses:
        return intake, report("qwen", intake.clauses)

    # 4. Nothing found
    logger.info("Clause recovery: no clauses found")
    return intake, report(
        "none", [], incomplete=True,
        message=(
            "No contractual clauses could be "
            "identified in this document. Agreement type and parties are "
            "shown, but clause-based questions and legal evidence are not "
            "available. Check that the document has selectable text."
        ),
    )
