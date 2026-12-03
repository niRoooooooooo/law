"""
Pre-Agent 2: the input contract for the future Legal Analysis Agent
(Agent 2). Built by app.services.review_pipeline from Agent 1's result
and the evidence retrieval report; nothing here reasons about the law.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.evidence import EvidenceReport
from app.schemas.intake import ExtractedClause


AGENT2_INTERFACE_VERSION = "agent2-input-1"


class ClarificationItem(BaseModel):
    question: str
    # None = not answered yet (never inferred)
    answer: str | None = None


class MissingInformation(BaseModel):
    # What is missing, in plain language
    item: str
    # Where it came from: Agent 1 question, unknown user role,
    # unconfirmed jurisdiction, retrieval gap, translation failure
    kind: Literal[
        "clarification",
        "user_role",
        "jurisdiction",
        "no_eligible_sources",
        "no_relevant_evidence",
        "translation",
    ]
    clause_id: str | None = None


class LegalAnalysisInput(BaseModel):
    """
    Everything Agent 2 receives. Evidence items are SEARCH RESULTS
    (keyword relevance) with their source warnings; category
    eligibility never means a law applies, and missing evidence never
    means a clause is lawful.
    """

    interface_version: str = AGENT2_INTERFACE_VERSION

    agreement_text: str
    agreement_type: str
    agreement_language: str
    user_role: str
    # Agent 2 phase: how the agreement labels the user and the other side
    # (app.services.party_roles); set from the intake page choice
    user_role_note: str | None = None
    # name / label / other_name / other_label (party_roles.role_context)
    user_role_context: dict | None = None
    parties: list[str] = Field(default_factory=list)
    clauses: list[ExtractedClause] = Field(default_factory=list)
    clarifications: list[ClarificationItem] = Field(default_factory=list)

    # Per-clause evidence (ClauseEvidence.clause_id = "clause-<n>",
    # in the order of `clauses`), relevance scores, source labels,
    # conflict / amendment warnings and query preparation details
    evidence: EvidenceReport

    # Deduplicated warnings across all evidence (verification status,
    # unofficial translations, conflicts, possible outdated text)
    evidence_warnings: list[str] = Field(default_factory=list)
    missing_information: list[MissingInformation] = Field(default_factory=list)

    # Fixed reminders of what the evidence layer does NOT establish
    limitations: list[str] = Field(default_factory=lambda: [
        "Evidence items are keyword search results, not legal conclusions.",
        "Category eligibility does not mean a retrieved law applies.",
        "No retrieved evidence does not mean a clause is lawful.",
        "Unverified and unofficially translated sources are not "
        "authoritative legal text.",
    ])
