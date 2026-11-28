"""
Phase 2R: clause-based legal evidence retrieval output.

These are SEARCH RESULTS (keyword relevance), not legal conclusions.
An item only says "this indexed passage shares terminology with the
clause"; it never says the law applies or that the clause is lawful.
"""

from typing import Literal

from pydantic import BaseModel, Field


RetrievalMode = Literal["verified", "demo"]

RetrievalStatus = Literal[
    # At least one passage passed the relevance threshold
    "evidence_found",
    # Eligible sources exist, but none were relevant enough
    "no_relevant_evidence",
    # No source matches the mode / jurisdiction / agreement type
    "no_eligible_sources",
    # Clause had no searchable text
    "skipped_empty_clause",
]

JurisdictionStatus = Literal[
    # Agreement text names the jurisdiction explicitly
    "established",
    # Not stated in the agreement: results are not confirmed to apply
    "unconfirmed",
]


class EvidenceItem(BaseModel):

    source_document_id: str
    source_title: str
    version: int

    # Stable: "<document_id>:v<version>:s<section_index>".
    # Index files are immutable per version, so this never moves.
    section_id: str
    section_index: int
    section_heading: str

    # Exact substring of the indexed section text (verified on build)
    excerpt: str
    excerpt_is_full_section: bool

    page_start: int | None = None
    page_end: int | None = None

    relevance_score: float
    matched_terms: list[str] = Field(default_factory=list)
    match_basis: Literal["keyword_relevance"] = "keyword_relevance"

    jurisdiction: str
    verification_status: Literal[
        "demo", "pending_legal_review", "lawyer_verified"
    ]
    is_demo: bool

    # Human-readable caution label shown with the passage
    source_label: str


class ClauseEvidence(BaseModel):

    clause_id: str
    clause_title: str

    # Full clause text recovered from the agreement where possible
    # (Agent 1's display text may be shortened)
    clause_exact_text: str
    clause_text_source: Literal["agreement_text", "agent1_clause"]

    search_queries: list[str] = Field(default_factory=list)
    retrieved_evidence: list[EvidenceItem] = Field(default_factory=list)
    retrieval_status: RetrievalStatus

    # Plain-language explanation for empty results
    note: str | None = None


class EvidenceReport(BaseModel):

    mode: RetrievalMode
    agreement_type: str

    # Jurisdiction searched, and whether the agreement established it
    jurisdiction: str
    jurisdiction_status: JurisdictionStatus
    jurisdiction_basis: str

    eligible_source_count: int
    # Sources excluded only because of the demo/verified mode
    # (reported, never used as a fallback)
    excluded_by_mode_count: int

    clauses: list[ClauseEvidence] = Field(default_factory=list)

    # Set when retrieval failed; Agent 1 results are still shown
    error: str | None = None

    disclaimer: str = (
        "Search results only. Passages were matched by shared "
        "terminology; this does not mean the law applies to the "
        "agreement or that any clause is lawful or unlawful."
    )
