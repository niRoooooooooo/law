"""
Phase 2R: clause-based legal evidence retrieval output.

These are SEARCH RESULTS (keyword relevance), not legal conclusions.
An item only says "this indexed passage shares terminology with the
clause"; it never says the law applies or that the clause is lawful.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# "pending_review" (Phase L1.1): explicit development testing with
# real but UNVERIFIED sources; never the default.
RetrievalMode = Literal["verified", "demo", "pending_review"]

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

    # Phase L2 (optional; absent for sources indexed before L2):
    # printed section identifier (e.g. "19A"; for an amending Act this
    # is the AMENDING Act's section), chapter, and what the text is
    section_number: str | None = None
    # Agent 2 phase: printed section title (from the index; display only)
    section_title: str | None = None
    chapter: str | None = None
    # "statutory_text" | "amendment_instruction" | ...
    provision_type: str | None = None
    # For an amendment instruction: the principal-Act section it changes
    amends: dict | None = None
    # Document-level: "unofficial_translation" | "translation" | "unspecified"
    text_status: str | None = None

    # Phase L2.1: set only when an administrator corrected the title
    # after this version was indexed. source_title is the corrected
    # title; this is the title the indexed version was recorded with.
    source_title_at_indexing: str | None = None
    metadata_updated_at: datetime | None = None

    # Pre-Agent 2 provenance. Values come from administrator metadata
    # or from the document's own text (Phase L2 profile); unknown
    # values stay None and are never guessed.
    agreement_categories: list[str] = Field(default_factory=list)
    act_number: str | None = None        # as printed, e.g. "Act No. 42 of 2006"
    act_year: int | None = None          # from the act number or printed title
    document_language: str | None = None
    # "selected_provisions" when the document says so; None = not stated
    coverage: str | None = None
    # "amending_act" | "principal_or_unspecified"
    document_role: str | None = None
    official_source_url: str | None = None

    # Duplicate / conflict handling (deterministic, see
    # evidence_retrieval). Each entry: document_id, source_title,
    # version, section_id, section_number, text_status,
    # verification_status, similarity (0-1 word-sequence ratio).
    # Equivalent wording in other sources: shown once, attributed here
    equivalent_sources: list[dict] = Field(default_factory=list)
    # Same provision in another edition / translation with DIFFERENT
    # wording (not merged, not discarded)
    overlapping_sources: list[dict] = Field(default_factory=list)
    # Amendment instructions found in the repository that target this
    # provision (effect and effective date are NOT determined)
    amended_by: list[dict] = Field(default_factory=list)
    # For an amendment instruction: the targeted principal provision,
    # when that provision is in the repository
    amended_provision: dict | None = None
    # Plain-language warnings for Agent 2 (conflicts, possible
    # outdated text, preference applied between equivalent sources)
    conflict_warnings: list[str] = Field(default_factory=list)


class QueryPreparation(BaseModel):
    """
    Pre-Agent 2: how a clause was turned into English search terms.
    The clause's original wording is never changed (clause_exact_text);
    translations and glossary terms are used for SEARCH ONLY.
    """

    clause_language: Literal["en", "bn", "mixed", "unknown"]

    # not_needed: English clause; translated: local model output used;
    # failed: model call failed or output rejected; skipped_no_sources:
    # no eligible sources, so no model call was made; disabled: not
    # requested (deterministic glossary only)
    translation_status: Literal[
        "not_needed", "translated", "failed", "skipped_no_sources", "disabled"
    ] = "not_needed"

    # Deterministic Bangla -> English legal terminology found in the clause
    glossary_terms: list[str] = Field(default_factory=list)
    # Machine translation (search aid only, unverified)
    translated_title: str | None = None
    translated_text: str | None = None
    translated_terms: list[str] = Field(default_factory=list)

    # Facts copied from the ORIGINAL clause (amounts, durations, dates,
    # percentages), with Bangla digits shown as ASCII digits
    preserved_facts: list[str] = Field(default_factory=list)
    has_negation: bool = False
    has_condition: bool = False

    # True when English search terms were available for a Bangla /
    # mixed clause (cross-language search actually attempted)
    cross_language_search: bool = False
    warnings: list[str] = Field(default_factory=list)


class QueryPreparationResult(BaseModel):
    """Per-clause query preparation for one agreement."""

    clauses: dict[str, QueryPreparation] = Field(default_factory=dict)
    llm_calls: int = 0
    translation_model: str | None = None
    elapsed_seconds: float = 0.0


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

    # Pre-Agent 2: multilingual query preparation (None for callers
    # that predate it)
    query_preparation: QueryPreparation | None = None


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

    # Pre-Agent 2: local model calls made to prepare queries
    query_llm_calls: int = 0

    disclaimer: str = (
        "Search results only. Passages were matched by shared "
        "terminology; this does not mean the law applies to the "
        "agreement or that any clause is lawful or unlawful."
    )
