"""
Agent 2 (Legal Analysis Agent) output contract.

Fields marked "code" are always set by deterministic code after the
model reply, never taken from the model: original_clause,
legal_basis source details, evidence_status, risk_counts, limitations.
"""

from typing import Literal

from pydantic import BaseModel, Field


RiskLevel = Literal["red", "yellow", "green", "not_analysed"]
BasisType = Literal["legal_evidence", "contract_wording_only", "evidence_gap"]
EvidenceStatus = Literal["pending_review", "conflicting", "unavailable"]
Confidence = Literal["low", "medium", "high"]

EVIDENCE_GAP_SENTENCE = (
    "The available legal repository does not contain sufficient evidence "
    "to determine whether this clause complies with applicable "
    "Bangladesh law."
)


class LegalBasisItem(BaseModel):
    # Must be the section_id of an evidence item supplied for the clause
    section_id: str
    source_title: str          # code: copied from the evidence item
    section_number: str | None = None   # code: copied from the evidence item
    how_it_applies: str


class DroppedCitation(BaseModel):
    # A supplied section the model cited but code did not accept
    section_id: str
    reason: str


class Finding(BaseModel):
    clause_id: str
    clause_title: str
    # "clause": one clause; "contradiction" / "missing": agreement-level
    # pass (clause_ids lists every clause involved; empty for missing)
    kind: Literal["clause", "contradiction", "missing"] = "clause"
    clause_ids: list[str] = Field(default_factory=list)
    risk_level: RiskLevel
    original_clause: str       # code: Agent 1's exact text
    # Plain headline of the issue (model; falls back to the clause title)
    headline: str = ""
    # Exact clause words that caused the flag; code-verified against the
    # clause text, None when the model's quote was not found there
    trigger_quote: str | None = None
    # Red / yellow: the specific issue in the wording (one sentence)
    problem: str = ""
    risk_reason: str = ""
    # Red / yellow only: a realistic situation showing the harm
    example: str = ""
    future_consequence: str = ""
    recommendation: str = ""
    # Safer replacement wording for red / yellow findings
    suggested_wording: str | None = None
    legal_basis: list[LegalBasisItem] = Field(default_factory=list)
    basis_type: BasisType = "evidence_gap"
    evidence_status: EvidenceStatus = "unavailable"   # code
    confidence: Confidence = "low"
    limitations: list[str] = Field(default_factory=list)
    dropped_citations: list[DroppedCitation] = Field(default_factory=list)
    # Display-only: closest related retrieved section when nothing was
    # cited (never evidence, never supports a red)
    closest_reference: str | None = None
    # "model", or "rule" for formal clauses decided by code (no model call)
    assessed_by: Literal["model", "rule"] = "model"


class RiskCounts(BaseModel):
    red: int = 0
    yellow: int = 0
    green: int = 0
    not_analysed: int = 0


class AnalysisResult(BaseModel):
    overall_summary: str
    risk_counts: RiskCounts
    findings: list[Finding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    model: str
    elapsed_seconds: float
    evidence_mode: str
    model_calls: int = 0
    user_role: str | None = None
    # Titles of analysed clauses with no accepted law section (admin note)
    coverage_gaps: list[str] = Field(default_factory=list)
    # Agreement-level pass (contradictions, missing clauses)
    agreement_check: Literal["done", "failed", "skipped"] = "skipped"
    agreement_check_seconds: float = 0.0
    summary_source: Literal["model", "template"] = "template"


# ------------------------------------------
# What the MODEL returns (validated, then completed by code)
# ------------------------------------------

class ModelLegalBasis(BaseModel):
    section_id: str = Field(max_length=200)
    # One line: why this section is about the same matter as the clause
    how_it_applies: str = Field(max_length=200)


class ModelFinding(BaseModel):
    clause_id: str = Field(max_length=20)
    title: str = Field(default="", max_length=90)
    trigger_quote: str = Field(default="", max_length=200)
    risk_level: Literal["red", "yellow", "green"]
    # Red / yellow: the specific issue in the wording; "" for green
    problem: str = Field(default="", max_length=250)
    risk_reason: str = Field(min_length=1, max_length=400)
    example: str = Field(default="", max_length=400)
    future_consequence: str = Field(max_length=200)
    recommendation: str = Field(max_length=300)
    suggested_wording: str = Field(default="", max_length=350)
    legal_basis: list[ModelLegalBasis] = Field(default_factory=list, max_length=3)
    basis_type: BasisType
    confidence: Confidence


class ModelBatchReply(BaseModel):
    findings: list[ModelFinding]


# ------------------------------------------
# Agreement-level pass (one call after the per-clause analysis)
# ------------------------------------------

class ModelContradiction(BaseModel):
    clause_ids: list[str] = Field(min_length=2, max_length=6)
    title: str = Field(max_length=90)
    problem: str = Field(max_length=250)
    risk_level: Literal["red", "yellow"]
    example: str = Field(default="", max_length=400)
    recommendation: str = Field(max_length=300)
    suggested_wording: str = Field(default="", max_length=350)


class ModelMissing(BaseModel):
    item: str = Field(max_length=60)
    title: str = Field(max_length=90)
    why_it_matters: str = Field(max_length=300)
    sample_clause: str = Field(max_length=350)


class ModelAgreementReply(BaseModel):
    contradictions: list[ModelContradiction] = Field(default_factory=list, max_length=4)
    missing: list[ModelMissing] = Field(default_factory=list, max_length=8)
