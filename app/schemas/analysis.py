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


class Finding(BaseModel):
    clause_id: str
    clause_title: str
    risk_level: RiskLevel
    original_clause: str       # code: Agent 1's exact text
    risk_reason: str = ""
    future_consequence: str = ""
    recommendation: str = ""
    # Safer replacement wording for red / yellow findings
    suggested_wording: str | None = None
    legal_basis: list[LegalBasisItem] = Field(default_factory=list)
    basis_type: BasisType = "evidence_gap"
    evidence_status: EvidenceStatus = "unavailable"   # code
    confidence: Confidence = "low"
    limitations: list[str] = Field(default_factory=list)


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
    summary_source: Literal["model", "template"] = "template"


# ------------------------------------------
# What the MODEL returns (validated, then completed by code)
# ------------------------------------------

class ModelLegalBasis(BaseModel):
    section_id: str = Field(max_length=200)
    how_it_applies: str = Field(max_length=300)


class ModelFinding(BaseModel):
    clause_id: str = Field(max_length=20)
    relevant_section_ids: list[str] = Field(default_factory=list, max_length=10)
    risk_level: Literal["red", "yellow", "green"]
    risk_reason: str = Field(min_length=1, max_length=700)
    future_consequence: str = Field(max_length=250)
    recommendation: str = Field(max_length=450)
    suggested_wording: str = Field(default="", max_length=450)
    legal_basis: list[ModelLegalBasis] = Field(default_factory=list, max_length=5)
    basis_type: BasisType
    confidence: Confidence


class ModelBatchReply(BaseModel):
    findings: list[ModelFinding]
