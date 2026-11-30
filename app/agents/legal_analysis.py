"""
Agent 2: Legal Analysis Agent.

Consumes the existing Agent 2 input contract (review_pipeline.
prepare_legal_analysis_input -> LegalAnalysisInput) and flags every
clause red / yellow / green from the user's point of view.

Model calls: local Ollama (OLLAMA_REASONING_MODEL, default qwen3.5:9b),
JSON structured output, thinking disabled, temperature 0, always inside
the shared inference limiter (one call at a time, waited for).

Everything the model must not decide is set by code afterwards
(validate_finding): original clause text, citation details, evidence
status, counts and limitations. The model may only cite evidence items
supplied for that clause; anything else is removed.
"""

import asyncio
import json
import logging
import os
import time
from pathlib import Path

from pydantic import ValidationError

from app.schemas.analysis import (
    EVIDENCE_GAP_SENTENCE,
    AnalysisResult,
    Finding,
    LegalBasisItem,
    ModelBatchReply,
    ModelFinding,
    RiskCounts,
)
from app.schemas.evidence import ClauseEvidence, EvidenceItem
from app.schemas.review import LegalAnalysisInput
from app.services.ai_limits import LimiterBusy
from app.services.review_pipeline import citation_text


logger = logging.getLogger(__name__)

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "legal_analysis_system.txt"

# Evidence items per clause sent to the model (retrieval returns <= 3)
MAX_EVIDENCE_PER_CLAUSE = 3
MAX_CLAUSE_CHARS = 1500
MAX_EVIDENCE_CHARS = 900
MODEL_TIMEOUT_SECONDS = 600.0
SLOT_WAIT_SECONDS = 900.0

PENDING_REVIEW_NOTE = "Based on sources pending legal review (not verified law)."
NOT_ANALYSED_REASON = "This clause could not be analysed automatically"


# ------------------------------------------
# Configuration (one place)
# ------------------------------------------

def agent2_model() -> str:
    """OLLAMA_REASONING_MODEL (e.g. qwen3:4b-instruct for comparison)."""
    return os.getenv("OLLAMA_REASONING_MODEL") or "qwen3.5:9b"


def agent2_evidence_mode() -> str:
    """TOR_LAW_AGENT2_EVIDENCE_MODE; default pending_review."""
    value = (os.getenv("TOR_LAW_AGENT2_EVIDENCE_MODE") or "pending_review").strip()
    return value if value in ("verified", "demo", "pending_review") else "pending_review"


def agent2_batch_size() -> int:
    """Clauses per model call (TOR_LAW_AGENT2_BATCH_SIZE, 1-4)."""
    try:
        value = int(os.getenv("TOR_LAW_AGENT2_BATCH_SIZE") or 2)
    except ValueError:
        value = 2
    return min(4, max(1, value))


def system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


# ------------------------------------------
# Model access (replaceable in tests)
# ------------------------------------------

async def chat_with_ollama(messages: list[dict], schema: dict, model: str,
                           num_predict: int) -> str:
    from ollama import AsyncClient
    from app.services import llm_client

    client = AsyncClient(host=llm_client.OLLAMA_HOST, timeout=MODEL_TIMEOUT_SECONDS)
    response = await client.chat(
        model=model, messages=messages, format=schema, think=False,
        options={"temperature": 0, "num_ctx": 8192, "num_predict": num_predict},
    )
    return response.message.content or ""


async def _wait_for_slot(limiter):
    """Background work waits its turn instead of failing when busy."""
    deadline = time.monotonic() + SLOT_WAIT_SECONDS
    while not limiter.try_acquire():
        if time.monotonic() > deadline:
            raise LimiterBusy(limiter.name)
        await asyncio.sleep(0.5)


async def _call_model(limiter, chat, messages, schema, model, num_predict) -> str:
    if limiter is None:
        return await chat(messages, schema, model, num_predict)
    await _wait_for_slot(limiter)
    try:
        return await chat(messages, schema, model, num_predict)
    finally:
        limiter.release()


# ------------------------------------------
# Prompt payloads
# ------------------------------------------

def _required_everywhere(schema: dict) -> dict:
    """Constrained decoding can skip optional fields: require them all."""
    for definition in [schema, *schema.get("$defs", {}).values()]:
        props = definition.get("properties")
        if props:
            definition["required"] = list(props)
            for prop in props.values():
                prop.pop("default", None)
    return schema


def reply_schema(clause_ids: list[str]) -> dict:
    schema = _required_everywhere(ModelBatchReply.model_json_schema())
    finding = schema["$defs"]["ModelFinding"]
    finding["properties"]["clause_id"]["enum"] = clause_ids
    schema["properties"]["findings"]["minItems"] = len(clause_ids)
    schema["properties"]["findings"]["maxItems"] = len(clause_ids)
    return schema


def _evidence_payload(item: EvidenceItem) -> dict:
    warnings = [w for w in item.conflict_warnings][:3]
    return {
        "section_id": item.section_id,
        "source": item.source_title,
        "section_number": item.section_number,
        "section_title": item.section_title,
        "provision_type": item.provision_type,
        "text": citation_text(item)[:MAX_EVIDENCE_CHARS],
        "keyword_relevance": item.relevance_score,
        "status": item.source_label,
        "warnings": warnings,
    }


def _agreement_payload(data: LegalAnalysisInput) -> dict:
    return {
        "agreement_type": data.agreement_type,
        "language": data.agreement_language,
        "user_role": data.user_role,
        "parties": data.parties[:6],
        "clarification_answers": [
            {"question": c.question, "answer": c.answer}
            for c in data.clarifications if c.answer
        ],
    }


def _clause_payload(clause_id, title, text, evidence) -> dict:
    return {
        "clause_id": clause_id,
        "title": title,
        "text": text[:MAX_CLAUSE_CHARS],
        "evidence": [_evidence_payload(i) for i in evidence[:MAX_EVIDENCE_PER_CLAUSE]],
    }


# ------------------------------------------
# Deterministic validation
# ------------------------------------------

def evidence_status_for(cited: list[EvidenceItem]) -> str:
    if not cited:
        return "unavailable"
    if any(i.overlapping_sources or i.amended_by for i in cited):
        return "conflicting"
    return "pending_review"


def not_analysed(clause_id, title, text, reason) -> Finding:
    return Finding(
        clause_id=clause_id, clause_title=title, risk_level="not_analysed",
        original_clause=text,
        risk_reason=f"{NOT_ANALYSED_REASON} ({reason}). Please review it "
                    "yourself or with a lawyer.",
        basis_type="evidence_gap", evidence_status="unavailable",
        confidence="low", limitations=[EVIDENCE_GAP_SENTENCE],
    )


def validate_finding(reply: ModelFinding, clause_id: str, title: str,
                     text: str, evidence: list[EvidenceItem]) -> Finding:
    """Apply every rule the model is not trusted with."""
    supplied = {i.section_id: i for i in evidence[:MAX_EVIDENCE_PER_CLAUSE]}
    limitations: list[str] = []

    basis: list[LegalBasisItem] = []
    cited: list[EvidenceItem] = []
    for entry in reply.legal_basis:
        item = supplied.get(entry.section_id.strip())
        if item is None:
            limitations.append(
                "A citation to a section that was not supplied for this "
                "clause was removed (it may not exist).")
            continue
        if item in cited:
            continue
        cited.append(item)
        basis.append(LegalBasisItem(
            section_id=item.section_id, source_title=item.source_title,
            section_number=item.section_number,
            how_it_applies=entry.how_it_applies.strip(),
        ))

    if basis:
        basis_type = "legal_evidence"
    elif reply.risk_level == "red":
        basis_type = "contract_wording_only"   # red without a valid citation
    elif not evidence:
        basis_type = "evidence_gap"            # nothing was supplied
    elif reply.basis_type == "legal_evidence":
        basis_type = "contract_wording_only"   # claimed evidence, cited none
    else:
        basis_type = reply.basis_type

    if basis:
        limitations.append(PENDING_REVIEW_NOTE)
        for item in cited:
            for warning in item.conflict_warnings:
                if warning not in limitations:
                    limitations.append(warning)
    else:
        limitations.append(EVIDENCE_GAP_SENTENCE)

    wording = (reply.suggested_wording or "").strip()
    return Finding(
        clause_id=clause_id, clause_title=title,
        risk_level=reply.risk_level,
        original_clause=text,                      # never the model's text
        risk_reason=reply.risk_reason.strip(),
        future_consequence=reply.future_consequence.strip(),
        recommendation=reply.recommendation.strip(),
        suggested_wording=(wording or None) if reply.risk_level != "green" else None,
        legal_basis=basis, basis_type=basis_type,
        evidence_status=evidence_status_for(cited),
        confidence=reply.confidence, limitations=limitations,
    )


def parse_reply(raw: str, clause_ids: list[str]) -> dict[str, ModelFinding]:
    """Raises ValueError when the reply is unusable."""
    try:
        reply = ModelBatchReply.model_validate_json(raw or "")
    except ValidationError as error:
        raise ValueError(f"invalid JSON or schema ({error.error_count()} error(s))") from error
    found = {}
    for finding in reply.findings:
        if finding.clause_id in clause_ids and finding.clause_id not in found:
            found[finding.clause_id] = finding
    if not found:
        raise ValueError("no finding matched the requested clauses")
    return found


# ------------------------------------------
# Main entry point
# ------------------------------------------

def _clause_rows(data: LegalAnalysisInput):
    """(clause_id, title, exact text, evidence) in Agent 1's order."""
    evidence_by_id = {c.clause_id: c for c in data.evidence.clauses}
    rows = []
    for number, clause in enumerate(data.clauses, start=1):
        clause_id = f"clause-{number}"
        ev: ClauseEvidence | None = evidence_by_id.get(clause_id)
        # Full original wording (recovered from the agreement when Agent
        # 1 shortened it); falls back to Agent 1's exact text
        text = ev.clause_exact_text if ev else clause.exact_text
        rows.append((clause_id, clause.title, text,
                     list(ev.retrieved_evidence) if ev else []))
    return rows


async def analyse_agreement(
    data: LegalAnalysisInput,
    *,
    limiter=None,
    chat=None,
    model: str | None = None,
    batch_size: int | None = None,
    progress=None,
    summarise: bool = True,
) -> AnalysisResult:
    """
    Analyse every clause. Never raises for model problems: a clause the
    model could not handle becomes `not_analysed` (never green).
    `progress(done, total)` is called after each batch.
    """
    started = time.perf_counter()
    chat = chat or chat_with_ollama
    model = model or agent2_model()
    batch_size = batch_size or agent2_batch_size()
    rows = _clause_rows(data)
    agreement = _agreement_payload(data)
    calls = 0
    findings: list[Finding] = []

    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        ids = [row[0] for row in batch]
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps({
                "agreement": agreement,
                "clauses": [_clause_payload(*row) for row in batch],
            }, ensure_ascii=False)},
        ]
        schema = reply_schema(ids)
        num_predict = 900 * len(batch)
        parsed: dict[str, ModelFinding] = {}
        failure = None

        for attempt in (1, 2):
            try:
                calls += 1
                raw = await _call_model(limiter, chat, messages, schema, model,
                                        num_predict)
                parsed = parse_reply(raw, ids)
                failure = None
                break
            except ValueError as error:
                failure = str(error)
                if attempt == 1:
                    messages = messages + [
                        {"role": "assistant", "content": (raw or "")[:4000]},
                        {"role": "user", "content": (
                            "Your reply was not valid for the schema "
                            f"({failure}). Return only the JSON object with "
                            "one finding per clause_id.")},
                    ]
            except Exception as error:     # model unavailable, timeout, busy
                failure = f"model call failed: {type(error).__name__}"
                logger.warning("Agent 2 model call failed (%s).", type(error).__name__)
                break

        for clause_id, title, text, evidence in batch:
            reply = parsed.get(clause_id)
            if reply is None:
                findings.append(not_analysed(
                    clause_id, title, text, failure or "no result returned"))
            else:
                findings.append(validate_finding(reply, clause_id, title, text, evidence))

        if progress:
            progress(len(findings), len(rows))

    counts = RiskCounts(**{
        level: sum(1 for f in findings if f.risk_level == level)
        for level in ("red", "yellow", "green", "not_analysed")
    })
    if summarise:
        summary, source, summary_calls = await _summary(
            data, findings, counts, limiter=limiter, chat=chat, model=model)
    else:
        summary, source, summary_calls = (
            template_summary(counts, len(findings)), "template", 0)

    return AnalysisResult(
        overall_summary=summary, risk_counts=counts, findings=findings,
        limitations=_overall_limitations(data),
        model=model, elapsed_seconds=round(time.perf_counter() - started, 1),
        evidence_mode=data.evidence.mode, model_calls=calls + summary_calls,
        summary_source=source,
    )


def _overall_limitations(data: LegalAnalysisInput) -> list[str]:
    items = [
        "Findings are based on legal sources pending legal review; they "
        "are not verified law and this is not legal advice.",
        *data.limitations,
        *[m.item for m in data.missing_information],
    ]
    seen, out = set(), []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def template_summary(counts: RiskCounts, total: int) -> str:
    text = (
        f"{total} clause(s) reviewed: {counts.red} red, {counts.yellow} "
        f"yellow and {counts.green} green."
    )
    if counts.not_analysed:
        text += f" {counts.not_analysed} could not be analysed automatically."
    if counts.red:
        text += " Resolve the red findings before signing."
    elif counts.yellow:
        text += " Clarify the yellow findings before signing."
    return text + " This is not legal advice; sources are pending legal review."


_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"overall_summary": {"type": "string", "maxLength": 600}},
    "required": ["overall_summary"],
}


async def _summary(data, findings, counts, *, limiter, chat, model):
    fallback = template_summary(counts, len(findings))
    analysed = [f for f in findings if f.risk_level != "not_analysed"]
    if not analysed:
        return fallback, "template", 0
    language = "Bangla" if data.agreement_language == "bn" else "English"
    messages = [
        {"role": "system", "content": (
            "Write a 2-3 sentence plain-language overall summary of an "
            "agreement review for the user, in " + language + ". Use only "
            "the findings given; do not add new issues, laws or advice "
            "beyond them. Say that sources are pending legal review. "
            "Return JSON only.")},
        {"role": "user", "content": json.dumps({
            "user_role": data.user_role,
            "counts": counts.model_dump(),
            "findings": [{"title": f.clause_title, "flag": f.risk_level,
                          "reason": f.risk_reason[:200]} for f in findings],
        }, ensure_ascii=False)},
    ]
    try:
        raw = await _call_model(limiter, chat, messages, _SUMMARY_SCHEMA, model, 400)
        summary = " ".join(json.loads(raw)["overall_summary"].split())
        if 20 <= len(summary) <= 800:
            return summary, "model", 1
    except Exception as error:
        logger.warning("Agent 2 summary failed (%s); template used.",
                       type(error).__name__)
    return fallback, "template", 1
