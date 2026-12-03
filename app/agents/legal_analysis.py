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
import re
import logging
import os
import time
from pathlib import Path

from pydantic import ValidationError

from app.schemas.analysis import (
    EVIDENCE_GAP_SENTENCE,
    AnalysisResult,
    DroppedCitation,
    Finding,
    LegalBasisItem,
    ModelBatchReply,
    ModelFinding,
    RiskCounts,
)
from app.schemas.evidence import ClauseEvidence, EvidenceItem
from app.schemas.review import LegalAnalysisInput
from app.services import analysis_checks as checks
from app.services.party_roles import duty_on as party_duty_on, short_name
from app.services.ai_limits import LimiterBusy
from app.services.review_pipeline import citation_text


logger = logging.getLogger(__name__)

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "legal_analysis_system.txt"

# Evidence items per clause sent to the model (retrieval returns <= 3)
MAX_EVIDENCE_PER_CLAUSE = 3
MAX_CLAUSE_CHARS = 1500
MAX_EVIDENCE_CHARS = 700
# Reply budget per clause (tokens); fits the schema's max lengths
NUM_PREDICT_PER_CLAUSE = 900
# Context window: the smallest of these that fits prompt + reply
NUM_CTX_STEPS = (4096, 6144, 8192, 12288)
MODEL_TIMEOUT_SECONDS = 600.0
SLOT_WAIT_SECONDS = 900.0

PENDING_REVIEW_NOTE = "Based on sources pending legal review (not verified law)."
NOT_ANALYSED_REASON = "This clause could not be analysed automatically"
DUTY_NOTE = "The duty in this clause is on the other side."
DOWNGRADE_NOTE = (
    "Downgraded from red to yellow: judged from the contract wording only, "
    "with low confidence."
)
EMPTY_RECOMMENDATION = {
    "red": "Ask for this clause to be changed before signing.",
    "yellow": "Ask for this clause to be clarified before signing.",
    "green": "",
}
EMPTY_REASON = {
    "red": "This clause may harm you as written; see the recommendation.",
    "yellow": "This clause needs clarification; see the recommendation.",
    "green": "No material issue was found in this clause.",
}
# English headline when the model's title was empty or removed
EMPTY_TITLE = {"red": "This clause can hurt you as written",
               "yellow": "This clause needs to be clearer",
               "green": "This clause looks fine for you"}
GREEN_REASON = "This part is clearly stated and does not put you at a disadvantage."
GENERIC_YELLOW_NOTE = (
    "Changed from yellow to green: no specific problem in the clause wording "
    "was named."
)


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
    """Clauses per model call (TOR_LAW_AGENT2_BATCH_SIZE, 1-4; default 1:
    measured within 3% of batch 4 on CPU, smaller context, per-clause
    retry and progress)."""
    try:
        value = int(os.getenv("TOR_LAW_AGENT2_BATCH_SIZE") or 1)
    except ValueError:
        value = 1
    return min(4, max(1, value))


def system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


# ------------------------------------------
# Model access (replaceable in tests)
# ------------------------------------------

def num_ctx_for(messages: list[dict], num_predict: int) -> int:
    """
    Smallest context window that fits the prompt and the reply. Prompt
    tokens are estimated from UTF-8 bytes / 3 (about 1 token per Bangla
    character, 1 per 3-4 English characters), so it errs on the large side.
    """
    prompt_bytes = sum(len(m["content"].encode("utf-8")) for m in messages)
    needed = prompt_bytes // 3 + num_predict + 256
    for size in NUM_CTX_STEPS:
        if needed <= size:
            return size
    return NUM_CTX_STEPS[-1]


async def chat_with_ollama(messages: list[dict], schema: dict, model: str,
                           num_predict: int) -> str:
    from ollama import AsyncClient
    from app.services import llm_client

    num_ctx = num_ctx_for(messages, num_predict)
    client = AsyncClient(host=llm_client.OLLAMA_HOST, timeout=MODEL_TIMEOUT_SECONDS)
    response = await client.chat(
        model=model, messages=messages, format=schema, think=False,
        options={"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
    )
    # Counts only (never content); thinking must stay empty with think=False
    eval_seconds = (response.eval_duration or 0) / 1e9
    logger.info(
        "Agent 2 call: num_ctx=%d prompt_tokens=%s output_tokens=%s "
        "tokens_per_s=%.2f thinking_chars=%d",
        num_ctx, response.prompt_eval_count, response.eval_count,
        (response.eval_count or 0) / eval_seconds if eval_seconds else 0.0,
        len(getattr(response.message, "thinking", None) or ""))
    return response.message.content or ""


async def free_other_models(model: str) -> None:
    """
    One model in memory at a time: unload every other loaded Ollama
    model (e.g. Agent 1's qwen3:4b-instruct) before Agent 2 starts.
    Best effort; never fails the analysis.
    """
    from ollama import AsyncClient
    from app.services import llm_client

    try:
        client = AsyncClient(host=llm_client.OLLAMA_HOST, timeout=60)
        loaded = await client.ps()
        for entry in loaded.models:
            name = entry.model or entry.name
            if name and name != model:
                await client.generate(model=name, prompt="", keep_alive=0)
                logger.info("Unloaded %s before Agent 2.", name)
    except Exception as error:
        logger.warning("Could not check loaded models (%s).", type(error).__name__)


async def unload_model(model: str) -> None:
    """Free Agent 2's model after an analysis so Agent 1 has memory."""
    from ollama import AsyncClient
    from app.services import llm_client

    try:
        client = AsyncClient(host=llm_client.OLLAMA_HOST, timeout=60)
        await client.generate(model=model, prompt="", keep_alive=0)
    except Exception as error:
        logger.warning("Could not unload %s (%s).", model, type(error).__name__)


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
    """
    What the model needs to judge relevance. Not sent (no information for
    the model, shown to the user by code instead): the keyword score, the
    source label (all sources are pending review, as the prompt says) and
    the provision type. Warnings are shortened.
    """
    payload = {
        "section_id": item.section_id,
        "source": item.source_title,
        "section_number": item.section_number,
        "section_title": item.section_title,
        "text": citation_text(item)[:MAX_EVIDENCE_CHARS],
    }
    if item.conflict_warnings:
        payload["warning"] = item.conflict_warnings[0][:160]
    return payload


def _agreement_payload(data: LegalAnalysisInput) -> dict:
    return {
        "agreement_type": data.agreement_type,
        "language": data.agreement_language,
        "user_role": data.user_role,
        "role_note": data.user_role_note,
        # Names only (Agent 1 may include whole address blocks)
        "parties": [short_name(p) for p in data.parties[:6]],
        "clarification_answers": [
            {"question": c.question, "answer": c.answer}
            for c in data.clarifications if c.answer
        ],
    }


def _clause_payload(clause_id, title, text, evidence, duty="unclear") -> dict:
    return {
        "clause_id": clause_id,
        "title": title,
        "duty_on": duty,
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


def boilerplate_finding(clause_id, title, text) -> Finding:
    """Formal clause (signatures, parties, date ...): decided by code."""
    return Finding(
        clause_id=clause_id, clause_title=title, risk_level="green",
        headline=checks.boilerplate_title(title),
        original_clause=text, risk_reason=checks.BOILERPLATE_REASON,
        future_consequence="",
        recommendation=("Check that names, dates and signatures are complete "
                        "and correct before signing."),
        suggested_wording=None,
        basis_type="contract_wording_only", evidence_status="unavailable",
        confidence="high", assessed_by="rule",
        limitations=["Formal clause: checked by a fixed rule, not by the AI model."],
    )


def _gate_citations(reply, title, text, evidence, extra_terms):
    """Supplied-only, deduplicated, relevance-gated citations."""
    supplied = {i.section_id: i for i in evidence[:MAX_EVIDENCE_PER_CLAUSE]}
    topics = checks.clause_topic_terms(title, text, extra_terms)
    basis, cited, dropped, notes = [], [], [], []
    for entry in reply.legal_basis:
        item = supplied.get(entry.section_id.strip())
        if item is None:
            notes.append(
                "A citation to a section that was not supplied for this "
                "clause was removed (it may not exist).")
            continue
        if item in cited or any(d.section_id == item.section_id for d in dropped):
            continue
        rejection = checks.citation_rejection(item, entry.how_it_applies, topics)
        if rejection:
            dropped.append(DroppedCitation(section_id=item.section_id,
                                           reason=rejection))
            continue
        cited.append(item)
        basis.append(LegalBasisItem(
            section_id=item.section_id, source_title=item.source_title,
            section_number=item.section_number,
            how_it_applies=" ".join(entry.how_it_applies.split()),
        ))
    if dropped:
        notes.append(
            f"{len(dropped)} retrieved section(s) cited by the model were not "
            "relied on (they failed the relevance check).")
    return basis, cited, dropped, notes


TEXT_FIELDS = ("title", "problem", "risk_reason", "example",
               "future_consequence", "recommendation", "suggested_wording")


def clean_texts(reply, clause_text: str, numbers: set[str], titles: list[str]):
    """
    Legal-claim filter (every field; proposed wording only for section
    numbers) and exaggeration filter (not the proposed wording).
    Returns (texts, sentences removed, legal-claim fields, overstated).
    """
    texts, removed, fields, overstated, bangla = {}, 0, [], 0, 0
    for name in TEXT_FIELDS:
        value, n = checks.strip_legal_claims(
            (getattr(reply, name, "") or "").strip(), numbers, titles,
            protected=(EVIDENCE_GAP_SENTENCE,),
            drafting=(name == "suggested_wording"))
        if n:
            fields.append(name)
        removed += n
        if name != "suggested_wording":
            value, m = checks.strip_exaggeration(value, clause_text)
            overstated += m
        value, b = checks.strip_non_english(value, drafting=(name == "suggested_wording"))
        bangla += b
        texts[name] = value
    return texts, removed, fields, overstated, bangla


def validate_finding(reply: ModelFinding, clause_id: str, title: str,
                     text: str, evidence: list[EvidenceItem],
                     extra_terms=(), duty_on: str = "unclear") -> Finding:
    """Apply every rule the model is not trusted with."""
    basis, cited, dropped, limitations = _gate_citations(
        reply, title, text, evidence, extra_terms)
    level = reply.risk_level
    confidence = reply.confidence

    if basis:
        basis_type = "legal_evidence"
    elif level == "red":
        basis_type = "contract_wording_only"   # red without a valid citation
    elif not evidence:
        basis_type = "evidence_gap"            # nothing was supplied
    elif reply.basis_type == "legal_evidence":
        basis_type = "contract_wording_only"   # claimed evidence, cited none
    else:
        basis_type = reply.basis_type

    # No legal claims outside the accepted citations; no overstatement
    numbers = {i.section_number.upper() for i in cited if i.section_number}
    titles = [i.source_title for i in cited]
    texts, removed, fields, overstated, bangla = clean_texts(reply, text, numbers, titles)
    for entry in basis:
        # A citation backs its own line; only other section numbers go
        if checks.section_numbers_in(entry.how_it_applies) - numbers:
            entry.how_it_applies = "Cited as relevant to this clause."
            removed += 1
            fields.append("how_it_applies")
    if removed:
        # Field names only (never the text)
        logger.info("Agent 2 legal-claim filter: %d sentence(s) removed from %s.",
                    removed, ", ".join(fields))
        limitations.append(checks.LEGAL_CLAIM_NOTE)
        confidence = checks.lower_confidence(confidence)
    if overstated:
        limitations.append(checks.EXAGGERATION_NOTE)
    if bangla:
        limitations.append(checks.NOT_ENGLISH_NOTE)

    # A yellow must name a specific problem in the wording
    # (judged on the model's own problem sentence: one emptied by the
    # filters above was specific and stays yellow)
    if level == "yellow" and checks.is_generic_problem(reply.problem):
        level = "green"
        if not checks.is_positive(texts["risk_reason"]):
            texts["risk_reason"] = GREEN_REASON
        texts["recommendation"] = "No change needed."
        texts["future_consequence"] = ""
        limitations.append(GENERIC_YELLOW_NOTE)

    if level == "red" and basis_type == "contract_wording_only" and confidence == "low":
        level = "yellow"
        limitations.append(DOWNGRADE_NOTE)

    # A duty on the other side is not, by itself, a red for the user
    # (never changed when duty_on is "unclear", "you" or "both")
    if level == "red" and duty_on == "other side" and not basis:
        level = "yellow"
        limitations.append(DUTY_NOTE)

    if basis:
        limitations.append(PENDING_REVIEW_NOTE)
        for item in cited:
            for warning in item.conflict_warnings:
                if warning not in limitations:
                    limitations.append(warning)
    else:
        limitations.append(EVIDENCE_GAP_SENTENCE)

    # Display-only closest related section (never evidence)
    closest = None
    if not basis:
        item = checks.closest_reference(
            evidence[:MAX_EVIDENCE_PER_CLAUSE],
            checks.clause_topic_terms(title, text, extra_terms))
        closest = item.section_id if item is not None else None

    wording = texts["suggested_wording"]
    return Finding(
        clause_id=clause_id, clause_title=title,
        clause_ids=[clause_id],
        risk_level=level,
        original_clause=text,                      # never the model's text
        headline=" ".join(texts["title"].split()) or EMPTY_TITLE[level],
        # Only words that really are in the clause (never invented text)
        trigger_quote=checks.verified_quote(reply.trigger_quote, text),
        problem=texts["problem"] if level != "green" else "",
        risk_reason=texts["risk_reason"] or EMPTY_REASON[level],
        example=texts["example"] if level != "green" else "",
        future_consequence=texts["future_consequence"],
        recommendation=texts["recommendation"] or EMPTY_RECOMMENDATION[level],
        suggested_wording=(wording or None) if level != "green" else None,
        legal_basis=basis, basis_type=basis_type,
        evidence_status=evidence_status_for(cited),
        confidence=confidence, limitations=limitations,
        dropped_citations=dropped, closest_reference=closest,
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
    """(clause_id, title, exact text, evidence, extra topic terms) in order."""
    evidence_by_id = {c.clause_id: c for c in data.evidence.clauses}
    rows = []
    for number, clause in enumerate(data.clauses, start=1):
        clause_id = f"clause-{number}"
        ev: ClauseEvidence | None = evidence_by_id.get(clause_id)
        # Full original wording (recovered from the agreement when Agent
        # 1 shortened it); falls back to Agent 1's exact text
        text = ev.clause_exact_text if ev else clause.exact_text
        prep = ev.query_preparation if ev else None
        extra = (list(prep.glossary_terms) + list(prep.translated_terms)) if prep else []
        rows.append((clause_id, clause.title, text,
                     list(ev.retrieved_evidence) if ev else [], extra))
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
    agreement_pass: bool = True,
) -> AnalysisResult:
    """
    Analyse every clause. Never raises for model problems: a clause the
    model could not handle becomes `not_analysed` (never green).
    `progress(done, total)` is called after each batch.
    """
    started = time.perf_counter()
    real_model = chat is None
    chat = chat or chat_with_ollama
    model = model or agent2_model()
    batch_size = batch_size or agent2_batch_size()
    rows = _clause_rows(data)
    agreement = _agreement_payload(data)
    calls = 0
    by_id: dict[str, Finding] = {}

    # Who must act in each clause (from the agreement's party labels)
    duties = {row[0]: party_duty_on(row[2], data.user_role_context) for row in rows}

    # Formal clauses are decided by code (no model call)
    model_rows = []
    for row in rows:
        clause_id, title, text = row[:3]
        if checks.is_boilerplate(title, text):
            by_id[clause_id] = boilerplate_finding(clause_id, title, text)
        else:
            model_rows.append(row)
    if progress:
        progress(len(by_id), len(rows))
    if real_model and model_rows:
        await free_other_models(model)

    for start in range(0, len(model_rows), batch_size):
        batch = model_rows[start:start + batch_size]
        ids = [row[0] for row in batch]
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": json.dumps({
                "agreement": agreement,
                "clauses": [_clause_payload(*row[:4], duties[row[0]]) for row in batch],
            }, ensure_ascii=False)},
        ]
        schema = reply_schema(ids)
        num_predict = NUM_PREDICT_PER_CLAUSE * len(batch)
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

        for clause_id, title, text, evidence, extra in batch:
            reply = parsed.get(clause_id)
            if reply is None:
                by_id[clause_id] = not_analysed(
                    clause_id, title, text, failure or "no result returned")
            else:
                by_id[clause_id] = validate_finding(
                    reply, clause_id, title, text, evidence, extra,
                    duty_on=duties[clause_id])

        if progress:
            progress(len(by_id), len(rows))

    findings = [by_id[row[0]] for row in rows]
    gaps = coverage_gaps(findings, rows)

    # Agreement-level pass: contradictions and missing clauses (one call)
    from app.agents import agreement_check

    check_notes, check_status, check_seconds = [], "skipped", 0.0
    if agreement_pass:
        async def call(messages, schema, model_name, num_predict):
            return await _call_model(limiter, chat, messages, schema, model_name,
                                     num_predict)

        check_started = time.perf_counter()
        extra, check_notes, check_calls, check_status = \
            await agreement_check.check_agreement(data, rows, findings,
                                                  call=call, model=model)
        check_seconds = round(time.perf_counter() - check_started, 1)
        calls += check_calls
        findings = findings + extra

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
    if real_model and calls + summary_calls:
        await unload_model(model)

    return AnalysisResult(
        overall_summary=summary, risk_counts=counts, findings=findings,
        limitations=_overall_limitations(data) + check_notes + (
            [coverage_note(gaps)] if gaps else []),
        coverage_gaps=gaps, agreement_check=check_status,
        agreement_check_seconds=check_seconds,
        model=model, elapsed_seconds=round(time.perf_counter() - started, 1),
        evidence_mode=data.evidence.mode, model_calls=calls + summary_calls,
        summary_source=source, user_role=data.user_role,
    )


def coverage_gaps(findings: list[Finding], rows) -> list[str]:
    """
    Topics of red / yellow clauses for which no retrieved section matched
    the topic, neither cited nor as a closest reference (clauses that were
    simply fine are not listed).
    """
    extra_by_id = {row[0]: row[4] for row in rows}
    gaps = []
    for finding in findings:
        if (finding.kind != "clause" or finding.assessed_by != "model"
                or finding.risk_level not in ("red", "yellow")
                or finding.legal_basis or finding.closest_reference):
            continue
        topics = sorted(checks.clause_topic_terms(
            finding.clause_title, finding.original_clause,
            extra_by_id.get(finding.clause_id, ())))
        if not topics:
            title = " ".join(finding.clause_title.split())
            topics = [title.lower() if title.isascii() else title]
        for topic in topics:
            if topic and topic not in gaps:
                gaps.append(topic)
    return gaps


def coverage_note(gaps: list[str]) -> str:
    return ("No law section was cited for: " + ", ".join(gaps)
            + ". Uploading fuller legal sources in the admin portal may "
              "improve these findings.")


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


_CONNECTOR = re.compile(
    r"^(?:(There (?:are|is)) also|Also|Additionally|However|Moreover|In addition)\b,?\s*",
    re.IGNORECASE)


def drop_leading_connector(summary: str) -> str:
    """After a sentence was removed, the new first sentence must not start
    with a connector ("There are also …" -> "There are …")."""
    match = _CONNECTOR.match(summary or "")
    if not match:
        return summary
    rest = summary[match.end():]
    if match.group(1):
        return f"{match.group(1)} {rest}"
    return rest[:1].upper() + rest[1:]


async def _summary(data, findings, counts, *, limiter, chat, model):
    fallback = template_summary(counts, len(findings))
    analysed = [f for f in findings if f.risk_level != "not_analysed"]
    if not analysed:
        return fallback, "template", 0
    messages = [
        {"role": "system", "content": (
            "Write a 2-3 sentence plain-language overall summary of an "
            "agreement review for the user, in plain English (also for "
            "Bangla agreements). Talk to the user as \"you\". Use only "
            "the findings given; do not add new issues, laws or advice "
            "beyond them. Say that sources are pending legal review. "
            "Return JSON only.")},
        {"role": "user", "content": json.dumps({
            "user_role": data.user_role,
            "counts": counts.model_dump(),
            "findings": [{"title": f.headline or f.clause_title, "flag": f.risk_level,
                          "reason": f.risk_reason[:200]} for f in findings],
        }, ensure_ascii=False)},
    ]
    try:
        raw = await _call_model(limiter, chat, messages, _SUMMARY_SCHEMA, model, 400)
        summary = " ".join(json.loads(raw)["overall_summary"].split())
        # Same rule as the findings: no law claims beyond accepted citations
        cited = [b for f in findings for b in f.legal_basis]
        summary, removed = checks.strip_legal_claims(
            summary, {b.section_number.upper() for b in cited if b.section_number},
            [b.source_title for b in cited])
        if removed:
            logger.info("Agent 2 legal-claim filter: %d sentence(s) removed "
                        "from the summary.", removed)
            summary = drop_leading_connector(summary)
        if 40 <= len(summary) <= 800:
            return summary, "model", 1
    except Exception as error:
        logger.warning("Agent 2 summary failed (%s); template used.",
                       type(error).__name__)
    return fallback, "template", 1
