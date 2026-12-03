"""
Agent 3: Independent Verifier.

Checks every Agent 2 finding before the user sees it. It does not re-run
Agent 2's reasoning:

- Deterministic checks (code, every finding): the cited section exists in
  the repository (current version) and its STORED text contains the
  excerpt Agent 2 was given; source status; amendment / conflict warnings
  shown; trigger quote really in the clause; role / duty consistency; the
  topic gate again; law statements without a citation; wording that puts
  the other side's duty on the user; counts behind the verdict.
- Model check (own prompt, own model, TOR_LAW_VERIFIER_MODEL) only where
  it adds value: every red, every cited finding, every contradiction and
  every clause whose duty is on the other side. The model sees the clause,
  the role note, duty_on, the claim (flag, problem, reason, how each
  section applies, recommendation) and the freshly fetched section text;
  never Agent 2's example, summary or confidence.

Code decides what changes, and verification never makes a finding
stricter: citations can be removed, red can become yellow, confidence can
go down, notes can be added. The only move to green is a yellow whose
"problem" was the other side's duty, corrected from code-detected duty
wording. Agent 2's original values are kept on the finding (audit trail).
"""

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from app.schemas.analysis import (
    AnalysisResult,
    DroppedCitation,
    Finding,
    ModelVerification,
    RiskCounts,
    Verification,
)
from app.schemas.review import LegalAnalysisInput
from app.services import analysis_checks as checks
from app.services import party_roles
from app.services.ai_limits import LimiterBusy


logger = logging.getLogger(__name__)

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "verifier_system.txt"
MODEL_TIMEOUT_SECONDS = 300.0
SLOT_WAIT_SECONDS = 900.0
NUM_PREDICT = 500
MAX_SECTION_CHARS = 1500
MAX_CLAUSE_CHARS = 1500

# Plain notes shown on cards
NOTE_CITATION_REMOVED = "A cited section was removed after a second check: {reason}"
NOTE_RED_LOST_CITATIONS = ("Changed from red to yellow: no cited law section was left "
                           "after the second check.")
NOTE_TOO_SEVERE = "Changed from red to yellow after a second check: {reason}"
NOTE_ROLE = "Changed from red to yellow: the duty in this clause is on the other side."
NOTE_CLOSER_LOOK = "The second check suggests a closer look at this clause."
NOTE_PARTLY = ("The cited section only partly supports this finding; confidence was "
               "lowered.")
NOTE_OVERCONFIDENT = "Confidence was lowered: the finding was stated more firmly than shown."
NOTE_RECOMMENDATION = "The suggested change may not fully fix the issue."
NOTE_WARNING = "A warning about the cited source was added: {warning}"
NOTE_TRIGGER = "The quoted clause words were removed: they were not found in the clause."
NOTE_LEGAL_CLAIM = ("A statement about the law without a matching cited section was "
                    "removed by the second check.")
NOTE_STATUS = ("The cited source's status in the repository is now '{now}' (the card "
               "showed '{shown}').")
NOTE_WRONG_SIDE = "Corrected by the second check: the explanation said you must act, but this duty is on the other side."
NOTE_WRONG_SIDE_GREEN = "Corrected by the second check: the duty is on the other side."
FAILED_NOTE = ("The second check (Agent 3) could not run; these are the first "
               "analysis results without an independent check.")

_WRONG_SIDE_TEXT = re.compile(
    r"\byou(?:'ll| will)?\s+(?:must|have to|has to|are responsible|are required to|"
    r"need to (?:provide|pay|give|inform|accept|replace|keep|maintain|supply|find|report)|"
    r"shall)\b|\bforces? you\b|\byou(?:'re| are)? (?:obliged|liable) to\b|"
    r"^you (?:must|have to|need to)\b|"
    # A headline / reason that opens with the user losing or giving
    # something up, on a clause whose duty is on the other side
    r"^you (?:lose|give up)\b",
    re.IGNORECASE,
)


# ------------------------------------------
# Configuration
# ------------------------------------------

def verifier_model() -> str:
    """TOR_LAW_VERIFIER_MODEL (default chosen from the seeded-error test)."""
    return os.getenv("TOR_LAW_VERIFIER_MODEL") or "qwen3.5:9b"


def verifier_enabled() -> bool:
    return (os.getenv("TOR_LAW_VERIFIER_ENABLED") or "1").strip() != "0"


def system_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


# ------------------------------------------
# Model access (replaceable in tests)
# ------------------------------------------

async def chat_with_ollama(messages: list[dict], schema: dict, model: str,
                           num_predict: int) -> str:
    from ollama import AsyncClient
    from app.services import llm_client

    prompt_bytes = sum(len(m["content"].encode("utf-8")) for m in messages)
    num_ctx = 4096 if prompt_bytes // 3 + num_predict + 256 <= 4096 else 8192
    client = AsyncClient(host=llm_client.OLLAMA_HOST, timeout=MODEL_TIMEOUT_SECONDS)
    response = await client.chat(
        model=model, messages=messages, format=schema, think=False,
        options={"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
    )
    logger.info("Agent 3 call: num_ctx=%d prompt_tokens=%s output_tokens=%s",
                num_ctx, response.prompt_eval_count, response.eval_count)
    return response.message.content or ""


async def _call(limiter, chat, messages, schema, model) -> str:
    if limiter is None:
        return await chat(messages, schema, model, NUM_PREDICT)
    deadline = time.monotonic() + SLOT_WAIT_SECONDS
    while not limiter.try_acquire():
        if time.monotonic() > deadline:
            raise LimiterBusy(limiter.name)
        await asyncio.sleep(0.5)
    try:
        return await chat(messages, schema, model, NUM_PREDICT)
    finally:
        limiter.release()


def reply_schema(section_ids: list[str]) -> dict:
    schema = ModelVerification.model_json_schema()
    for definition in [schema, *schema.get("$defs", {}).values()]:
        props = definition.get("properties")
        if props:
            definition["required"] = list(props)
            for prop in props.values():
                prop.pop("default", None)
    cites = schema["properties"]["citations"]
    cites["minItems"] = cites["maxItems"] = len(section_ids)
    if section_ids:
        schema["$defs"]["ModelCitationCheck"]["properties"]["section_id"]["enum"] = section_ids
    return schema


# ------------------------------------------
# Repository access (stored text, never Agent 2's excerpt)
# ------------------------------------------

_SECTION_ID = re.compile(r"^(?P<doc>[0-9a-fA-F-]{8,64}):v(?P<version>\d+):s(?P<index>\d+)$")


def fetch_section(repository, section_id: str) -> dict | None:
    """
    The stored section for a section_id, or None when it does not resolve
    (unknown document, version not current, archived, index out of range).
    """
    match = _SECTION_ID.match(section_id or "")
    if match is None or repository is None:
        return None
    try:
        data = repository.get_document(match["doc"], int(match["version"]))
    except Exception:
        return None
    source = data.get("source", {})
    if not source.get("is_active") or source.get("archived"):
        return None
    sections = data.get("sections") or []
    index = int(match["index"])
    if index >= len(sections):
        return None
    section = sections[index]
    return {
        "section_id": section_id,
        "content": section.get("content") or "",
        "title": section.get("title") or "",
        "heading": section.get("heading") or "",
        "section_number": section.get("section_number"),
        "source_title": source.get("title"),
        "verification_status": source.get("verification_status"),
        "is_demo": bool(source.get("is_demo")),
    }


def _norm(text: str) -> str:
    text = re.sub(r"Source PDF page\(s\):\s*[\d,\s\-–]+", " ", text or "", flags=re.IGNORECASE)
    return " ".join(text.split()).lower()


def contains_text(haystack: str, needle: str) -> bool:
    """Whitespace-insensitive containment (excerpt cut marks ignored)."""
    needle = _norm(needle).strip(" .…")
    if not needle:
        return True
    hay = _norm(haystack)
    # Retrieval may cut the excerpt with "…" at either end
    parts = [p.strip(" .") for p in re.split(r"…|\.\.\.", needle) if p.strip(" .")]
    return all(p in hay for p in parts)


# ------------------------------------------
# Per-finding context
# ------------------------------------------

def _context(finding: Finding, data: LegalAnalysisInput):
    evidence_by_clause = {c.clause_id: c for c in data.evidence.clauses}
    clause_ids = finding.clause_ids or ([finding.clause_id] if finding.kind == "clause" else [])
    items = {}
    extra = []
    for clause_id in clause_ids:
        ev = evidence_by_clause.get(clause_id)
        if ev is None:
            continue
        for item in ev.retrieved_evidence:
            items[item.section_id] = item
        prep = ev.query_preparation
        if prep:
            extra += list(prep.glossary_terms) + list(prep.translated_terms)
    duty = (party_roles.duty_on(finding.original_clause, data.user_role_context)
            if finding.kind == "clause" else "unclear")
    topics = checks.clause_topic_terms(finding.clause_title, finding.original_clause, extra)
    return items, duty, topics


def _lower(confidence: str) -> str:
    return checks.lower_confidence(confidence)


def _other_party(data: LegalAnalysisInput) -> tuple[str, str | None]:
    context = data.user_role_context or {}
    return (context.get("other_label") or "the other party", context.get("other_name"))


def duty_action(clause_text: str, data: LegalAnalysisInput) -> str:
    """Short action the other side must take, from the clause wording."""
    context = data.user_role_context or {}
    names = [n for n in (context.get("other_label"), context.get("other_name")) if n]
    for name in names:
        words = name.replace(".", " ").split()[:4]
        who = r"(?:the\s+)?" + r"[\s.]+".join(re.escape(w) for w in words)
        match = re.search(who + r"\s+(?:has to|have to|must|shall|will|agrees? to|is required to)\s+"
                          r"([^.;,]{3,90})", clause_text, re.IGNORECASE)
        if match:
            return " ".join(match.group(1).split()).rstrip(" .")
    return "do what this clause says"


# ------------------------------------------
# Deterministic checks (a-h, j); i is result-level
# ------------------------------------------

VISIBLE_FIELDS = ("headline", "problem", "risk_reason", "example",
                  "future_consequence", "recommendation")


def deterministic_checks(finding: Finding, data: LegalAnalysisInput, repository):
    """
    Returns (issues, citation_problems, stored_sections, fixes) where
    citation_problems maps section_id -> reason it must be removed and
    stored_sections maps section_id -> stored section for the model.
    """
    items, duty, topics = _context(finding, data)
    issues, problems, stored, fixes = [], {}, {}, {}

    for basis in finding.legal_basis:
        section = fetch_section(repository, basis.section_id)
        item = items.get(basis.section_id)
        # a. citation exists (current version, stored text)
        if section is None or not section["content"].strip():
            issues.append("citation_missing")
            problems[basis.section_id] = "the section was not found in the current legal repository"
            continue
        stored[basis.section_id] = section
        # b. Agent 2's excerpt is in the stored text
        if item is not None and not contains_text(section["content"], item.excerpt):
            issues.append("excerpt_mismatch")
            problems[basis.section_id] = "the quoted text does not match the stored section"
            continue
        # c. source status matches what the card shows
        if item is not None and section["verification_status"] != item.verification_status:
            issues.append("status_mismatch")
            fixes.setdefault("notes", []).append(NOTE_STATUS.format(
                now=section["verification_status"], shown=item.verification_status))
        # d. warnings shown
        if item is not None:
            for warning in item.conflict_warnings:
                if warning not in finding.limitations:
                    issues.append("warning_not_shown")
                    fixes.setdefault("warnings", []).append(warning)
        # g. topic gate re-check on the STORED section title
        probe = SimpleNamespace(section_title=section["title"], section_heading=section["heading"])
        if not checks.topics_match(topics, probe):
            issues.append("topic_mismatch")
            problems[basis.section_id] = "the section is about a different matter"

    # e. trigger quote really in the clause
    if finding.trigger_quote and checks.verified_quote(
            finding.trigger_quote, finding.original_clause) is None:
        issues.append("trigger_not_in_clause")
        fixes["drop_trigger"] = True

    # f. role / duty consistency
    if finding.risk_level == "red" and duty == "other side" and not finding.legal_basis:
        issues.append("role_mismatch")

    # h. law statements without a matching citation (after removals)
    kept = [b for b in finding.legal_basis if b.section_id not in problems]
    numbers = {b.section_number.upper() for b in kept if b.section_number}
    titles = [b.source_title for b in kept]
    cleaned = {}
    for name in VISIBLE_FIELDS:
        value = getattr(finding, name) or ""
        text, removed = checks.strip_legal_claims(value, numbers, titles)
        if removed:
            cleaned[name] = text
    if cleaned:
        issues.append("legal_claim_unsupported")
        fixes["cleaned"] = cleaned

    # j. the other side's duty described as the user's
    if duty == "other side" and any(
            _WRONG_SIDE_TEXT.search(getattr(finding, name) or "")
            for name in ("headline", "risk_reason", "example", "future_consequence")):
        issues.append("wrong_side_text")

    return issues, problems, stored, fixes, duty


# ------------------------------------------
# Model check
# ------------------------------------------

def needs_model(finding: Finding, duty: str) -> bool:
    if finding.risk_level == "not_analysed" or finding.assessed_by == "rule":
        return False
    return (finding.risk_level == "red" or bool(finding.legal_basis)
            or finding.kind == "contradiction" or duty == "other side")


def model_payload(finding: Finding, data: LegalAnalysisInput, duty: str, stored: dict) -> dict:
    return {
        "clause_text": finding.original_clause[:MAX_CLAUSE_CHARS],
        "role_note": data.user_role_note or f"The user is: {data.user_role}",
        "duty_on": duty,
        "claim": {
            "risk_level": finding.risk_level,
            "problem": finding.problem,
            "risk_reason": finding.risk_reason,
            "recommendation": finding.recommendation,
            "citations": [{"section_id": b.section_id, "how_it_applies": b.how_it_applies}
                          for b in finding.legal_basis if b.section_id in stored],
        },
        "sections": [{
            "section_id": sid, "act": s["source_title"], "section_number": s["section_number"],
            "title": s["title"], "text": " ".join(s["content"].split())[:MAX_SECTION_CHARS],
        } for sid, s in stored.items()],
    }


CALLS: list[int] = []      # model calls of the current verify_result run


async def model_check(finding, data, duty, stored, *, limiter, chat, model):
    """ModelVerification, or None when the model could not give a valid reply."""
    section_ids = [b.section_id for b in finding.legal_basis if b.section_id in stored]
    messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": json.dumps(
            model_payload(finding, data, duty, stored), ensure_ascii=False)},
    ]
    schema = reply_schema(section_ids)
    for attempt in (1, 2):
        try:
            CALLS.append(1)
            raw = await _call(limiter, chat, messages, schema, model)
            return ModelVerification.model_validate_json(raw or "")
        except (ValidationError, ValueError) as error:
            logger.warning("Agent 3 reply invalid (%s), attempt %d.", type(error).__name__, attempt)
        except Exception as error:     # model unavailable, timeout, busy
            logger.warning("Agent 3 model call failed (%s).", type(error).__name__)
            return None
    return None


# ------------------------------------------
# Applying the outcome (code decides)
# ------------------------------------------

def apply_verification(finding: Finding, data: LegalAnalysisInput, issues, problems,
                       stored, fixes, duty, reply: ModelVerification | None,
                       model_ran: bool, model_needed: bool) -> Finding:
    f = finding.model_copy(deep=True)
    notes: list[str] = list(fixes.get("notes", []))
    removed: list[DroppedCitation] = []
    changed = False
    original_level, original_conf = f.risk_level, f.confidence
    original_basis = [b.model_copy() for b in f.legal_basis]
    original_headline, original_reason = f.headline, f.risk_reason
    issues = list(issues)

    # Model per-citation verdicts
    support = {}
    if reply is not None:
        for check in reply.citations:
            verdict = check.support
            section = stored.get(check.section_id)
            if verdict == "supports" and section is not None and not (
                    check.quote and contains_text(section["content"], check.quote)):
                verdict = "partly"              # claimed support not shown in the text
                issues.append("quote_not_found")
            support[check.section_id] = verdict

    # Remove citations (code problems first, then model verdicts)
    kept = []
    for basis in f.legal_basis:
        reason = problems.get(basis.section_id)
        if reason is None and support.get(basis.section_id) in ("does_not_support", "unrelated"):
            issues.append(f"model_{support[basis.section_id]}")
            reason = (reply.reason if reply and reply.reason else
                      "the section does not say what the finding claims")
        if reason:
            removed.append(DroppedCitation(section_id=basis.section_id,
                                           reason=f"Second check: {reason}"))
            notes.append(NOTE_CITATION_REMOVED.format(reason=reason))
        else:
            kept.append(basis)
    if removed:
        changed = True
        f.legal_basis = kept
        f.dropped_citations = f.dropped_citations + removed
        if not kept:
            f.basis_type = "contract_wording_only"
            f.evidence_status = "unavailable"
            if f.risk_level == "red":
                f.risk_level = "yellow"
                notes.append(NOTE_RED_LOST_CITATIONS)

    # Partly supported citations: keep, lower confidence
    if any(support.get(b.section_id) == "partly" for b in f.legal_basis):
        issues.append("model_partly")
        f.confidence = _lower(f.confidence)
        notes.append(NOTE_PARTLY)
        changed = True

    # Warnings that were not shown
    for warning in fixes.get("warnings", []):
        if warning not in f.limitations:
            f.limitations.append(warning)
            notes.append(NOTE_WARNING.format(warning=warning))
            changed = True

    # Trigger quote not in the clause
    if fixes.get("drop_trigger"):
        f.trigger_quote = None
        notes.append(NOTE_TRIGGER)
        changed = True

    # Law statements without a citation
    for name, value in fixes.get("cleaned", {}).items():
        setattr(f, name, value)
    if fixes.get("cleaned"):
        notes.append(NOTE_LEGAL_CLAIM)
        changed = True

    # Flag: never stricter. Red -> yellow for role mismatch / too severe / wrong side
    flag = reply.flag_justified if reply is not None else "yes"
    if f.risk_level == "red" and not f.legal_basis and (
            "role_mismatch" in issues or (duty == "other side")):
        if "role_mismatch" not in issues:
            issues.append("role_mismatch")
        f.risk_level = "yellow"
        notes.append(NOTE_ROLE)
        changed = True
    # A red backed by a citation the verifier itself confirmed (quote
    # found in the stored text) is not downgraded for "too severe": the
    # law section stands; the user is asked to take a closer look instead
    backed = bool(f.legal_basis) and all(
        support.get(b.section_id) == "supports" for b in f.legal_basis)
    if flag == "too_mild" and duty == "other side":
        flag = "yes"            # a duty on the other side is not "too mild" for the user
    closer_look = flag == "too_mild"
    if f.kind == "contradiction" and flag in ("too_severe", "wrong_side"):
        # The model may never downgrade a contradiction (code checks still
        # apply): it can only ask for a closer look
        issues.append(f"model_{flag}_contradiction")
        notes.append(NOTE_CLOSER_LOOK)
        closer_look = True
    elif f.risk_level == "red" and flag == "too_severe" and backed:
        issues.append("model_too_severe_backed")
        notes.append(NOTE_CLOSER_LOOK)
        closer_look = True
    elif f.risk_level == "red" and flag in ("too_severe", "wrong_side"):
        f.risk_level = "yellow"
        issues.append(f"model_{flag}")
        notes.append(NOTE_TOO_SEVERE.format(reason=(reply.reason or "the flag was too severe")))
        changed = True
    if flag == "too_mild":
        issues.append("model_too_mild")
        notes.append(NOTE_CLOSER_LOOK)

    if reply is not None:
        if reply.overconfident and not backed:
            f.confidence = _lower(f.confidence)
            issues.append("model_overconfident")
            notes.append(NOTE_OVERCONFIDENT)
            changed = True
        if not reply.recommendation_consistent:
            issues.append("model_recommendation_inconsistent")
            notes.append(NOTE_RECOMMENDATION)
            changed = True
        if duty == "other side" and reply.explains_correct_side == "no" \
                and "wrong_side_text" not in issues:
            issues.append("wrong_side_text")

    # Wrong-side wording: code-written text from the role context
    if "wrong_side_text" in issues and duty == "other side":
        other_label, other_name = _other_party(data)
        who = f"{other_label} ({other_name})" if other_name else other_label
        f.headline = f"This duty is on {other_label}, not on you"
        f.risk_reason = (f"This clause requires {who} to "
                         f"{duty_action(f.original_clause, data)}. "
                         "It does not put this duty on you.")
        f.example = ""
        f.future_consequence = ""
        if _WRONG_SIDE_TEXT.search(f.recommendation or ""):
            f.recommendation = f"No change needed for you; this duty is on {other_label}."
        notes.append(NOTE_WRONG_SIDE)
        changed = True
        # The only move to green: a yellow whose problem was the other
        # side's duty (duty_on from code), with no other problem left
        problem = f.problem or ""
        if f.risk_level == "yellow" and (not problem.strip() or _WRONG_SIDE_TEXT.search(problem)):
            f.risk_level = "green"
            f.problem = ""
            f.suggested_wording = None
            notes.append(NOTE_WRONG_SIDE_GREEN)
        elif _WRONG_SIDE_TEXT.search(problem):
            f.problem = ""

    # ⚠️ only when the flag, a citation or visible text changed; notes or
    # confidence alone keep the ✅ / ⚪ badge (notes are shown under it)
    material = (
        f.risk_level != original_level
        or [b.section_id for b in f.legal_basis] != [b.section_id for b in original_basis]
        or any(getattr(f, name) != getattr(finding, name)
               for name in ("headline", "risk_reason", "example", "future_consequence"))
    )
    if material:
        status = "adjusted"
    elif model_needed and not model_ran:
        status = "not_checked"
    elif closer_look:
        status = "closer_look"
    elif model_ran:
        status = "confirmed"
    else:
        status = "rules_only"

    f.verification = Verification(
        status=status, checked_by="model" if model_ran else "rules",
        issues=sorted(set(issues)), notes=notes,
        reason=(reply.reason if reply is not None else ""),
        removed_citations=removed,
        original_risk_level=original_level, original_confidence=original_conf,
        original_legal_basis=original_basis,
        original_headline=original_headline if f.headline != original_headline else None,
        original_risk_reason=original_reason if f.risk_reason != original_reason else None,
    )
    return f


# ------------------------------------------
# Whole result
# ------------------------------------------

def recount(findings: list[Finding]) -> RiskCounts:
    return RiskCounts(**{level: sum(1 for f in findings if f.risk_level == level)
                         for level in ("red", "yellow", "green", "not_analysed")})


def summary_line(findings: list[Finding]) -> str:
    statuses = [f.verification.status for f in findings if f.verification]
    removed = sum(len(f.verification.removed_citations) for f in findings if f.verification)
    parts = []
    for key, label in (("confirmed", "confirmed"), ("adjusted", "adjusted"),
                       ("closer_look", "flagged for a closer look"),
                       ("rules_only", "checked by rules only"),
                       ("not_checked", "could not be checked")):
        n = statuses.count(key)
        if n:
            parts.append(f"{n} {label}")
    if removed:
        parts.append(f"{removed} citation{'s' if removed != 1 else ''} removed")
    return "Second check: " + (", ".join(parts) if parts else "nothing to check") + "."


def mark_failed(result: AnalysisResult, model: str | None) -> AnalysisResult:
    """Agent 2's results unchanged, clearly marked as not double-checked."""
    findings = []
    for finding in result.findings:
        f = finding.model_copy(deep=True)
        f.verification = Verification(
            status="not_checked", original_risk_level=f.risk_level,
            original_confidence=f.confidence,
            original_legal_basis=[b.model_copy() for b in f.legal_basis])
        findings.append(f)
    return result.model_copy(update={
        "findings": findings, "verification_status": "failed",
        "verification_summary": "Second check: could not run.",
        "verifier_model": model,
        "limitations": result.limitations + [FAILED_NOTE],
    })


async def verify_result(result: AnalysisResult, data: LegalAnalysisInput, *,
                        repository=None, limiter=None, chat=None, model=None,
                        progress=None) -> AnalysisResult:
    """
    Check every finding; never raises. A total failure returns Agent 2's
    results with a note (never hides results).
    """
    started = time.perf_counter()
    real_model = chat is None
    chat = chat or chat_with_ollama
    model = model or verifier_model()
    CALLS.clear()
    try:
        if repository is None:
            from app.services.evidence_retrieval import get_repository
            repository = get_repository()
        total = len(result.findings)
        prepared = []
        for finding in result.findings:
            issues, problems, stored, fixes, duty = deterministic_checks(finding, data, repository)
            prepared.append((finding, issues, problems, stored, fixes, duty,
                             needs_model(finding, duty)))
        if real_model and any(p[-1] for p in prepared):
            from app.agents.legal_analysis import free_other_models
            await free_other_models(model)
        verified = []
        for number, (finding, issues, problems, stored, fixes, duty, needed) in enumerate(prepared, 1):
            reply = None
            if needed:
                reply = await model_check(finding, data, duty, stored,
                                          limiter=limiter, chat=chat, model=model)
            verified.append(apply_verification(
                finding, data, issues, problems, stored, fixes, duty, reply,
                model_ran=reply is not None, model_needed=needed))
            if progress:
                progress(number, total)
        if real_model and any(p[-1] for p in prepared):
            from app.agents.legal_analysis import unload_model
            await unload_model(model)
        counts = recount(verified)
        limitations = list(result.limitations)
        # i. verdict consistency: counts are recomputed from the final flags
        if counts != result.risk_counts:
            logger.info("Agent 3 changed the counts: %s -> %s",
                        result.risk_counts.model_dump(), counts.model_dump())
        return result.model_copy(update={
            "findings": verified, "risk_counts": counts,
            "limitations": limitations,
            "verification_status": "done",
            "verification_summary": summary_line(verified),
            "verifier_model": model,
            "verifier_calls": len(CALLS),
            "verifier_seconds": round(time.perf_counter() - started, 1),
        })
    except Exception as error:
        logger.error("Agent 3 failed (%s); first-analysis results shown.",
                     type(error).__name__)
        failed = mark_failed(result, model)
        return failed.model_copy(update={
            "verifier_seconds": round(time.perf_counter() - started, 1)})
