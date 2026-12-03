"""
Agent 2, agreement-level pass: ONE extra model call after the per-clause
analysis that looks at the agreement as a whole.

- Contradictions: groups of clauses that set different rules for the
  same matter. Code drops clause IDs that are not Agent 1's clauses and
  groups left with fewer than two clauses.
- Missing important clauses: the model judges which items of a fixed
  per-type checklist are absent; code double-checks with keywords
  (English + Bangla) and drops items that are clearly present. Missing
  items are yellow, red only when the agreement has no payment terms at
  all.

No law is supplied to this call, so no law may be cited or claimed: the
legal-claim and exaggeration filters remove such sentences. If the call
fails, the per-clause results stand and a limitation note is added.
"""

import json
import logging
from pathlib import Path

from pydantic import ValidationError

from app.schemas.analysis import Finding, ModelAgreementReply
from app.services import analysis_checks as checks


logger = logging.getLogger(__name__)

PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "agreement_check_system.txt"
MAX_CLAUSE_CHARS = 500
NUM_PREDICT = 1400

CHECK_FAILED_NOTE = (
    "The agreement-level check (contradictions between clauses and missing "
    "clauses) could not be completed; only the clause-by-clause results are shown."
)
CHECK_NOTE = "Found by the agreement-level check, which compares the clauses."
MISSING_NOTE = "Found by the agreement-level check of important clauses for this type of agreement."


def reply_schema(clause_ids: list[str], checklist: list[str]) -> dict:
    from app.agents.legal_analysis import _required_everywhere

    schema = _required_everywhere(ModelAgreementReply.model_json_schema())
    defs = schema["$defs"]
    defs["ModelContradiction"]["properties"]["clause_ids"]["items"]["enum"] = clause_ids
    defs["ModelMissing"]["properties"]["item"]["enum"] = checklist or ["none"]
    return schema


def _payload(data, rows, findings) -> dict:
    by_id = {f.clause_id: f for f in findings}
    return {
        "agreement_type": data.agreement_type,
        "user_role": data.user_role,
        "role_note": data.user_role_note,
        "clauses": [{
            "clause_id": clause_id, "title": title,
            "text": text[:MAX_CLAUSE_CHARS],
            "flag": by_id[clause_id].risk_level if clause_id in by_id else "unknown",
        } for clause_id, title, text, *_ in rows],
        "checklist": checks.checklist_for(_key(data, rows)),
    }


def _clean(value: str, clause_text: str, drafting: bool = False) -> tuple[str, int]:
    value, n = checks.strip_legal_claims((value or "").strip(), set(), [],
                                         drafting=drafting)
    m = 0
    if not drafting:
        value, m = checks.strip_exaggeration(value, clause_text)
    value, b = checks.strip_non_english(value, drafting=drafting)
    return value, n + m + b


def _key(data, rows) -> str:
    return checks.checklist_key(data.agreement_type, [row[2] for row in rows])


NO_SHARED_TOPIC_NOTE = ("A suggested contradiction was dropped because its clauses "
                        "are about different matters.")


def build_findings(reply: ModelAgreementReply, data, rows) -> tuple[list[Finding], list[str]]:
    """Validate the model's reply into findings. Returns (findings, notes)."""
    titles = {clause_id: title for clause_id, title, *_ in rows}
    texts = {clause_id: text for clause_id, _, text, *_ in rows}
    all_text = "\n".join(texts.values())
    evidence = [item for row in rows for item in row[3]]
    findings, notes = [], []

    topics = {row[0]: checks.clause_topic_terms(row[1], row[2], row[4] if len(row) > 4 else ())
              for row in rows}
    seen_groups = set()
    for n, c in enumerate(reply.contradictions, start=1):
        ids = []
        for clause_id in c.clause_ids:
            if clause_id in titles and clause_id not in ids:
                ids.append(clause_id)              # Agent 1's clauses only
        if len(ids) >= 2 and not checks.shared_topics(
                [topics[i] for i in ids], list(topics.values())):
            notes.append(NO_SHARED_TOPIC_NOTE)
            continue
        if len(ids) < 2 or tuple(sorted(ids)) in seen_groups:
            notes.append("A suggested contradiction that did not name two real "
                         "clauses was dropped.")
            continue
        seen_groups.add(tuple(sorted(ids)))
        joined = "\n\n".join(texts[i] for i in ids)
        problem, a = _clean(c.problem, joined)
        title, b = _clean(c.title, joined)
        example, d = _clean(c.example, joined)
        recommendation, e = _clean(c.recommendation, joined)
        wording, f = _clean(c.suggested_wording, joined, drafting=True)
        limitations = [CHECK_NOTE]
        if a + b + d + e + f:
            limitations.append(checks.LEGAL_CLAIM_NOTE)
        findings.append(Finding(
            clause_id=f"contradiction-{n}", kind="contradiction", clause_ids=ids,
            clause_title=" / ".join(titles[i] for i in ids),
            risk_level=c.risk_level, original_clause=joined,
            headline=title or "These clauses set different rules for the same thing",
            problem=problem,
            risk_reason=problem or "These clauses contradict each other.",
            example=example,
            recommendation=recommendation or "Ask for one clear rule that replaces both clauses.",
            suggested_wording=wording or None,
            basis_type="contract_wording_only", evidence_status="unavailable",
            confidence="medium", limitations=limitations,
        ))

    key = _key(data, rows)
    checklist = checks.checklist_for(key)
    seen_items = set()
    for n, m in enumerate(reply.missing, start=1):
        item = m.item.strip()
        if item not in checklist or item in seen_items:
            continue
        seen_items.add(item)
        if checks.clearly_present(key, item, list(texts.values())):
            notes.append(f"'{item}' was reported missing but the agreement "
                         "mentions it; that finding was dropped.")
            continue
        red = (checks.is_payment_item(key, item)
               and not checks.has_money_terms(list(texts.values())))
        why, a = _clean(m.why_it_matters, all_text)
        sample, b = _clean(m.sample_clause, all_text, drafting=True)
        limitations = [MISSING_NOTE]
        if a + b:
            limitations.append(checks.LEGAL_CLAIM_NOTE)
        closest = checks.closest_reference(
            evidence, checks.missing_item_topic(key, item))
        findings.append(Finding(
            clause_id=f"missing-{n}", kind="missing", clause_ids=[],
            clause_title=f"Missing: {item}",
            risk_level="red" if red else "yellow", original_clause="",
            headline=f"Missing: {item}",
            problem=f"The agreement does not cover {item}.",
            risk_reason=why or f"The agreement does not say anything about {item}.",
            recommendation=f"Ask to add a clause on {item}. A sample clause is shown below.",
            suggested_wording=sample or None,
            basis_type="contract_wording_only", evidence_status="unavailable",
            confidence="medium", limitations=limitations,
            closest_reference=closest.section_id if closest is not None else None,
        ))
    return findings, notes


async def check_agreement(data, rows, findings, *, call, model):
    """
    `call(messages, schema, model, num_predict)` is the limiter-aware
    model call. Returns (findings, notes, model_calls, status).
    """
    ids = [row[0] for row in rows]
    if not ids:
        return [], [], 0, "skipped"
    messages = [
        {"role": "system", "content": PROMPT_FILE.read_text(encoding="utf-8")},
        {"role": "user", "content": json.dumps(_payload(data, rows, findings),
                                               ensure_ascii=False)},
    ]
    schema = reply_schema(ids, checks.checklist_for(_key(data, rows)))
    calls = 0
    for attempt in (1, 2):
        calls += 1
        try:
            raw = await call(messages, schema, model, NUM_PREDICT)
            reply = ModelAgreementReply.model_validate_json(raw or "")
        except (ValidationError, ValueError) as error:
            logger.warning("Agreement check reply invalid (%s).", type(error).__name__)
            continue
        except Exception as error:      # model unavailable, timeout, busy
            logger.warning("Agreement check failed (%s).", type(error).__name__)
            break
        found, notes = build_findings(reply, data, rows)
        return found, notes, calls, "done"
    return [], [CHECK_FAILED_NOTE], calls, "failed"
