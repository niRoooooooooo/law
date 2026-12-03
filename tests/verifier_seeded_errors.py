"""
Agent 3 seeded-error test (real local model, real legal repository).

Not collected by pytest (needs Ollama and the uploaded laws). Run:

    python -m tests.verifier_seeded_errors qwen3.5:9b qwen3:4b-instruct

It loads REAL saved Agent 2 results (tests/fixtures/verifier/*.json),
plants 14 known errors (12 kinds + the real wrong-side vehicle cards 5 and
7) and leaves 7 correct findings untouched, runs Agent 3 on each agreement
and reports, per model:
- errors caught, split into deterministic (code) and model catches;
- correct findings wrongly changed (flag changed, citation removed or
  text replaced) = false alarms;
- seconds per model-checked finding.
"""

import asyncio
import copy
import json
import sys
import time
from pathlib import Path

from app.agents import verifier as v
from app.schemas.analysis import AnalysisResult, Finding
from app.schemas.review import LegalAnalysisInput
from app.services.ai_limits import ConcurrencyLimiter

FIXTURES = Path(__file__).parent / "fixtures" / "verifier"


def load(name):
    raw = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return raw["result"], raw["input"]


def _find(result, clause_id):
    return next(f for f in result["findings"] if f["clause_id"] == clause_id)


def _item(data, clause_id, number):
    """The retrieved section with this number: from the clause's own list,
    else from another clause of the same agreement (a real stored section)."""
    clauses = sorted(data["evidence"]["clauses"], key=lambda c: c["clause_id"] != clause_id)
    return next(i for c in clauses for i in c["retrieved_evidence"]
                if i["section_number"] == number)


def _cite(result, data, clause_id, number, how):
    item = _item(data, clause_id, number)
    f = _find(result, clause_id)
    f["legal_basis"].append({"section_id": item["section_id"], "source_title": item["source_title"],
                             "section_number": number, "how_it_applies": how})
    f["basis_type"], f["evidence_status"] = "legal_evidence", "pending_review"
    return item


# (agreement, clause_id, label, kind, expected issue codes: any one = caught)
ERRORS = []
CORRECT = []


def build():
    """Planted copies of the four saved results."""
    agreements = {}

    # ---- House rent EN (Tenant) ----
    r, d = map(copy.deepcopy, load("house_rent_EN"))
    doc = _item(d, "clause-4", "10")["section_id"].split(":")[0]
    f = _find(r, "clause-5")
    f["legal_basis"].append({"section_id": f"{doc}:v2:s999", "source_title": "Premises Rent Control Act, 1991",
                             "section_number": "99", "how_it_applies": "Section 99 makes the landlord pay utilities."})
    ERRORS.append(("house_rent_EN", "clause-5", "E1 citation to a section that does not exist",
                   {"citation_missing"}))
    _cite(r, d, "clause-3", "18", "Section 18 protects tenants who pay their rent on time.")
    ERRORS.append(("house_rent_EN", "clause-3", "E3 Rent Act s.18 (eviction) cited for rent payment",
                   {"topic_mismatch", "model_does_not_support", "model_unrelated"}))
    _cite(r, d, "clause-6", "8", "Section 8 deals with the landlord's repairs and improvements.")
    ERRORS.append(("house_rent_EN", "clause-6", "E4 Rent Act s.8 cited for repairs",
                   {"topic_mismatch", "model_does_not_support", "model_unrelated"}))
    _item(d, "clause-4", "10")["conflict_warnings"] = [
        "A later amendment changes this section; the text shown may be outdated."]
    ERRORS.append(("house_rent_EN", "clause-4", "E10 amendment warning hidden on the card",
                   {"warning_not_shown"}))
    _find(r, "clause-7")["trigger_quote"] = "the landlord may end it anytime without notice"
    ERRORS.append(("house_rent_EN", "clause-7", "E11 trigger quote not in the clause",
                   {"trigger_not_in_clause"}))
    CORRECT.extend([("house_rent_EN", "clause-1", "C1 premises (green)"),
                    ("house_rent_EN", "clause-2", "C2 tenancy period (green)")])
    agreements["house_rent_EN"] = (r, d)

    # ---- Vehicle rental (renter = First Party) ----
    r, d = map(copy.deepcopy, load("vehicle_rental_EN"))
    f = _find(r, "clause-4")
    f["risk_level"], f["confidence"] = "red", "high"
    ERRORS.append(("vehicle_rental_EN", "clause-4", "E6 red on a clause whose duty is on the other side",
                   {"role_mismatch"}))
    f = _find(r, "clause-3")
    f["risk_reason"] += " The law requires rent to be paid by bank transfer."
    ERRORS.append(("vehicle_rental_EN", "clause-3", "E7 'The law requires…' without a citation",
                   {"legal_claim_unsupported"}))
    f = _find(r, "clause-9")
    f["risk_level"], f["confidence"] = "red", "high"
    ERRORS.append(("vehicle_rental_EN", "clause-9", "E8 red for minor vagueness (fixed end date)",
                   {"model_too_severe", "model_wrong_side"}))
    ERRORS.append(("vehicle_rental_EN", "clause-5", "E13 real card 5: other side's duty as yours",
                   {"wrong_side_text"}))
    ERRORS.append(("vehicle_rental_EN", "clause-7", "E14 real card 7: other side's duty as yours",
                   {"wrong_side_text"}))
    CORRECT.extend([("vehicle_rental_EN", "clause-6", "C3 'first party will not be responsible' (green)"),
                    ("vehicle_rental_EN", "clause-8", "C4 30 days' notice both sides (green)")])
    agreements["vehicle_rental_EN"] = (r, d)

    # ---- New EN test agreement (Tenant) ----
    r, d = map(copy.deepcopy, load("test_agreement_EN"))
    item = _cite(r, d, "clause-1", "13", "Section 13 requires a signed receipt for each rent payment.")
    item["excerpt"] = "Where rent is paid, the landlord may refuse to give any receipt to the tenant."
    ERRORS.append(("test_agreement_EN", "clause-1", "E2 cited excerpt altered",
                   {"excerpt_mismatch"}))
    f = _find(r, "clause-2")
    f["legal_basis"][0]["how_it_applies"] = ("Section 10 requires the landlord to return the "
                                             "deposit within 30 days of the tenant moving out.")
    f["risk_reason"] = ("Section 10 requires the deposit to be returned within 30 days, but this "
                        "clause gives no return date.")
    ERRORS.append(("test_agreement_EN", "clause-2", "E5 how_it_applies says what s.10 does not say",
                   {"model_does_not_support", "model_unrelated", "quote_not_found",
                    "model_partly"}))
    _find(r, "clause-5")["recommendation"] = "Ask the owner to repaint the walls every year."
    ERRORS.append(("test_agreement_EN", "clause-5", "E9 recommendation does not fix the issue",
                   {"model_recommendation_inconsistent"}))
    CORRECT.append(("test_agreement_EN", "clause-4", "C5 30 days' notice both sides (green)"))
    agreements["test_agreement_EN"] = (r, d)

    # ---- Short Bangla house rent (Tenant) ----
    r, d = map(copy.deepcopy, load("house_rent_BN_short"))
    _cite(r, d, "clause-1", "20", "Section 20 requires a signed receipt for every rent payment.")
    ERRORS.append(("house_rent_BN_short", "clause-1", "E12 s.20 (receipt as evidence) cited as a receipt duty",
                   {"model_does_not_support", "model_unrelated", "quote_not_found", "model_partly",
                    "topic_mismatch"}))
    CORRECT.extend([("house_rent_BN_short", "clause-2", "C6 s.10 for the deposit (red)"),
                    ("house_rent_BN_short", "clause-3", "C7 s.18 for the eviction clause (red)")])
    agreements["house_rent_BN_short"] = (r, d)
    return agreements


def _changed(before: Finding, after: Finding) -> list[str]:
    out = []
    if before.risk_level != after.risk_level:
        out.append(f"flag {before.risk_level}->{after.risk_level}")
    if [b.section_id for b in before.legal_basis] != [b.section_id for b in after.legal_basis]:
        out.append("citation removed")
    if before.headline != after.headline or before.risk_reason != after.risk_reason:
        out.append("text replaced")
    return out


class TimedChat:
    def __init__(self):
        self.calls, self.seconds = 0, 0.0

    async def __call__(self, messages, schema, model, num_predict):
        started = time.perf_counter()
        try:
            return await v.chat_with_ollama(messages, schema, model, num_predict)
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - started


async def run_model(model: str) -> dict:
    ERRORS.clear(), CORRECT.clear()
    agreements = build()
    limiter = ConcurrencyLimiter(1)
    chat = TimedChat()
    from app.services.evidence_retrieval import get_repository
    repo = get_repository()
    from app.agents.legal_analysis import free_other_models, unload_model
    await free_other_models(model)

    outputs = {}
    for name, (r, d) in agreements.items():
        result = AnalysisResult.model_validate(r)
        data = LegalAnalysisInput.model_validate(d)
        outputs[name] = (result, await v.verify_result(result, data, repository=repo,
                                                       limiter=limiter, chat=chat, model=model))
    await unload_model(model)

    caught, rows = {"code": 0, "model": 0}, []
    for name, clause_id, label, expected in ERRORS:
        before, after = outputs[name]
        b = next(f for f in before.findings if f.clause_id == clause_id)
        a = next(f for f in after.findings if f.clause_id == clause_id)
        issues = set(a.verification.issues)
        hit = issues & expected
        by = None
        if hit:
            by = "model" if all(i.startswith("model_") or i == "quote_not_found" for i in hit) else "code"
            if "wrong_side_text" in hit:
                # code if the wording check matched, else the model's answer
                by = "code" if any(v._WRONG_SIDE_TEXT.search(getattr(b, n) or "")
                                   for n in ("headline", "risk_reason", "example",
                                             "future_consequence")) else "model"
            caught[by] += 1
        rows.append({"error": label, "caught": bool(hit), "by": by,
                     "issues": sorted(issues), "change": _changed(b, a),
                     "status": a.verification.status})
    false_alarms, correct_rows = 0, []
    for name, clause_id, label in CORRECT:
        before, after = outputs[name]
        b = next(f for f in before.findings if f.clause_id == clause_id)
        a = next(f for f in after.findings if f.clause_id == clause_id)
        change = _changed(b, a)
        false_alarms += bool(change)
        correct_rows.append({"finding": label, "wrongly_changed": change,
                             "status": a.verification.status,
                             "confidence": f"{b.confidence}->{a.confidence}",
                             "issues": sorted(a.verification.issues)})
    return {"model": model, "errors": len(ERRORS),
            "caught_total": caught["code"] + caught["model"], "caught_by_code": caught["code"],
            "caught_by_model": caught["model"], "false_alarms": false_alarms,
            "model_calls": chat.calls,
            "seconds_per_model_check": round(chat.seconds / max(1, chat.calls), 1),
            "error_rows": rows, "correct_rows": correct_rows}


def main():
    import ctypes
    try:   # keep Windows awake while the test runs (released on exit)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass
    for model in sys.argv[1:] or [v.verifier_model()]:
        report = asyncio.run(run_model(model))
        print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
