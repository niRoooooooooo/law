"""
The simplified user flow: ONE background job per uploaded agreement.

    upload -> Agent 1 (+ clause recovery)          "Reading your agreement…"
           -> query preparation + retrieval
           -> ONE role question (pause, needs_role) "Which side are you…?"
           -> Agent 2                               "Checking each clause… (X of N)"
           -> Agent 3 (silent)                      "Finishing up…"
           -> results (flags first)

Agent 1's prompt / model / logic, retrieval, Agent 2 and Agent 3 are the
existing modules, called unchanged. The role question is the only role
input anywhere: one choice sets both the user's role and how the
agreement labels both sides (role note + role context for Agents 2 and 3).
Model calls and seconds per agent are logged and saved with the result
(never shown to users).
"""

import asyncio
import logging
import time
from dataclasses import dataclass

from fastapi.concurrency import run_in_threadpool

from app.services import party_roles


logger = logging.getLogger(__name__)
# One line per job (timings, internal-check summary; never agreement text),
# written through uvicorn's logger so it appears in the server log
job_log = logging.getLogger("uvicorn.error")

ROLE_WAIT_SECONDS = 2 * 60 * 60            # same TTL as the job store
NOT_A_PARTY = "none"
NOT_A_PARTY_TEXT = "I'm not either party (just checking)"
NOT_A_PARTY_ROLE = "Not a party (just checking)"
NOT_A_PARTY_NOTE = (
    "The user is not a party to this agreement and is only checking it. "
    "Judge each clause from the side of the weaker party (usually the tenant, "
    "worker, renter or client)."
)
EXPIRED_MESSAGE = ("This analysis waited too long for your answer and has expired. "
                   "Please upload the agreement again.")

# Progress text (friendly; never mentions the internal check)
READING = "Reading your agreement…"
CHECKING = "Checking each clause…"
FINISHING = "Finishing up…"
ROLE_QUESTION = "Which side are you in this agreement?"


class RoleExpired(Exception):
    """Nobody answered the role question in time."""


@dataclass
class FlowInput:
    """What one job works on: an uploaded agreement, or a stored intake."""
    agreement_text: str
    agreement_type: str = "house_rent"
    pages: list | None = None
    intake: object = None          # IntakeResult when Agent 1 already ran


# ------------------------------------------
# The one role question
# ------------------------------------------

POSITION_FALLBACK = ("First Party", "Second Party", "Third Party", "Fourth Party")


def role_options(parties: list[str], text: str) -> list[dict]:
    """
    One option per party: "<agreement's own label> — <short name>". The
    label is the one the agreement uses next to the name (party_roles);
    when none is found (or two parties would share one), "First Party" /
    "Second Party" … by Agent 1's order. Plus "not either party".
    """
    names = [party_roles.short_party_name(p) for p in parties]
    labels = []
    for i, party in enumerate(parties):
        others = [p for j, p in enumerate(parties) if j != i]
        labels.append(party_roles.label_for_party(party, others, text))
    if any(not label for label in labels) or len(set(labels)) != len(labels):
        # Keep found labels only when every party has its own
        labels = [POSITION_FALLBACK[i] if i < len(POSITION_FALLBACK) else f"Party {i + 1}"
                  for i in range(len(parties))]
    options = []
    for i, (name, label) in enumerate(zip(names, labels)):
        options.append({"value": f"party-{i}", "text": f"{label} — {name}" if name else label,
                        "name": name, "label": label})
    options.append({"value": NOT_A_PARTY, "text": NOT_A_PARTY_TEXT, "name": None, "label": None})
    return options


def apply_choice(options: list[dict], value: str) -> dict | None:
    """user_role / note / context for a chosen option; None if invalid."""
    chosen = next((o for o in options if o["value"] == value), None)
    if chosen is None:
        return None
    if chosen["value"] == NOT_A_PARTY:
        return {"user_role": NOT_A_PARTY_ROLE, "note": NOT_A_PARTY_NOTE, "context": None}
    others = [o for o in options if o["value"] not in (value, NOT_A_PARTY)]
    other = others[0] if others else {"name": None, "label": None}
    context = {"name": chosen["name"], "label": chosen["label"],
               "other_name": other["name"], "other_label": other["label"]}
    return {"user_role": chosen["text"], "note": party_roles.role_note(context),
            "context": context}


# ------------------------------------------
# The job
# ------------------------------------------

async def _acquire(limiter, seconds: float = 900.0):
    """Background work waits its turn for the shared inference slot."""
    from app.services.ai_limits import LimiterBusy

    if limiter is None:
        return
    deadline = time.monotonic() + seconds
    while not limiter.try_acquire():
        if time.monotonic() > deadline:
            raise LimiterBusy(limiter.name)
        await asyncio.sleep(0.5)


async def run_pipeline(job, flow: FlowInput, *, limiter=None, repository=None,
                       chat=None, verifier_chat=None,
                       role_wait_seconds: float = ROLE_WAIT_SECONDS) -> None:
    """Agent 1 -> retrieval -> role question -> Agent 2 -> Agent 3."""
    from app.agents import legal_analysis, verifier
    from app.agents.intake import run_intake_agent
    from app.services.clause_recovery import recover_clauses
    from app.services.clause_segmentation import segment_agreement
    from app.services.review_pipeline import prepare_legal_analysis_input

    timings = {}
    started = time.perf_counter()
    job.status, job.phase, job.done, job.total = "running", "reading", 0, 0
    text = flow.agreement_text

    # ---- Agent 1 (unchanged), inside the shared inference slot ----
    intake = flow.intake
    if intake is None:
        t = time.perf_counter()
        await _acquire(limiter)
        try:
            intake = await run_intake_agent(text, flow.agreement_type)
        finally:
            if limiter is not None:
                limiter.release()
        timings["agent1"] = {"calls": 1, "seconds": round(time.perf_counter() - t, 1)}
        try:
            segmentation = await run_in_threadpool(segment_agreement, text, flow.pages)
            intake, _ = recover_clauses(intake, text, segmentation)
        except Exception:
            logger.error("Clause recovery failed; Agent 1 result kept.")
    else:
        timings["agent1"] = {"calls": 0, "seconds": 0.0}
    if not intake.clauses:
        raise ValueError("no clauses")
    job.intake = intake

    # ---- query preparation + retrieval (Agent 2's evidence) ----
    t = time.perf_counter()
    data = await prepare_legal_analysis_input(
        intake, text, mode=legal_analysis.agent2_evidence_mode(),
        limiter=limiter, repository=repository)
    timings["retrieval"] = {"seconds": round(time.perf_counter() - t, 1)}

    # ---- the one role question ----
    options = role_options(intake.parties, text)
    if len(intake.parties) >= 2:
        job.role_options = options
        job.role_event = asyncio.Event()
        job.status, job.phase = "needs_role", "role"
        try:
            await asyncio.wait_for(job.role_event.wait(), timeout=role_wait_seconds)
        except asyncio.TimeoutError:
            raise RoleExpired()
        choice = apply_choice(options, job.role_choice)
    elif len(intake.parties) == 1:
        choice = apply_choice(options, "party-0")
    else:
        choice = apply_choice(options, NOT_A_PARTY)
    job.status = "running"
    job.user_role, job.role_note, job.role_context = (
        choice["user_role"], choice["note"], choice["context"])
    data = data.model_copy(update={
        "user_role": choice["user_role"],
        "user_role_note": choice["note"],
        "user_role_context": choice["context"],
        "missing_information": [m for m in data.missing_information
                                if m.kind != "user_role"],
    })
    job.analysis_input = data

    # ---- Agent 2 ----
    job.phase, job.done, job.total = "checking", 0, len(data.clauses)

    def progress(done, total):
        job.done, job.total = done, total

    t = time.perf_counter()
    result = await legal_analysis.analyse_agreement(
        data, limiter=limiter, chat=chat, progress=progress)
    timings["agent2"] = {"calls": result.model_calls,
                         "seconds": round(time.perf_counter() - t, 1)}

    # ---- Agent 3 (silent) ----
    if verifier.verifier_enabled():
        job.phase, job.done, job.total = "finishing", 0, len(result.findings)
        result = await verifier.verify_result(
            result, data, repository=repository, limiter=limiter,
            chat=verifier_chat, progress=progress)
        timings["agent3"] = {"calls": result.verifier_calls,
                             "seconds": result.verifier_seconds}
        # Server log only (users never see the internal check)
        job_log.info("Job %s verification (%s): %s", job.job_id[:8],
                    result.verification_status, result.verification_summary)
    timings["total_seconds"] = round(time.perf_counter() - started, 1)
    result = result.model_copy(update={"timings": timings})
    job_log.info("Job %s timings: %s", job.job_id[:8], timings)
    job.result = result


# ------------------------------------------
# Progress shown to the user
# ------------------------------------------

def progress_view(job) -> dict:
    """One bar for the whole job, friendly text only."""
    if job.status == "needs_role":
        return {"text": ROLE_QUESTION, "percent": 25}
    if job.status == "queued":
        return {"text": "Starting…", "percent": 2}
    phase = getattr(job, "phase", "reading")
    if phase == "reading":
        return {"text": READING, "percent": 10}
    if phase == "checking":
        share = (job.done / job.total) if job.total else 0
        return {"text": f"{CHECKING} ({job.done} of {job.total or '…'})",
                "percent": round(30 + 60 * share)}
    if phase == "finishing":
        return {"text": FINISHING, "percent": 95}
    return {"text": READING, "percent": 10}
