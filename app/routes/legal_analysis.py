"""
Agent 2 (Legal Analysis) routes.

POST /legal-analysis/jobs              start an analysis for a stored intake
                                       (AI path: same access, rate and
                                       concurrency rules as /intake/analyze)
GET  /legal-analysis/jobs/{job_id}      JSON status: queued / running
                                       (done / total) / done / failed + result
GET  /legal-analysis/jobs/{job_id}/view results page (progress while running)

No analysis logic lives here: app.services.analysis_jobs runs the job,
app.agents.legal_analysis analyses, app.services.analysis_view maps the
result onto the existing results-page fields. The fictional preview data
that this page used to show is now tests/fixtures/agent2_preview_mock.py.
"""

import re

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from app.config import templates
from app.services.analysis_jobs import JobBusy, run_agent2
from app.services import party_roles
from app.services.analysis_view import (
    FLAG_META, build_results_context, label_choices, resolve_role, role_needed)


router = APIRouter()

_ID = re.compile(r"^[0-9a-f]{32}$")


def _job_or_404(request: Request, job_id: str):
    job = request.app.state.analysis_jobs.get(job_id) if _ID.match(job_id) else None
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return job


@router.post("/legal-analysis/jobs")
async def start_legal_analysis(request: Request, intake_id: str = Form(...),
                               user_role: str | None = Form(None),
                               party_label: str | None = Form(None)):
    state = request.app.state
    stored = state.intake_store.get(intake_id) if _ID.match(intake_id) else None
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail="These extraction results have expired. Please analyse "
                   "the agreement again.")

    # Agent 1 could not tell the user's role: the user must choose it
    intake = stored.intake
    role, choice = None, None
    if role_needed(intake.user_role):
        role = resolve_role(user_role, intake.agreement_type, intake.parties)
        if role is None:
            raise HTTPException(
                status_code=400,
                detail="Please choose your role in the agreement before "
                       "starting the analysis.")
        choice = user_role
    else:
        known = intake.user_role.strip().lower().replace(" ", "_")
        choice = known if known in party_roles.ROLE_WORDS else None

    # How the agreement itself labels the user (asked when not found)
    note, context = None, None
    if choice:
        allowed = label_choices(stored.agreement_text)
        chosen = party_label if party_label in allowed else None
        context = party_roles.role_context(
            choice, intake.agreement_type, intake.parties, stored.agreement_text,
            chosen_label=chosen)
        if not context["label"] and role is not None:
            raise HTTPException(
                status_code=400,
                detail="Please choose what you are called in this agreement "
                       "(for example First Party or Second Party).")
        note = party_roles.role_note(context)

    limiter = state.ai_inference_limiter

    async def runner(job, item):
        await run_agent2(job, item, limiter=limiter)

    try:
        job = state.analysis_jobs.start(intake_id, stored, runner, user_role=role,
                                        role_note=note, role_context=context)
    except JobBusy:
        raise HTTPException(
            status_code=503,
            detail="Another analysis is running. Please try again in a few minutes.")

    view_url = f"/legal-analysis/jobs/{job.job_id}/view"
    if "application/json" in request.headers.get("accept", ""):
        return JSONResponse({
            "job_id": job.job_id,
            "status_url": f"/legal-analysis/jobs/{job.job_id}",
            "view_url": view_url,
        }, status_code=202)
    return RedirectResponse(view_url, status_code=303)


@router.get("/legal-analysis/jobs/{job_id}")
def legal_analysis_status(request: Request, job_id: str):
    job = _job_or_404(request, job_id)
    return JSONResponse(job.public(), headers={"Cache-Control": "no-store"})


@router.get("/legal-analysis/jobs/{job_id}/view", response_class=HTMLResponse)
def legal_analysis_view(request: Request, job_id: str):
    job = _job_or_404(request, job_id)

    if job.status == "done" and job.result is not None:
        context = build_results_context(job.result, job.analysis_input)
    else:
        context = {
            "job": {"job_id": job.job_id, "status": job.status, "phase": job.phase,
                    "done": job.done,
                    "total": job.total, "error": job.error,
                    "status_url": f"/legal-analysis/jobs/{job.job_id}"},
            "flag_meta": FLAG_META,
        }

    return templates.TemplateResponse(
        request=request,
        name="legal_analysis/results.html",
        context=context,
        headers={"Cache-Control": "no-store"},
    )
