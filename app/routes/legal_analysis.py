"""
Agreement analysis routes (the simplified flow).

POST /analysis/start                   upload a PDF / DOCX -> ONE background
                                       job (Agent 1 -> retrieval -> role
                                       question -> Agent 2 -> Agent 3). AI
                                       path: same access, rate and
                                       concurrency rules as before.
POST /legal-analysis/jobs              same job for an intake already
                                       extracted by /intake/analyze (that
                                       page is kept for direct access only)
POST /legal-analysis/jobs/{id}/role    the answer to the one role question
GET  /legal-analysis/jobs/{id}         JSON status (friendly progress text)
GET  /legal-analysis/jobs/{id}/view    progress / role question / results

No analysis logic lives here: app.services.analysis_flow runs the job,
app.services.analysis_view maps the result onto the results page.
"""

import re
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from app.config import templates
from app.services import analysis_flow
from app.services.analysis_flow import FlowInput, run_pipeline
from app.services.analysis_jobs import JobBusy
from app.services.analysis_view import FLAG_META, build_results_context


router = APIRouter()

_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_FILE_SIZE = 3 * 1024 * 1024
MAX_TEXT_LENGTH = 6000
VALID_TYPES = {"house_rent", "employment", "service"}
BUSY_MESSAGE = "Another analysis is running. Please try again in a few minutes."


def _job_or_404(request: Request, job_id: str):
    job = request.app.state.analysis_jobs.get(job_id) if _ID.match(job_id) else None
    if job is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return job


def _upload_error(request: Request, message: str, status_code: int = 400):
    return templates.TemplateResponse(
        request=request, name="review.html",
        context={"error": message}, status_code=status_code)


def _started(request: Request, job):
    view_url = f"/legal-analysis/jobs/{job.job_id}/view"
    if "application/json" in request.headers.get("accept", ""):
        return JSONResponse({
            "job_id": job.job_id,
            "status_url": f"/legal-analysis/jobs/{job.job_id}",
            "view_url": view_url,
        }, status_code=202)
    return RedirectResponse(view_url, status_code=303)


def _start(request: Request, key: str, flow: FlowInput):
    state = request.app.state
    limiter = state.ai_inference_limiter

    async def runner(job, item):
        await run_pipeline(job, item, limiter=limiter)

    return state.analysis_jobs.start_flow(key, flow, runner)


@router.post("/analysis/start")
async def start_analysis(request: Request,
                         agreement_type: str = Form("house_rent"),
                         document: UploadFile | None = File(None),
                         agreement_text: str = Form("")):
    """Upload -> one background job -> progress page."""
    from app.services.document_parser import extract_document_text_and_pages

    if agreement_type not in VALID_TYPES:
        return _upload_error(request, "Invalid agreement type.")
    # Text is accepted for tests and internal use only (no paste box in the UI)
    text, pages = agreement_text.strip(), None
    if document is not None and document.filename:
        extension = Path(document.filename).suffix.lower()
        if extension not in {".pdf", ".docx"}:
            await document.close()
            return _upload_error(request, "Only PDF and DOCX files are supported.")
        try:
            file_bytes = await document.read(MAX_FILE_SIZE + 1)
        finally:
            await document.close()
        if not file_bytes:
            return _upload_error(request, "The uploaded file is empty.")
        if len(file_bytes) > MAX_FILE_SIZE:
            return _upload_error(request, "Maximum file size is 3 MB.")
        try:
            text, pages = await run_in_threadpool(
                extract_document_text_and_pages, file_bytes, extension)
        except ValueError as error:
            return _upload_error(request, str(error))
    if not text:
        return _upload_error(request, "Please choose a PDF or DOCX agreement to upload.")
    if len(text) > MAX_TEXT_LENGTH:
        return _upload_error(request, "Analysis currently supports agreements of up to "
                                      "6,000 characters.")
    try:
        job = _start(request, uuid.uuid4().hex,
                     FlowInput(agreement_text=text, agreement_type=agreement_type, pages=pages))
    except JobBusy:
        return _upload_error(request, BUSY_MESSAGE, status_code=503)
    return _started(request, job)


@router.post("/legal-analysis/jobs")
async def start_legal_analysis(request: Request, intake_id: str = Form(...)):
    """The same job for an intake already extracted on the (unlinked)
    intake page: it continues at the role question."""
    state = request.app.state
    stored = state.intake_store.get(intake_id) if _ID.match(intake_id) else None
    if stored is None:
        raise HTTPException(
            status_code=404,
            detail="These extraction results have expired. Please upload the "
                   "agreement again.")
    try:
        job = _start(request, intake_id, FlowInput(
            agreement_text=stored.agreement_text,
            agreement_type=stored.intake.agreement_type, intake=stored.intake))
    except JobBusy:
        raise HTTPException(status_code=503, detail=BUSY_MESSAGE)
    return _started(request, job)


@router.post("/legal-analysis/jobs/{job_id}/role")
async def answer_role(request: Request, job_id: str, choice: str = Form(...)):
    """The one role question: which side the user is on."""
    job = _job_or_404(request, job_id)
    view_url = f"/legal-analysis/jobs/{job.job_id}/view"
    if job.status != "needs_role" or job.role_event is None:
        return RedirectResponse(view_url, status_code=303)
    if analysis_flow.apply_choice(job.role_options or [], choice) is None:
        raise HTTPException(status_code=400, detail="Please choose one of the options.")
    job.role_choice = choice
    job.status = "running"
    job.role_event.set()
    if "application/json" in request.headers.get("accept", ""):
        return JSONResponse({"status": "running"}, status_code=202)
    return RedirectResponse(view_url, status_code=303)


@router.get("/legal-analysis/jobs/{job_id}")
def legal_analysis_status(request: Request, job_id: str):
    job = _job_or_404(request, job_id)
    return JSONResponse(job.public(), headers={"Cache-Control": "no-store"})


def _local_debug(request: Request) -> bool:
    """?debug=1 shows the internal check details, from this computer only."""
    from app.security import is_direct_local_request, scope_headers

    client = request.client.host if request.client else None
    return (request.query_params.get("debug") == "1"
            and is_direct_local_request(client, scope_headers(request.scope)))


@router.get("/legal-analysis/jobs/{job_id}/view", response_class=HTMLResponse)
def legal_analysis_view(request: Request, job_id: str):
    job = _job_or_404(request, job_id)

    if job.status == "done" and job.result is not None:
        context = build_results_context(job.result, job.analysis_input,
                                        intake=getattr(job, "intake", None),
                                        debug=_local_debug(request))
    else:
        progress = analysis_flow.progress_view(job)
        context = {
            "job": {"job_id": job.job_id, "status": job.status, "phase": job.phase,
                    "done": job.done, "total": job.total, "error": job.error,
                    "progress_text": progress["text"], "percent": progress["percent"],
                    "role_question": analysis_flow.ROLE_QUESTION,
                    "role_options": (job.role_options if job.status == "needs_role" else None),
                    "role_url": f"/legal-analysis/jobs/{job.job_id}/role",
                    "status_url": f"/legal-analysis/jobs/{job.job_id}"},
            "flag_meta": FLAG_META,
        }

    return templates.TemplateResponse(
        request=request,
        name="legal_analysis/results.html",
        context=context,
        headers={"Cache-Control": "no-store"},
    )
