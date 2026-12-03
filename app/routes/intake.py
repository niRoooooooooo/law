
import logging
from pathlib import Path

from fastapi import (
    APIRouter,
    Request,
    Form,
    File,
    UploadFile
)

from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool

from app.config import templates
from app.agents.intake import run_intake_agent
from app.services.document_parser import extract_document_text_and_pages
from app.services.ai_limits import LimiterBusy
from app.services.query_preparation import prepare_for_retrieval
from app.services.clause_recovery import recover_clauses
from app.services.clause_segmentation import segment_agreement
from app.services.evidence_retrieval import (
    retrieval_mode_from_env,
    retrieve_clause_evidence_safely,
)
from app.security import AI_BUSY_MESSAGE, AI_BUSY_RETRY_SECONDS
from app.services.analysis_view import (
    label_choices, role_needed, role_options_with_labels)


router = APIRouter()
logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 3 * 1024 * 1024
MAX_TEXT_LENGTH = 6000

VALID_TYPES = {
    "house_rent",
    "employment",
    "service"
}


def show_error(request, message):
    return templates.TemplateResponse(
        request=request,
        name="review.html",
        context={
            "error": message,
            "agreement_text": ""
        },
        status_code=400
    )


@router.post(
    "/intake/analyze",
    response_class=HTMLResponse
)
async def analyze_agreement(
    request: Request,
    agreement_type: str = Form("house_rent"),
    agreement_text: str = Form(""),
    document: UploadFile | None = File(None)
):
    # Receive pasted agreement text
    text = agreement_text.strip()
    pages = None   # per-page text for PDFs (page references)

    if agreement_type not in VALID_TYPES:
        return show_error(
            request,
            "Invalid agreement type."
        )

    # If a document is uploaded, extract its text
    if document is not None and document.filename:

        extension = Path(
            document.filename
        ).suffix.lower()

        if extension not in {".pdf", ".docx"}:
            await document.close()
            return show_error(
                request,
                "Only PDF and DOCX files are supported."
            )

        try:
            file_bytes = await document.read(
                MAX_FILE_SIZE + 1
            )
        finally:
            await document.close()

        if not file_bytes:
            return show_error(
                request,
                "The uploaded file is empty."
            )

        if len(file_bytes) > MAX_FILE_SIZE:
            return show_error(
                request,
                "Maximum file size is 3 MB."
            )

        try:
            text, pages = await run_in_threadpool(
                extract_document_text_and_pages,
                file_bytes,
                extension
            )

        except ValueError as error:
            return show_error(request, str(error))

    # Check agreement text
    if not text:
        return show_error(
            request,
            "Please paste or upload an agreement."
        )

    if len(text) > MAX_TEXT_LENGTH:
        return show_error(
            request,
            "AI analysis currently supports "
            "up to 6,000 characters."
        )

    # Execute our Intake Agent inside the shared inference slot
    # (released on success, error or cancellation)
    limiter = request.app.state.ai_inference_limiter

    try:
        async with limiter.slot():
            analysis = await run_intake_agent(
                text,
                agreement_type
            )

    except LimiterBusy:
        return templates.TemplateResponse(
            request=request,
            name="review.html",
            context={
                "error": AI_BUSY_MESSAGE,
                "agreement_text": ""
            },
            status_code=503,
            headers={
                "Retry-After": str(AI_BUSY_RETRY_SECONDS),
                "Cache-Control": "no-store"
            }
        )

    except Exception as error:
        # F2.1: type only. A traceback / ValidationError message can
        # contain the model's reply (party names, ID or account numbers)
        logger.error("Intake Agent failed (%s)", type(error).__name__)

        return templates.TemplateResponse(
            request=request,
            name="review.html",
            context={
                "error": (
                    "AI analysis failed. Check Ollama, "
                    "your model installation and "
                    "the FastAPI terminal."
                ),
                "agreement_text": ""
            },
            status_code=503
        )

    # Phase F2: deterministic clause recovery when Agent 1's extraction
    # is incomplete (no model call; never invents text). A failure here
    # keeps Agent 1's result exactly as it was.
    recovery = None
    try:
        segmentation = await run_in_threadpool(
            segment_agreement, text, pages
        )
        analysis, recovery = recover_clauses(analysis, text, segmentation)
    except Exception:
        # No document content in logs
        logger.error("Clause recovery failed; Agent 1 result kept.")

    # Pre-Agent 2: multilingual query preparation. Only Bangla / mixed
    # clauses with eligible sources trigger ONE batched local model call,
    # inside the shared inference slot (busy -> glossary terms only).
    # Never raises; Agent 1's results are unchanged.
    mode = retrieval_mode_from_env()
    prepared = await prepare_for_retrieval(
        analysis, text, mode=mode, limiter=limiter
    )

    # Phase 2R: legal evidence retrieval (search results only).
    # Runs after Agent 1 succeeded and outside the inference slot
    # (no Ollama call). Never raises: a failure leaves Agent 1's
    # results intact and shows a short notice instead.
    evidence = await run_in_threadpool(
        retrieve_clause_evidence_safely,
        analysis,
        text,
        mode=mode,
        prepared_queries=prepared
    )

    # Agent 2: keep Agent 1's result server-side so the user can start
    # the legal analysis without re-extracting the agreement
    intake_id = None
    store = getattr(request.app.state, "intake_store", None)
    role_choices, party_labels = [], []
    if store is not None and analysis.clauses:
        intake_id = store.put(analysis, text)
        if role_needed(analysis.user_role):
            role_choices = role_options_with_labels(
                analysis.agreement_type, analysis.parties, text)
            if any(not o["agreement_label"] for o in role_choices):
                party_labels = label_choices(text)

    # Return results to HTML
    return templates.TemplateResponse(
        request=request,
        name="intake_result.html",
        context={
            "analysis": analysis,
            "character_count": len(text),
            "evidence": evidence,
            "recovery": recovery,
            "intake_id": intake_id,
            "role_choices": role_choices,
            "party_labels": party_labels
        }
    )
