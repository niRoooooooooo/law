"""
Drafting Agent routes ("Create agreement").

Pages
    GET  /create-agreement                       step 1: choose the type
    GET  /create-agreement/new/{type}            step 2: guided form (defaults)
    GET  /create-agreement/drafts/{id}/edit      step 2 again ("Back to form")
    GET  /create-agreement/drafts/{id}           step 3: preview
    GET  /create-agreement/drafts/{id}/agreement.pdf   step 4: download

JSON API (Content-Type: application/json required: a cross-site form
cannot send it, which guards these state-changing calls)
    POST /create-agreement/api/drafts                    create from form
    PUT  /create-agreement/api/drafts/{id}/form          update the form
    POST /create-agreement/api/drafts/{id}/conditions    edit / remove /
                                                         include / move / add
    POST /create-agreement/api/drafts/{id}/improve       "Improve wording"
    POST /create-agreement/api/drafts/{id}/delete        delete the draft

Not connected to the review flow (Agents 1-3) in this phase.
"""

import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import ValidationError

from app.config import templates
from app.drafting import builder, improve
from app.drafting.catalog import TYPES, get_type
from app.drafting.document import (
    MAX_CONDITION_CHARS,
    clean_condition_text,
    is_custom_id,
    new_custom_id,
    plain,
    to_html,
)
from app.drafting.forms import CONDITIONS, EMPLOYER, PARTY, SECTIONS, F, Group, get_value
from app.drafting.forms import employer_fields, party_fields
from app.drafting.pdf import FONT_DIR, STAMP_SPACE_PT, paginate, render_pdf
from app.drafting.schemas import error_map
from app.drafting.storage import DraftStore
from app.security import ai_access_allowed, scope_headers
from app.services.ai_limits import LimiterBusy, RateLimiter, client_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/create-agreement")

store = DraftStore()

MAX_BODY_BYTES = 256 * 1024
MAX_CUSTOM_CONDITIONS = 30

# "Improve wording" calls per client (separate from the review-analysis
# quota, so improving a clause never uses up a user's analyses). The model
# itself still runs through the SHARED inference limiter.
IMPROVE_RATE_LIMIT = 10
IMPROVE_RATE_WINDOW_SECONDS = 600
_improve_rate = RateLimiter(IMPROVE_RATE_LIMIT, IMPROVE_RATE_WINDOW_SECONDS)

PRIVATE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex",
}

NOTICE = ("Draft prepared from a template. Read it carefully and consider legal "
          "advice before signing.")

FONT_FILES = {"LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"}

templates.env.filters.setdefault("draft_html", to_html)
templates.env.filters.setdefault("draft_plain", plain)


# ------------------------------------------
# Helpers
# ------------------------------------------

def _page(request: Request, name: str, context: dict, status_code: int = 200):
    return templates.TemplateResponse(request=request, name=name, context=context,
                                      status_code=status_code, headers=PRIVATE_HEADERS)


def _not_found(request: Request, message: str = "This draft was not found. It may "
               "have been deleted or have expired."):
    return _page(request, "drafting/missing.html", {"message": message}, 404)


def _json_error(message: str, status: int, **extra) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message, **extra}, status_code=status,
                        headers={"Cache-Control": "no-store"})


async def _json_body(request: Request) -> dict:
    content_type = request.headers.get("content-type", "")
    if not content_type.split(";")[0].strip().lower() == "application/json":
        raise HTTPException(status_code=415, detail="JSON required.")
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Request too large.")
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid JSON.") from None
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON.")
    return data


def _load(draft_id: str) -> tuple[dict, object] | None:
    draft = store.get(draft_id)
    if draft is None or draft.get("type") not in TYPES:
        return None
    try:
        form = builder.validate_form(draft["type"], draft["form"])
    except ValidationError:
        return None
    return draft, form


def _document(draft: dict, form) -> dict:
    return builder.assemble(draft["type"], form, draft["conditions"])


# ------------------------------------------
# Pages
# ------------------------------------------

@router.get("", response_class=HTMLResponse)
def choose_type(request: Request):
    return _page(request, "drafting/choose.html", {
        "types": list(TYPES.values()),
        "deleted": request.query_params.get("deleted") == "1",
    })


def _form_page(request: Request, agreement_type: str, data: dict | None,
               draft_id: str | None, include: dict):
    info = TYPES[agreement_type]
    return _page(request, "drafting/form.html", {
        "info": info,
        "sections": SECTIONS[agreement_type],
        "data": data,
        "draft_id": draft_id,
        "include": include,
        "F": F, "Group": Group, "PARTY": PARTY, "EMPLOYER": EMPLOYER,
        "CONDITIONS": CONDITIONS,
        "party_fields": party_fields, "employer_fields": employer_fields,
        "get_value": get_value,
    })


@router.get("/new/{agreement_type}", response_class=HTMLResponse)
def new_form(request: Request, agreement_type: str):
    if get_type(agreement_type) is None:
        return _not_found(request, "Unknown agreement type.")
    return _form_page(request, agreement_type, None, None, {})


@router.get("/drafts/{draft_id}/edit", response_class=HTMLResponse)
def edit_form(request: Request, draft_id: str):
    loaded = _load(draft_id)
    if loaded is None:
        return _not_found(request)
    draft, _ = loaded
    include = {c["id"]: c.get("enabled", True)
               for c in draft["conditions"] if c.get("optional")}
    return _form_page(request, draft["type"], draft["form"], draft_id, include)


@router.get("/drafts/{draft_id}", response_class=HTMLResponse)
def preview(request: Request, draft_id: str):
    loaded = _load(draft_id)
    if loaded is None:
        return _not_found(request)
    draft, form = loaded
    document = _document(draft, form)
    pages = paginate(document)
    return _page(request, "drafting/preview.html", {
        "draft": draft,
        "info": TYPES[draft["type"]],
        "document": document,
        "pages": pages,
        "notice": NOTICE,
        "stamp_space_pt": STAMP_SPACE_PT,
        "max_condition_chars": MAX_CONDITION_CHARS,
    })


@router.get("/drafts/{draft_id}/agreement.pdf")
def download_pdf(request: Request, draft_id: str):
    loaded = _load(draft_id)
    if loaded is None:
        return _not_found(request)
    draft, form = loaded
    pdf, _, _ = render_pdf(_document(draft, form))
    filename = TYPES[draft["type"]].filename
    return Response(pdf, media_type="application/pdf", headers={
        **PRIVATE_HEADERS,
        "Content-Disposition": f'attachment; filename="{filename}"',
    })


@router.get("/fonts/{name}")
def font(name: str):
    # Same font as the PDF, so the preview wraps lines the same way
    if name not in FONT_FILES:
        raise HTTPException(status_code=404)
    return FileResponse(FONT_DIR / name, media_type="font/ttf",
                        headers={"Cache-Control": "public, max-age=604800"})


# ------------------------------------------
# API: form
# ------------------------------------------

def _validated(agreement_type: str, form_data):
    if not isinstance(form_data, dict):
        return None, _json_error("Invalid form.", 400)
    try:
        return builder.validate_form(agreement_type, form_data), None
    except ValidationError as exc:
        errors = error_map(exc)
        return None, _json_error("Please correct the highlighted fields.", 422, errors=errors)


@router.post("/api/drafts")
async def create_draft(request: Request):
    data = await _json_body(request)
    agreement_type = data.get("type")
    if get_type(agreement_type) is None:
        return _json_error("Unknown agreement type.", 400)
    form, error = _validated(agreement_type, data.get("form"))
    if error:
        return error
    conditions = builder.fresh_conditions(agreement_type, form, None)
    draft = store.create(agreement_type, form.model_dump(mode="json"), conditions)
    return {"ok": True, "id": draft["id"], "next": f"/create-agreement/drafts/{draft['id']}"}


@router.put("/api/drafts/{draft_id}/form")
async def update_form(request: Request, draft_id: str):
    data = await _json_body(request)
    draft = store.get(draft_id)
    if draft is None:
        return _json_error("This draft was not found. It may have expired.", 404)
    form, error = _validated(draft["type"], data.get("form"))
    if error:
        return error
    draft["form"] = form.model_dump(mode="json")
    draft["conditions"] = builder.fresh_conditions(draft["type"], form, draft["conditions"])
    store.save(draft)
    return {"ok": True, "id": draft_id, "next": f"/create-agreement/drafts/{draft_id}"}


# ------------------------------------------
# API: conditions
# ------------------------------------------

def _groups(draft: dict, form) -> list[str]:
    return [b["group"] for b in _document(draft, form)["blocks"] if b["kind"] == "group_end"]


def _apply_condition_op(draft: dict, form, data: dict) -> str | None:
    """Apply one change. Returns an error message or None."""
    conditions: list[dict] = draft["conditions"]
    op = data.get("op")
    cid = data.get("id")
    index = next((i for i, c in enumerate(conditions) if c["id"] == cid), None)

    if op == "add":
        group = data.get("group")
        if group not in _groups(draft, form):
            return "Unknown condition group."
        if sum(1 for c in conditions if c.get("custom")) >= MAX_CUSTOM_CONDITIONS:
            return f"At most {MAX_CUSTOM_CONDITIONS} added conditions."
        text = clean_condition_text(str(data.get("text", "")))
        if not text:
            return "Write the condition first."
        item = {"id": new_custom_id(), "group": group, "text": text, "optional": False,
                "enabled": True, "custom": True, "edited": True}
        positions = [i for i, c in enumerate(conditions) if c["group"] == group]
        after = next((i for i, c in enumerate(conditions) if c["id"] == data.get("after")), None)
        position = (after + 1 if after is not None
                    else (positions[-1] + 1 if positions else len(conditions)))
        conditions.insert(position, item)
        return None

    if index is None:
        return "Unknown condition."
    item = conditions[index]

    if op == "edit":
        text = clean_condition_text(str(data.get("text", "")))
        if not text:
            return "A condition cannot be empty. Use Remove instead."
        item["text"] = text
        item["edited"] = True
    elif op == "reset":
        if item.get("custom"):
            return "Added conditions have no template text."
        item["edited"] = False
        draft["conditions"] = builder.fresh_conditions(draft["type"], form, conditions)
    elif op in ("remove", "include"):
        enabled = op == "include"
        if item.get("custom") and not enabled:
            conditions.pop(index)
        else:
            item["enabled"] = enabled
            if item.get("optional"):
                draft["form"].setdefault("include", {})[item["id"]] = enabled
    elif op == "move":
        step = -1 if data.get("direction") == "up" else 1
        same = [i for i, c in enumerate(conditions) if c["group"] == item["group"]]
        at = same.index(index)
        if 0 <= at + step < len(same):
            other = same[at + step]
            conditions[index], conditions[other] = conditions[other], conditions[index]
    else:
        return "Unknown change."
    return None


@router.post("/api/drafts/{draft_id}/conditions")
async def change_condition(request: Request, draft_id: str):
    data = await _json_body(request)
    loaded = _load(draft_id)
    if loaded is None:
        return _json_error("This draft was not found. It may have expired.", 404)
    draft, form = loaded
    error = _apply_condition_op(draft, form, data)
    if error:
        return _json_error(error, 400)
    store.save(draft)
    return {"ok": True}


# ------------------------------------------
# API: improve wording (custom conditions only)
# ------------------------------------------

@router.post("/api/drafts/{draft_id}/improve")
async def improve_condition(request: Request, draft_id: str):
    data = await _json_body(request)
    draft = store.get(draft_id)
    if draft is None:
        return _json_error("This draft was not found. It may have expired.", 404)
    cid = data.get("id")
    item = next((c for c in draft["conditions"] if c["id"] == cid), None)
    if item is None or not item.get("custom") or not is_custom_id(cid):
        return _json_error("Improve wording is only available for conditions you added.", 400)

    settings = request.app.state.security_settings
    headers = scope_headers(request.scope)
    host = request.client.host if request.client else None
    if not ai_access_allowed(host, headers, settings, request.app.state.admin_sessions):
        return _json_error("AI wording help is not available from this connection.", 403)
    allowed, retry = _improve_rate.hit(client_key(host, headers))
    if not allowed:
        return _json_error(f"Too many requests. Try again in {retry} seconds.", 429)

    original = plain(item["text"])
    try:
        async with request.app.state.ai_inference_limiter.slot():
            result = await improve.improve_wording(original)
    except LimiterBusy:
        return _json_error("The AI is busy with another task. Please try again in a minute.", 503)
    return {"ok": True, "improved": result.improved, "text": result.text,
            "original": original, "note": result.note}


# ------------------------------------------
# API: delete
# ------------------------------------------

@router.post("/api/drafts/{draft_id}/delete")
async def delete_draft(request: Request, draft_id: str):
    await _json_body(request)
    if not store.delete(draft_id):
        return _json_error("This draft was not found. It may already be deleted.", 404)
    return {"ok": True, "next": "/create-agreement"}
