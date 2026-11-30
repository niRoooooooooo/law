
import re

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from app.schemas.legal_source import AgreementType, LegalSourceCreate
from app.security import require_admin
from app.services.legal_repository import (
    DeletionBlocked,
    LegalRepository,
    LegalSourceConflict,
)


MAX_FILE_SIZE = 15 * 1024 * 1024

repository = LegalRepository()


# Admin authentication: X-Admin-Key header or admin browser
# session (see app/security.py). Also enforced before the
# request body is read by AccessControlMiddleware.
router = APIRouter(
    prefix="/admin/legal-sources",
    tags=["Legal Sources"],
    dependencies=[Depends(require_admin)]
)


# Save uploaded file temporarily
def save_temporary_upload(
    file: UploadFile,
    directory: Path
) -> Path:

    original_name = (
        file.filename or "document"
    ).replace("\\", "/").split("/")[-1]

    filename = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]',
        "_",
        original_name
    )[:150]

    extension = Path(filename).suffix.lower()

    if extension not in {".pdf", ".docx"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    destination = directory / filename

    total_size = 0

    with destination.open("wb") as output:
        while True:

            chunk = file.file.read(1024 * 1024)

            if not chunk:
                break

            total_size += len(chunk)

            if total_size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Maximum file size is 15 MB."
                )

            output.write(chunk)

    if total_size == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    with destination.open("rb") as saved:
        signature = saved.read(5)

    if extension == ".pdf":
        valid = signature.startswith(b"%PDF-")
    else:
        valid = signature.startswith(b"PK")

    if not valid:
        raise HTTPException(
            status_code=400,
            detail="File content does not match its extension."
        )

    return destination


# Upload a new legal document
@router.post("/")
def upload_legal_source(
    title: str = Form(...),
    jurisdiction: str = Form(...),
    agreement_type: Literal[
        "house_rent",
        "employment",
        "service"
    ] = Form(...),
    # Phase L1.1: real legislation by default (pending legal
    # review); fictional test material must be marked explicitly
    is_demo: bool = Form(False),
    file: UploadFile = File(...),
    # Pre-Agent 2: additional categories the source may be searched
    # for (optional; agreement_type stays the primary category)
    agreement_types: list[AgreementType] = Form(default=[]),
):

    try:
        metadata = LegalSourceCreate(
            title=title,
            jurisdiction=jurisdiction,
            agreement_type=agreement_type,
            agreement_types=agreement_types,
            is_demo=is_demo
        )

    except ValidationError as error:
        raise HTTPException(
            status_code=422,
            detail=error.errors(
                include_context=False
            )
        ) from error

    with TemporaryDirectory() as temp_dir:

        source_path = save_temporary_upload(
            file,
            Path(temp_dir)
        )

        try:
            record = repository.add_document(
                source_path,
                metadata
            )

        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error)
            ) from error

    return {
        "message": "Legal source uploaded successfully.",
        "document": record.model_dump(mode="json")
    }


# List legal documents (current versions). Phase L1: archived
# documents are included and marked; optional filters.
@router.get("/")
def list_legal_sources(
    q: str = Query(default="", max_length=200),
    agreement_type: Literal[
        "", "house_rent", "employment", "service"
    ] = Query(default=""),
    verification_status: Literal[
        "", "demo", "pending_legal_review", "lawyer_verified"
    ] = Query(default=""),
    status: Literal["all", "active", "archived"] = Query(default="all"),
):

    needle = " ".join(q.split()).casefold()
    documents = []

    for doc in repository.list_documents(include_archived=True):

        if needle and needle not in doc.title.casefold():
            continue
        if agreement_type and agreement_type not in doc.agreement_types:
            continue
        if (
            verification_status
            and doc.verification_status != verification_status
        ):
            continue
        if status == "active" and doc.archived:
            continue
        if status == "archived" and not doc.archived:
            continue

        data = repository.get_document(doc.document_id)
        item = doc.model_dump(mode="json")
        item["section_count"] = len(data["sections"])
        item["file_format"] = (
            Path(doc.original_filename).suffix.lstrip(".").upper()
        )
        item["version_count"] = len(
            repository.version_numbers(doc.document_id)
        )
        documents.append(item)

    documents.sort(key=lambda d: (d["archived"], d["title"].casefold()))

    return {
        "total": len(documents),
        "documents": documents
    }


# Get legal document and extracted sections
@router.get("/{document_id}")
def get_legal_source(
    document_id: UUID,
    version: int | None = Query(
        default=None,
        ge=1
    )
):

    try:
        return repository.get_document(
            str(document_id),
            version=version
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Legal source not found."
        )


# Replace existing legal document
@router.post("/{document_id}/replace")
def replace_legal_source(
    document_id: UUID,
    file: UploadFile = File(...)
):

    with TemporaryDirectory() as temp_dir:

        source_path = save_temporary_upload(
            file,
            Path(temp_dir)
        )

        try:
            record = repository.replace_document(
                str(document_id),
                source_path
            )

        except FileNotFoundError:
            raise HTTPException(
                status_code=404,
                detail="Legal source not found."
            )

        except LegalSourceConflict as error:
            raise HTTPException(
                status_code=409,
                detail=str(error)
            ) from error

        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error)
            ) from error

    return {
        "message": "New document version activated.",
        "document": record.model_dump(mode="json")
    }


# ------------------------------------------
# Phase L1: archive, restore and permanent deletion
# (admin only: router dependency + AccessControlMiddleware,
# which also requires the CSRF header for browser sessions)
# ------------------------------------------

def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Legal source not found.")


@router.post("/{document_id}/archive")
def archive_legal_source(document_id: UUID):

    try:
        record = repository.archive_document(str(document_id))
    except FileNotFoundError:
        raise _not_found()
    except LegalSourceConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    return {
        "message": (
            "Legal source archived. It is no longer used for legal "
            "evidence retrieval; its files and history are kept."
        ),
        "document": record.model_dump(mode="json"),
    }


@router.post("/{document_id}/restore")
def restore_legal_source(document_id: UUID):

    try:
        record = repository.restore_document(str(document_id))
    except FileNotFoundError:
        raise _not_found()
    except LegalSourceConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "message": (
            "Legal source restored with its existing verification "
            f"status ({record.verification_status})."
        ),
        "document": record.model_dump(mode="json"),
    }


# Phase L1.1: demo <-> pending-review classification correction
class ClassificationRequest(BaseModel):
    verification_status: Literal["demo", "pending_legal_review"]


@router.post("/{document_id}/classification")
def reclassify_legal_source(
    document_id: UUID,
    request: ClassificationRequest
):

    try:
        record = repository.reclassify_document(
            str(document_id), request.verification_status
        )
    except FileNotFoundError:
        raise _not_found()
    except LegalSourceConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    label = (
        "Demo (fictional)" if record.is_demo
        else "Pending legal review (real, not verified)"
    )
    return {
        "message": (
            f"Classification set to {label}. Files, sections and "
            "version history are unchanged."
        ),
        "document": record.model_dump(mode="json"),
    }


# Phase L2.1: title / agreement type correction
class MetadataUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=200)
    agreement_type: AgreementType
    # Pre-Agent 2: optional full category list (must include
    # agreement_type); omitted = keep the current extra categories
    agreement_types: list[AgreementType] | None = Field(
        default=None, min_length=1, max_length=3
    )
    # Values shown to the administrator when the form was opened
    expected_title: str = Field(min_length=1, max_length=200)
    expected_agreement_type: AgreementType
    # Explicit confirmation of the reviewed change
    confirm: Literal[True]

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("Title contains control characters.")
        value = " ".join(value.split())
        if len(value) < 3:
            raise ValueError("Title must have at least 3 characters.")
        return value

    @model_validator(mode="after")
    def primary_in_types(self):
        if self.agreement_types is not None:
            if len(set(self.agreement_types)) != len(self.agreement_types):
                raise ValueError("Agreement categories must be unique.")
            if self.agreement_type not in self.agreement_types:
                raise ValueError(
                    "The primary agreement type must be one of the "
                    "selected categories."
                )
        return self


@router.post("/{document_id}/metadata")
def update_legal_source_metadata(
    document_id: UUID,
    request: MetadataUpdateRequest
):

    try:
        record = repository.update_metadata(
            str(document_id),
            title=request.title,
            agreement_type=request.agreement_type,
            expected_title=request.expected_title,
            expected_agreement_type=request.expected_agreement_type,
            agreement_types=request.agreement_types,
        )
    except FileNotFoundError:
        raise _not_found()
    except LegalSourceConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(
            status_code=422, detail="Invalid title or agreement type."
        ) from error

    return {
        "message": (
            "Metadata updated. Files, indexed sections, version history, "
            "verification status and archive state are unchanged; the "
            "previous values are kept in the change history."
        ),
        "document": record.model_dump(mode="json"),
    }


@router.get("/{document_id}/metadata-history")
def legal_source_metadata_history(document_id: UUID):

    try:
        return {"history": repository.metadata_history(str(document_id))}
    except FileNotFoundError:
        raise _not_found()


@router.get("/{document_id}/deletion-preview")
def legal_source_deletion_preview(document_id: UUID):

    try:
        return repository.deletion_plan(str(document_id))
    except FileNotFoundError:
        raise _not_found()


class DeleteRequest(BaseModel):
    # The administrator must type the exact document title
    confirm_title: str = Field(min_length=1, max_length=200)


@router.delete("/{document_id}")
def delete_legal_source(document_id: UUID, body: DeleteRequest):

    try:
        result = repository.delete_document(
            str(document_id), body.confirm_title
        )
    except FileNotFoundError:
        raise _not_found()
    except DeletionBlocked as error:
        raise HTTPException(
            status_code=409,
            detail=(
                "Permanent deletion is blocked: "
                + " ".join(error.reasons)
                + " Archive this source instead."
            ),
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return {
        "message": "Legal source permanently deleted.",
        "result": result,
    }

