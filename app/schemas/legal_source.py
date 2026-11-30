
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


AgreementType = Literal[
    "house_rent",
    "employment",
    "service"
]


class LegalSourceCreate(BaseModel):

    title: str = Field(min_length=3, max_length=200)

    jurisdiction: str = Field(
        pattern=r"^[A-Z]{2}$"
    )

    # Primary category (kept for existing records and interfaces)
    agreement_type: AgreementType

    # Pre-Agent 2: every agreement category the source is eligible to
    # be searched for (retrieval eligibility, NOT legal applicability).
    # Always contains agreement_type; older records without it are
    # read as [agreement_type].
    agreement_types: list[AgreementType] = Field(
        default_factory=list, max_length=3
    )

    is_demo: bool = True

    # Official publication URL, only when actually known (never guessed)
    official_source_url: str | None = Field(
        default=None, max_length=500, pattern=r"^https://\S+$"
    )

    @model_validator(mode="after")
    def normalise_agreement_types(self):
        ordered = [self.agreement_type]
        for value in self.agreement_types:
            if value not in ordered:
                ordered.append(value)
        self.agreement_types = ordered
        return self


class LegalSourceRecord(LegalSourceCreate):

    document_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    version: int = Field(default=1, ge=1)

    original_filename: str

    stored_path: str

    verification_status: Literal[
        "demo",
        "pending_legal_review",
        "lawyer_verified"
    ] = "demo"

    is_active: bool = True

    # Phase L1: document-level archive state, read from the version
    # pointer (current.json); never stored in version index files.
    # Defaults keep existing records valid (= active).
    archived: bool = False

    archived_at: datetime | None = None

    # Phase L1.1: set when an administrator corrected the
    # demo / pending-review classification (pointer file only;
    # never stored in version index files).
    reclassified_at: datetime | None = None

    # Phase L2.1: administrator metadata correction (pointer file
    # only). When the title / agreement type differs from what the
    # version was indexed with, the indexed value is kept here so
    # citations stay attributable to the original record.
    metadata_updated_at: datetime | None = None

    indexed_title: str | None = None

    indexed_agreement_type: AgreementType | None = None

    indexed_agreement_types: list[AgreementType] | None = None

    uploaded_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    @model_validator(mode="after")
    def validate_status(self):

        if (
            self.is_demo
            and self.verification_status != "demo"
        ):
            raise ValueError(
                "Demo documents must have demo status."
            )

        if (
            not self.is_demo
            and self.verification_status == "demo"
        ):
            raise ValueError(
                "Real documents cannot have demo status."
            )

        return self
