
import hashlib
import json
import logging
import os
import shutil
import threading

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from typing import get_args

from app.schemas.legal_source import (
    AgreementType,
    LegalSourceCreate,
    LegalSourceRecord,
)

from app.services.legal_ingestion import (
    ingest_legal_document,
)


# Default location: C:\Projects\law\data
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

logger = logging.getLogger(__name__)

# Storage folders for original files (see _save_version)
SOURCE_FOLDERS = ("demo", "bangladesh", "foreign")

# Phase L1.1: the only classifications an administrator may set
# directly. "lawyer_verified" is never set here: it needs an
# authorized legal verification process.
RECLASSIFIABLE_STATUSES = ("demo", "pending_legal_review")

# Phase L2.1: agreement types an administrator may assign (the
# existing single-category schema; no multi-category support)
EDITABLE_AGREEMENT_TYPES = get_args(AgreementType)

# Bound on retained metadata-change entries per document
METADATA_HISTORY_LIMIT = 100

# Phase L1: one lock for every repository change (add, replace,
# archive, restore, delete) so they never interleave. In-process
# only: run a single uvicorn worker (as for the AI limits).
_CHANGE_LOCK = threading.RLock()

# Phase L1: staging folder for permanent deletion (a sibling of
# legal_sources / legal_index, so nothing in it is ever listed)
TRASH_FOLDER = ".trash"


def _ordered_types(primary, types) -> list:
    """Primary category first, then the others once each."""
    ordered = [primary]
    for value in types or []:
        if value not in ordered:
            ordered.append(value)
    return ordered


class LegalSourceConflict(Exception):
    """Operation not allowed in the document's current state."""


class DeletionBlocked(Exception):
    """Permanent deletion would invalidate required records."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class LegalRepository:

    def __init__(self, data_dir=None):

        self.data_dir = Path(
            data_dir if data_dir is not None
            else DEFAULT_DATA_DIR
        )

        self.sources_dir = (
            self.data_dir / "legal_sources"
        )

        self.index_dir = (
            self.data_dir / "legal_index"
        )

        self.sources_dir.mkdir(
            parents=True, exist_ok=True
        )

        self.index_dir.mkdir(
            parents=True, exist_ok=True
        )

    # -------------------------------------
    # HELPER: VALIDATE A DOCUMENT ID
    # -------------------------------------

    def _valid_id(self, document_id):

        return str(UUID(str(document_id)))

    # -------------------------------------
    # HELPER: WRITE JSON SAFELY
    # -------------------------------------

    def _write_json(self, path, data):

        path.parent.mkdir(
            parents=True, exist_ok=True
        )

        temporary = path.with_name(
            f".{path.name}.{uuid4().hex}.tmp"
        )

        temporary.write_text(
            json.dumps(
                data,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        temporary.replace(path)

    # -------------------------------------
    # HELPER: READ CURRENT VERSION NUMBER
    # -------------------------------------

    def _read_pointer(self, document_id) -> dict:

        document_id = self._valid_id(document_id)

        pointer = (
            self.index_dir
            / document_id
            / "current.json"
        )

        if not pointer.is_file():
            raise FileNotFoundError(
                "Legal source was not found."
            )

        return json.loads(
            pointer.read_text(encoding="utf-8")
        )

    def _write_pointer(self, document_id, **updates):
        """
        Update current.json, keeping keys not being changed.
        Phase L1 (backward compatible): optional "archived" and
        "archived_at" keys. A pointer without them is active, so
        existing records need no migration.
        """
        path = self.index_dir / document_id / "current.json"

        data = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.is_file() else {}
        )

        for key, value in updates.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value

        self._write_json(path, data)

    def _current_version(self, document_id):

        return self._read_pointer(document_id)["current_version"]

    # -------------------------------------
    # HELPER: SAVE A VERSION
    # -------------------------------------

    def _save_version(
        self,
        document_id,
        version,
        source_file,
        metadata
    ):

        # Validate and extract BEFORE saving
        extraction = ingest_legal_document(
            source_file
        )

        filename = Path(source_file).name

        if metadata.is_demo:
            folder = "demo"
        elif metadata.jurisdiction == "BD":
            folder = "bangladesh"
        else:
            folder = "foreign"

        destination = (
            self.sources_dir
            / folder
            / document_id
            / f"v{version}"
            / filename
        )

        if destination.exists():
            raise FileExistsError(
                "This document version already exists."
            )

        destination.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(
            source_file,
            destination
        )

        record = LegalSourceRecord(
            **metadata.model_dump(),
            document_id=document_id,
            version=version,
            original_filename=filename,
            stored_path=str(
                destination.relative_to(
                    self.data_dir
                ).as_posix()
            ),
            verification_status=(
                "demo"
                if metadata.is_demo
                else "pending_legal_review"
            )
        )

        # Preserve a fingerprint of the file
        file_hash = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        index_data = {
            "source": record.model_dump(
                mode="json",
                exclude={
                    "archived", "archived_at", "reclassified_at",
                    "metadata_updated_at", "indexed_title",
                    "indexed_agreement_type", "indexed_agreement_types",
                }
            ),
            "sha256": file_hash,
            "total_characters": (
                extraction.total_characters
            ),
            "unreadable_pages": (
                extraction.unreadable_pages
            ),
            # Phase L2: extraction notes and detected document facts
            # (detected values are hints, never verified metadata)
            "extraction_warnings": extraction.warnings,
            "document_profile": extraction.document_profile,
            "sections": [
                asdict(section)
                for section in extraction.sections
            ]
        }

        index_path = (
            self.index_dir
            / document_id
            / f"v{version}.json"
        )

        self._write_json(
            index_path,
            index_data
        )

        # Activate new version only after
        # processing and indexing succeeds
        pointer = (
            self.index_dir
            / document_id
            / "current.json"
        )

        self._write_pointer(
            document_id,
            current_version=version
        )

        return record

    # -------------------------------------
    # FUNCTION 1: ADD NEW DOCUMENT
    # -------------------------------------

    def add_document(
        self,
        file_path,
        metadata: LegalSourceCreate
    ) -> LegalSourceRecord:

        document_id = str(uuid4())

        with _CHANGE_LOCK:
            return self._save_version(
                document_id=document_id,
                version=1,
                source_file=file_path,
                metadata=metadata
            )

    # -------------------------------------
    # FUNCTION 2: REPLACE DOCUMENT
    # -------------------------------------

    def replace_document(
        self,
        document_id,
        file_path
    ) -> LegalSourceRecord:

        with _CHANGE_LOCK:
            return self._replace_document(document_id, file_path)

    def _replace_document(self, document_id, file_path):

        previous = self.get_document(
            document_id
        )["source"]

        # Phase L1: an archived source must be restored first, so a
        # replacement never silently reactivates it
        if previous.get("archived"):
            raise LegalSourceConflict(
                "Restore this archived source before replacing it."
            )

        metadata = LegalSourceCreate(
            title=previous["title"],
            jurisdiction=previous["jurisdiction"],
            agreement_type=previous["agreement_type"],
            agreement_types=previous.get("agreement_types") or [],
            is_demo=previous["is_demo"],
            official_source_url=previous.get("official_source_url"),
        )

        new_version = (
            previous["version"] + 1
        )

        return self._save_version(
            document_id=self._valid_id(
                document_id
            ),
            version=new_version,
            source_file=file_path,
            metadata=metadata
        )

    # -------------------------------------
    # FUNCTION 3: GET DOCUMENT + SECTIONS
    # -------------------------------------

    def get_document(
        self,
        document_id,
        version=None
    ) -> dict:

        document_id = self._valid_id(
            document_id
        )

        pointer = self._read_pointer(document_id)
        current = pointer["current_version"]

        if version is None:
            version = current

        if not isinstance(version, int) or version < 1:
            raise ValueError(
                "Invalid document version."
            )

        index_path = (
            self.index_dir
            / document_id
            / f"v{version}.json"
        )

        if not index_path.is_file():
            raise FileNotFoundError(
                "Document version was not found."
            )

        data = json.loads(
            index_path.read_text(
                encoding="utf-8"
            )
        )

        # Determine active status dynamically
        data["source"]["is_active"] = (
            version == current
        )

        # Pre-Agent 2: records indexed before multi-category support
        # have one category
        if not data["source"].get("agreement_types"):
            data["source"]["agreement_types"] = [
                data["source"].get("agreement_type")
            ]

        # Phase L1: archive state is document-level (pointer file)
        data["source"]["archived"] = bool(pointer.get("archived"))
        data["source"]["archived_at"] = pointer.get("archived_at")

        # Phase L1.1: administrator classification correction
        # (pointer keys "classification" / "reclassified_at").
        # Applies to every version, never to a lawyer-verified
        # record, and can never produce "lawyer_verified".
        override = pointer.get("classification")
        if (
            override in RECLASSIFIABLE_STATUSES
            and data["source"].get("verification_status")
            in RECLASSIFIABLE_STATUSES
        ):
            data["source"]["verification_status"] = override
            data["source"]["is_demo"] = override == "demo"
            data["source"]["reclassified_at"] = pointer.get(
                "reclassified_at"
            )

        # Phase L2.1: administrator metadata correction (pointer key
        # "metadata"). Applies to every version; the version index
        # file is never rewritten, and the value it was indexed with
        # is reported alongside so evidence is never silently
        # relabelled.
        corrected = pointer.get("metadata")
        if isinstance(corrected, dict):
            source = data["source"]
            title = corrected.get("title")
            if (
                isinstance(title, str)
                and 3 <= len(title) <= 200
                and title != source.get("title")
            ):
                source["indexed_title"] = source.get("title")
                source["title"] = title
            agreement_type = corrected.get("agreement_type")
            if (
                agreement_type in EDITABLE_AGREEMENT_TYPES
                and agreement_type != source.get("agreement_type")
            ):
                source["indexed_agreement_type"] = source.get(
                    "agreement_type"
                )
                source["agreement_type"] = agreement_type
            # Pre-Agent 2: corrected category list (primary first)
            types = corrected.get("agreement_types")
            if not (
                isinstance(types, list) and types
                and all(t in EDITABLE_AGREEMENT_TYPES for t in types)
            ):
                types = None
            new_types = _ordered_types(
                source["agreement_type"],
                types if types is not None
                else (source["agreement_types"]
                      if source["agreement_type"] in source["agreement_types"]
                      else [source["agreement_type"]]),
            )
            if new_types != source["agreement_types"]:
                source["indexed_agreement_types"] = source["agreement_types"]
                source["agreement_types"] = new_types
            source["metadata_updated_at"] = pointer.get(
                "metadata_updated_at"
            )

        return data

    # -------------------------------------
    # FUNCTION 4: LIST CURRENT DOCUMENTS
    # -------------------------------------

    def list_documents(self, include_archived=False) -> list:
        """
        Current version of every document. Archived documents are
        left out unless `include_archived` (admin listing only), so
        legal search and evidence retrieval never use them.
        """

        documents = []

        for pointer in self.index_dir.glob(
            "*/current.json"
        ):

            document_id = (
                pointer.parent.name
            )

            data = self.get_document(
                document_id
            )

            record = LegalSourceRecord.model_validate(
                data["source"]
            )

            if record.archived and not include_archived:
                continue

            documents.append(record)

        return documents

    # -------------------------------------
    # PHASE L1: MANAGEMENT
    # -------------------------------------

    def version_numbers(self, document_id) -> list[int]:

        document_id = self._valid_id(document_id)
        folder = self.index_dir / document_id
        versions = []

        for path in folder.glob("v*.json"):
            number = path.stem[1:]
            if number.isdigit():
                versions.append(int(number))

        return sorted(versions)

    def archive_document(self, document_id) -> LegalSourceRecord:

        with _CHANGE_LOCK:
            document_id = self._valid_id(document_id)
            source = self.get_document(document_id)["source"]

            if source["archived"]:
                raise LegalSourceConflict(
                    "Legal source is already archived."
                )

            self._write_pointer(
                document_id,
                archived=True,
                archived_at=datetime.now(timezone.utc).isoformat()
            )

            return LegalSourceRecord.model_validate(
                self.get_document(document_id)["source"]
            )

    def reclassify_document(
        self, document_id, verification_status
    ) -> LegalSourceRecord:
        """
        Phase L1.1: switch a source between "demo" (fictional) and
        "pending_legal_review" (real, unverified) without re-uploading.
        Only the version pointer changes: original files, IDs, titles,
        agreement types, sections, versions, upload dates and the
        archive state are untouched. Never sets "lawyer_verified".
        """
        if verification_status not in RECLASSIFIABLE_STATUSES:
            raise ValueError(
                "Only 'demo' or 'pending_legal_review' can be set here. "
                "Verification requires the legal review process."
            )

        with _CHANGE_LOCK:
            document_id = self._valid_id(document_id)
            source = self.get_document(document_id)["source"]

            if source["verification_status"] not in RECLASSIFIABLE_STATUSES:
                raise LegalSourceConflict(
                    "Verified legal sources cannot be reclassified here."
                )

            if source["verification_status"] == verification_status:
                raise LegalSourceConflict(
                    "Legal source already has this classification."
                )

            self._write_pointer(
                document_id,
                classification=verification_status,
                reclassified_at=datetime.now(timezone.utc).isoformat()
            )

            return LegalSourceRecord.model_validate(
                self.get_document(document_id)["source"]
            )

    def update_metadata(
        self,
        document_id,
        title: str,
        agreement_type: str,
        expected_title: str,
        expected_agreement_type: str,
        agreement_types: list[str] | None = None,
    ) -> LegalSourceRecord:
        """
        Phase L2.1: correct a source's title and agreement type
        without re-uploading. Only the version pointer changes (keys
        "metadata", "metadata_updated_at", "metadata_history"):
        original files, document ID, version index files (sections,
        indexed title), version history, upload dates, verification
        status, classification override and archive state are
        untouched. `expected_*` must match the current values, so a
        stale form never overwrites a newer correction.
        """
        title = str(title)
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in title):
            raise ValueError("Title contains control characters.")
        title = " ".join(title.split())

        # Same rules as upload (LegalSourceCreate) for all fields.
        # agreement_types=None keeps the current additional categories
        # that are still valid alongside the (possibly new) primary one.
        checked = LegalSourceCreate(
            title=title,
            jurisdiction="BD",
            agreement_type=agreement_type,
            agreement_types=agreement_types or [],
        )

        with _CHANGE_LOCK:
            document_id = self._valid_id(document_id)
            source = self.get_document(document_id)["source"]

            if (
                source["title"] != expected_title
                or source["agreement_type"] != expected_agreement_type
            ):
                raise LegalSourceConflict(
                    "This legal source was changed since the form was "
                    "opened. Reload and review the current values."
                )

            new_types = (
                checked.agreement_types if agreement_types is not None
                else _ordered_types(agreement_type, [
                    t for t in source["agreement_types"]
                    if t != source["agreement_type"]
                ])
            )

            if (
                title == source["title"]
                and agreement_type == source["agreement_type"]
                and new_types == source["agreement_types"]
            ):
                raise LegalSourceConflict(
                    "No changes: the title and agreement categories are "
                    "already set to these values."
                )

            now = datetime.now(timezone.utc).isoformat()
            pointer = self._read_pointer(document_id)
            history = list(pointer.get("metadata_history") or [])
            history.append({
                "changed_at": now,
                "current_version": source["version"],
                "previous": {
                    "title": source["title"],
                    "agreement_type": source["agreement_type"],
                    "agreement_types": source["agreement_types"],
                },
                "new": {
                    "title": title,
                    "agreement_type": agreement_type,
                    "agreement_types": new_types,
                },
            })

            self._write_pointer(
                document_id,
                metadata={
                    "title": title,
                    "agreement_type": agreement_type,
                    "agreement_types": new_types,
                },
                metadata_updated_at=now,
                metadata_history=history[-METADATA_HISTORY_LIMIT:],
            )

            return LegalSourceRecord.model_validate(
                self.get_document(document_id)["source"]
            )

    def metadata_history(self, document_id) -> list[dict]:
        """Recorded metadata corrections, oldest first."""
        history = self._read_pointer(document_id).get("metadata_history")
        return list(history) if isinstance(history, list) else []

    def _validate_for_restore(self, document_id) -> None:
        """
        A restored source must still be complete: current index
        readable, metadata valid, original file present and
        unchanged (sha256).
        """
        data = self.get_document(document_id)

        LegalSourceRecord.model_validate(data["source"])

        if not isinstance(data.get("sections"), list):
            raise ValueError("Indexed sections are missing.")

        stored = (self.data_dir / data["source"]["stored_path"]).resolve()

        if self.sources_dir.resolve() not in stored.parents:
            raise ValueError("Stored file location is invalid.")

        if not stored.is_file():
            raise ValueError("Original document file is missing.")

        digest = hashlib.sha256(stored.read_bytes()).hexdigest()

        if digest != data.get("sha256"):
            raise ValueError(
                "Original document file does not match its index."
            )

    def restore_document(self, document_id) -> LegalSourceRecord:
        """
        Reactivate an archived source. Verification status is not
        changed (a demo source stays demo).
        """
        with _CHANGE_LOCK:
            document_id = self._valid_id(document_id)
            source = self.get_document(document_id)["source"]

            if not source["archived"]:
                raise LegalSourceConflict(
                    "Legal source is not archived."
                )

            try:
                self._validate_for_restore(document_id)
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Cannot restore: {error}"
                ) from error

            self._write_pointer(
                document_id,
                archived=None,
                archived_at=None
            )

            return LegalSourceRecord.model_validate(
                self.get_document(document_id)["source"]
            )

    # Callables returning human-readable descriptions of saved
    # records that cite `document_id` (e.g. future saved review
    # reports). No such records exist yet in this application.
    citation_checkers: tuple = ()

    def _source_dirs(self, document_id) -> list[tuple[str, Path]]:

        found = []

        for folder in SOURCE_FOLDERS:
            path = self.sources_dir / folder / document_id
            if path.exists():
                found.append((folder, path))

        return found

    def _checked_dir(self, path: Path, parent: Path) -> Path:
        """Refuse links and anything outside its expected parent."""

        if path.is_symlink() or not path.is_dir():
            raise ValueError("Unexpected repository entry.")

        if path.resolve().parent != parent.resolve():
            raise ValueError("Repository path is outside its folder.")

        return path

    def deletion_plan(self, document_id) -> dict:
        """What permanent deletion would remove (no paths)."""

        document_id = self._valid_id(document_id)
        current = self.get_document(document_id)["source"]
        versions = []
        blocked = []

        for number in self.version_numbers(document_id):
            data = self.get_document(document_id, number)
            source = data["source"]
            stored = self.data_dir / source["stored_path"]
            versions.append({
                "version": number,
                "original_filename": source["original_filename"],
                "verification_status": source["verification_status"],
                "section_count": len(data.get("sections", [])),
                "file_present": stored.is_file(),
                "is_current": number == current["version"],
            })

            if source["verification_status"] == "lawyer_verified":
                blocked.append(
                    f"Version {number} is lawyer-verified and may be "
                    "required for historical citations."
                )

        for checker in self.citation_checkers:
            blocked.extend(checker(document_id))

        return {
            "document_id": document_id,
            "title": current["title"],
            "archived": current["archived"],
            "versions": versions,
            "total_sections": sum(v["section_count"] for v in versions),
            "deletable": not blocked,
            "blocked_reasons": blocked,
        }

    @staticmethod
    def _remove_empty_trash(trash_root: Path) -> None:
        try:
            if trash_root.is_dir() and not any(trash_root.iterdir()):
                trash_root.rmdir()
        except OSError:
            pass

    def delete_document(self, document_id, confirm_title: str) -> dict:
        """
        Permanently remove every version of one document: original
        files, metadata, extracted sections and the version pointer.

        All-or-nothing: the document's folders are first moved into
        a staging folder (atomic renames). If any move fails, the
        completed moves are reversed and nothing is removed.
        """
        with _CHANGE_LOCK:
            plan = self.deletion_plan(document_id)
            document_id = plan["document_id"]

            if not plan["deletable"]:
                raise DeletionBlocked(plan["blocked_reasons"])

            if (confirm_title or "").strip() != plan["title"]:
                raise ValueError(
                    "Confirmation does not match the document title."
                )

            targets = [(
                "index",
                self._checked_dir(
                    self.index_dir / document_id, self.index_dir
                ),
            )]
            for folder, path in self._source_dirs(document_id):
                targets.append((
                    f"source-{folder}",
                    self._checked_dir(path, self.sources_dir / folder),
                ))

            trash_root = self.data_dir / TRASH_FOLDER
            staging = trash_root / f"{document_id}-{uuid4().hex}"
            staging.mkdir(parents=True)

            moved: list[tuple[Path, Path]] = []
            try:
                for name, path in targets:
                    destination = staging / name
                    os.replace(path, destination)
                    moved.append((path, destination))
            except Exception as error:
                for original, destination in reversed(moved):
                    os.replace(destination, original)
                shutil.rmtree(staging, ignore_errors=True)
                self._remove_empty_trash(trash_root)
                logger.error(
                    "Legal source deletion failed and was rolled "
                    "back (%s).", type(error).__name__
                )
                raise RuntimeError(
                    "Deletion failed; no changes were made."
                ) from error

            # The document is gone from the repository now; clearing
            # the staging copy can only fail harmlessly
            cleanup_pending = False
            try:
                shutil.rmtree(staging)
                self._remove_empty_trash(trash_root)
            except OSError:
                cleanup_pending = True
                logger.warning(
                    "Deleted legal source files could not be cleared "
                    "from the staging folder."
                )

            return {
                "document_id": document_id,
                "title": plan["title"],
                "versions_removed": [v["version"] for v in plan["versions"]],
                "sections_removed": plan["total_sections"],
                "cleanup_pending": cleanup_pending,
            }
