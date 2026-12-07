"""
Draft storage: data/drafts/<id>.json (gitignored).

Drafts hold NIDs, phone numbers and bank details, so:
- they are stored only here, never logged (logs carry the draft id only);
- each draft expires after the same TTL as analysis results
  (analysis_jobs.STORE_TTL_SECONDS, read, not changed) and is deleted on
  the next access or clean-up after that;
- the user can delete a draft at any time.
"""

import json
import logging
import os
import re
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from app.services.analysis_jobs import STORE_TTL_SECONDS

logger = logging.getLogger(__name__)

DRAFT_TTL_SECONDS = STORE_TTL_SECONDS
MAX_DRAFT_BYTES = 512 * 1024
_DRAFT_ID = re.compile(r"^[0-9a-f]{32}$")


def drafts_dir() -> Path:
    """TOR_LAW_DRAFTS_DIR, default <project>/data/drafts."""
    configured = os.getenv("TOR_LAW_DRAFTS_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "data" / "drafts"


def valid_draft_id(draft_id: str) -> bool:
    return bool(_DRAFT_ID.match(draft_id or ""))


class DraftStore:

    def __init__(self, directory: Path | None = None,
                 ttl: float = DRAFT_TTL_SECONDS, clock=time.time):
        self._directory = Path(directory) if directory else None
        self.ttl = ttl
        self._clock = clock

    @property
    def directory(self) -> Path:
        # Read at call time so tests (and the env setting) can redirect it
        return self._directory or drafts_dir()

    def path(self, draft_id: str) -> Path | None:
        if not valid_draft_id(draft_id):
            return None
        return self.directory / f"{draft_id}.json"

    def _expired(self, draft: dict) -> bool:
        return self._clock() - float(draft.get("created_at", 0)) > self.ttl

    def create(self, agreement_type: str, form: dict, conditions: list[dict]) -> dict:
        self.purge_expired()
        now = self._clock()
        draft = {
            "id": secrets.token_hex(16),
            "type": agreement_type,
            "created_at": now,
            "created": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
            "updated_at": now,
            "form": form,
            "conditions": conditions,
        }
        self.save(draft)
        logger.info("Draft %s created (%s).", draft["id"], agreement_type)
        return draft

    def get(self, draft_id: str) -> dict | None:
        path = self.path(draft_id)
        if path is None or not path.is_file():
            return None
        try:
            if path.stat().st_size > MAX_DRAFT_BYTES:
                return None
            draft = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Draft %s could not be read.", draft_id)
            return None
        if not isinstance(draft, dict) or draft.get("id") != draft_id:
            return None
        if self._expired(draft):
            self.delete(draft_id)
            return None
        return draft

    def save(self, draft: dict) -> None:
        path = self.path(draft["id"])
        if path is None:
            raise ValueError("Invalid draft id.")
        draft["updated_at"] = self._clock()
        data = json.dumps(draft, ensure_ascii=False, indent=1)
        if len(data.encode("utf-8")) > MAX_DRAFT_BYTES:
            raise ValueError("The draft is too large.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: a crash never leaves a half-written draft
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def delete(self, draft_id: str) -> bool:
        path = self.path(draft_id)
        if path is None or not path.is_file():
            return False
        path.unlink(missing_ok=True)
        logger.info("Draft %s deleted.", draft_id)
        return True

    def purge_expired(self) -> int:
        directory = self.directory
        if not directory.is_dir():
            return 0
        removed = 0
        for path in directory.glob("*.json"):
            try:
                created = float(json.loads(path.read_text(encoding="utf-8")).get("created_at", 0))
            except (OSError, ValueError, AttributeError):
                continue
            if self._clock() - created > self.ttl:
                path.unlink(missing_ok=True)
                removed += 1
        if removed:
            logger.info("%d expired draft(s) removed.", removed)
        return removed
