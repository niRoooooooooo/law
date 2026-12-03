"""
Agent 2 background jobs (in-memory MVP store; single uvicorn worker).

- IntakeStore keeps Agent 1's result and the agreement text server-side
  after /intake/analyze, so Agent 2 never re-extracts the agreement and
  never trusts client-supplied extraction results.
- JobStore runs one Agent 2 analysis per intake and user role as an
  asyncio task and reports queued / running (clauses done / total) /
  done / failed.

Intakes and running jobs are in memory (lost on restart). Every FINISHED
analysis is saved as data/analysis_results/<job_id>.json (result plus
the Agent 2 input without the full agreement text) and loaded again on
startup, so a results page keeps working after a restart. In-memory
entries expire after STORE_TTL_SECONDS; saved results stay on disk.
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.schemas.intake import IntakeResult


logger = logging.getLogger(__name__)

STORE_TTL_SECONDS = 2 * 60 * 60
MAX_INTAKES = 100
MAX_ACTIVE_JOBS = 2

_JOB_ID = re.compile(r"^[0-9a-f]{32}$")


def analysis_results_dir() -> Path:
    """TOR_LAW_ANALYSIS_RESULTS_DIR, default <project>/data/analysis_results."""
    configured = os.getenv("TOR_LAW_ANALYSIS_RESULTS_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "data" / "analysis_results"


@dataclass
class StoredIntake:
    intake: IntakeResult
    agreement_text: str
    created: float = field(default_factory=time.monotonic)


class IntakeStore:

    def __init__(self, ttl: float = STORE_TTL_SECONDS, limit: int = MAX_INTAKES):
        self.ttl = ttl
        self.limit = limit
        self._items: dict[str, StoredIntake] = {}

    def _purge(self):
        now = time.monotonic()
        for key in [k for k, v in self._items.items() if now - v.created > self.ttl]:
            del self._items[key]
        while len(self._items) >= self.limit:
            del self._items[next(iter(self._items))]   # oldest first

    def put(self, intake: IntakeResult, agreement_text: str) -> str:
        self._purge()
        key = uuid.uuid4().hex
        self._items[key] = StoredIntake(intake.model_copy(deep=True), agreement_text)
        return key

    def get(self, key: str) -> StoredIntake | None:
        self._purge()
        return self._items.get(key)


@dataclass
class AnalysisJob:
    job_id: str
    intake_id: str
    status: str = "queued"          # queued | running | done | failed
    phase: str = "analysing"        # analysing (Agent 2) | verifying (Agent 3)
    user_role: str | None = None    # chosen on the intake page (or Agent 1's)
    role_note: str | None = None    # party_roles.role_note (who the user is)
    role_context: dict | None = None  # party_roles.role_context (labels, names)
    done: int = 0
    total: int = 0
    error: str | None = None
    result: object = None           # AnalysisResult
    analysis_input: object = None   # LegalAnalysisInput
    created: float = field(default_factory=time.monotonic)
    task: asyncio.Task | None = None

    def public(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "phase": self.phase,
            "done": self.done,
            "total": self.total,
            "error": self.error,
            "result": (self.result.model_dump(mode="json")
                       if self.result is not None else None),
        }


class JobBusy(Exception):
    """Too many analyses are already queued or running."""


class JobStore:

    def __init__(self, ttl: float = STORE_TTL_SECONDS,
                 max_active: int = MAX_ACTIVE_JOBS,
                 results_dir: Path | None = None):
        self.ttl = ttl
        self.max_active = max_active
        self.results_dir = Path(results_dir) if results_dir else None
        self._jobs: dict[str, AnalysisJob] = {}
        self.load_saved()

    # -- persistence of finished results --

    def _path(self, job_id: str) -> Path | None:
        if self.results_dir is None or not _JOB_ID.match(job_id):
            return None
        return self.results_dir / f"{job_id}.json"

    def save(self, job: AnalysisJob) -> None:
        path = self._path(job.job_id)
        if path is None or job.result is None or job.analysis_input is None:
            return
        # The full agreement text is not needed to show results: not kept
        data = job.analysis_input.model_copy(update={"agreement_text": ""})
        payload = {
            "job_id": job.job_id,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "user_role": job.user_role,
            "result": job.result.model_dump(mode="json"),
            "input": data.model_dump(mode="json"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def _load(self, path: Path) -> AnalysisJob | None:
        from app.schemas.analysis import AnalysisResult
        from app.schemas.review import LegalAnalysisInput

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            job = AnalysisJob(job_id=path.stem, intake_id="", status="done",
                              user_role=payload.get("user_role"))
            job.result = AnalysisResult.model_validate(payload["result"])
            job.analysis_input = LegalAnalysisInput.model_validate(payload["input"])
        except Exception as error:
            logger.warning("Saved analysis %s could not be loaded (%s).",
                           path.name, type(error).__name__)
            return None
        job.done = job.total = len(job.result.findings)
        return job

    def load_saved(self) -> int:
        """Load every finished analysis saved on disk (startup)."""
        if self.results_dir is None or not self.results_dir.is_dir():
            return 0
        loaded = 0
        for path in sorted(self.results_dir.glob("*.json")):
            if _JOB_ID.match(path.stem) and path.stem not in self._jobs:
                job = self._load(path)
                if job is not None:
                    self._jobs[job.job_id] = job
                    loaded += 1
        return loaded

    def _purge(self):
        now = time.monotonic()
        for key in [k for k, j in self._jobs.items()
                    if now - j.created > self.ttl and j.status in ("done", "failed")]:
            del self._jobs[key]

    def get(self, job_id: str) -> AnalysisJob | None:
        job = self._jobs.get(job_id)
        if job is None:
            # Expired from memory (or saved by an earlier run): from disk
            path = self._path(job_id)
            if path is not None and path.is_file():
                job = self._load(path)
                if job is not None:
                    self._jobs[job_id] = job
        return job

    def start(self, intake_id: str, stored: StoredIntake, runner,
              user_role: str | None = None,
              role_note: str | None = None,
              role_context: dict | None = None) -> AnalysisJob:
        """
        One job per intake and role (a repeated request returns the same
        job). `runner(job, stored)` is the coroutine that does the work.
        """
        self._purge()
        for job in self._jobs.values():
            if (job.intake_id == intake_id and job.user_role == user_role
                    and job.role_note == role_note and job.status != "failed"):
                return job
        active = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
        if active >= self.max_active:
            raise JobBusy()
        job = AnalysisJob(job_id=uuid.uuid4().hex, intake_id=intake_id,
                          user_role=user_role, role_note=role_note,
                          role_context=role_context)
        self._jobs[job.job_id] = job
        job.task = asyncio.create_task(self._run(job, stored, runner))
        return job

    async def _run(self, job: AnalysisJob, stored: StoredIntake, runner):
        try:
            await runner(job, stored)
            job.status = "done"
        except Exception as error:
            # Type only: messages may quote agreement text
            logger.error("Agent 2 job failed (%s).", type(error).__name__)
            job.status = "failed"
            job.error = "The analysis could not be completed. Please try again."
            return
        try:
            self.save(job)
        except Exception as error:
            # The result is still shown from memory
            logger.error("Analysis result could not be saved (%s).",
                         type(error).__name__)


async def run_agent2(job: AnalysisJob, stored: StoredIntake, *, limiter=None,
                     repository=None, chat=None, verifier_chat=None) -> None:
    """
    Agent 2 input (existing contract) -> analysis -> Agent 3 independent
    check, in one background job, with progress for both phases.
    """
    from app.agents import legal_analysis, verifier
    from app.services.review_pipeline import prepare_legal_analysis_input

    job.status = "running"
    data = await prepare_legal_analysis_input(
        stored.intake, stored.agreement_text,
        mode=legal_analysis.agent2_evidence_mode(),
        limiter=limiter, repository=repository)
    if job.user_role:
        # The role the user chose on the intake page (Agent 1 unchanged)
        data = data.model_copy(update={
            "user_role": job.user_role,
            "missing_information": [m for m in data.missing_information
                                    if m.kind != "user_role"],
        })
    if job.role_note:
        data = data.model_copy(update={"user_role_note": job.role_note,
                                       "user_role_context": job.role_context})
    job.analysis_input = data
    job.total = len(data.clauses)

    def progress(done, total):
        job.done, job.total = done, total

    result = await legal_analysis.analyse_agreement(
        data, limiter=limiter, chat=chat, progress=progress)

    if verifier.verifier_enabled():
        job.phase, job.done, job.total = "verifying", 0, len(result.findings)
        result = await verifier.verify_result(
            result, data, repository=repository, limiter=limiter,
            chat=verifier_chat, progress=progress)
    job.result = result
