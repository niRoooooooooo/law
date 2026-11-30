"""
Agent 2 background jobs (in-memory MVP store; single uvicorn worker).

- IntakeStore keeps Agent 1's result and the agreement text server-side
  after /intake/analyze, so Agent 2 never re-extracts the agreement and
  never trusts client-supplied extraction results.
- JobStore runs one Agent 2 analysis per intake as an asyncio task and
  reports queued / running (clauses done / total) / done / failed.

Everything is lost on restart. Entries expire after STORE_TTL_SECONDS.
"""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from app.schemas.intake import IntakeResult


logger = logging.getLogger(__name__)

STORE_TTL_SECONDS = 2 * 60 * 60
MAX_INTAKES = 100
MAX_ACTIVE_JOBS = 2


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
                 max_active: int = MAX_ACTIVE_JOBS):
        self.ttl = ttl
        self.max_active = max_active
        self._jobs: dict[str, AnalysisJob] = {}

    def _purge(self):
        now = time.monotonic()
        for key in [k for k, j in self._jobs.items()
                    if now - j.created > self.ttl and j.status in ("done", "failed")]:
            del self._jobs[key]

    def get(self, job_id: str) -> AnalysisJob | None:
        return self._jobs.get(job_id)

    def start(self, intake_id: str, stored: StoredIntake, runner) -> AnalysisJob:
        """
        One job per intake (a repeated request returns the same job).
        `runner(job, stored)` is the coroutine that does the work.
        """
        self._purge()
        for job in self._jobs.values():
            if job.intake_id == intake_id and job.status != "failed":
                return job
        active = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
        if active >= self.max_active:
            raise JobBusy()
        job = AnalysisJob(job_id=uuid.uuid4().hex, intake_id=intake_id)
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


async def run_agent2(job: AnalysisJob, stored: StoredIntake, *, limiter=None,
                     repository=None, chat=None) -> None:
    """Agent 2 input (existing contract) -> analysis, with progress."""
    from app.agents import legal_analysis
    from app.services.review_pipeline import prepare_legal_analysis_input

    job.status = "running"
    data = await prepare_legal_analysis_input(
        stored.intake, stored.agreement_text,
        mode=legal_analysis.agent2_evidence_mode(),
        limiter=limiter, repository=repository)
    job.analysis_input = data
    job.total = len(data.clauses)

    def progress(done, total):
        job.done, job.total = done, total

    job.result = await legal_analysis.analyse_agreement(
        data, limiter=limiter, chat=chat, progress=progress)
