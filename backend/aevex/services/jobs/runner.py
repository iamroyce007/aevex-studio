"""Job execution with stage/progress reporting and cooperative cancellation."""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy.orm import Session

from aevex.core.config import get_settings
from aevex.core.db import session_scope, utcnow
from aevex.models import Job

log = logging.getLogger("aevex.jobs")

HANDLERS: dict[str, Callable[["JobContext"], dict | None]] = {}
QUEUES: dict[str, str] = {}
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


class JobCancelled(Exception):
    pass


def job_handler(kind: str, queue: str = "media"):
    def deco(fn):
        HANDLERS[kind] = fn
        QUEUES[kind] = queue
        return fn

    return deco


class JobContext:
    """Passed to handlers. Progress writes are throttled; cancellation is checked on every report."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        with session_scope() as db:
            job = db.get(Job, job_id)
            assert job is not None
            self.kind = job.kind
            self.params = dict(job.params or {})
            self.project_id = job.project_id
            self.character_id = job.character_id
            self.user_id = job.created_by
        self._last_write = 0.0
        self._stage = ""
        self._stage_span = (0.0, 1.0)

    def stage(self, name: str, start: float, end: float) -> None:
        """Declare a stage occupying [start, end] of overall progress."""
        self._stage = name
        self._stage_span = (start, end)
        self.progress(0.0, force=True)

    def progress(self, fraction: float, message: str = "", *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_write < 0.5:
            return
        self._last_write = now
        a, b = self._stage_span
        overall = a + (b - a) * max(0.0, min(1.0, fraction))
        with session_scope() as db:
            job = db.get(Job, self.job_id)
            if job is None:
                raise JobCancelled()
            if job.cancel_requested:
                raise JobCancelled()
            job.progress = round(overall, 4)
            job.stage = self._stage
            if message:
                job.message = message

    def check_cancel(self) -> None:
        with session_scope() as db:
            job = db.get(Job, self.job_id)
            if job is None or job.cancel_requested:
                raise JobCancelled()

    def cancel_requested(self) -> bool:
        try:
            self.check_cancel()
            return False
        except JobCancelled:
            return True


def create_job(db: Session, kind: str, *, params: dict | None = None, project_id: str | None = None,
               character_id: str | None = None, user_id: str | None = None) -> Job:
    if kind not in HANDLERS:
        raise ValueError(f"unknown job kind '{kind}'")
    job = Job(kind=kind, params=params or {}, project_id=project_id, character_id=character_id, created_by=user_id)
    db.add(job)
    db.commit()
    return job


def run_job(job_id: str) -> None:
    """Execute a job synchronously (called by the Celery task or the thread pool)."""
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None or job.status not in ("queued",):
            return
        if job.cancel_requested:
            job.status = "cancelled"
            job.finished_at = utcnow()
            return
        job.status = "running"
        job.started_at = utcnow()
        kind = job.kind
    handler = HANDLERS[kind]
    try:
        ctx = JobContext(job_id)
        result = handler(ctx) or {}
        with session_scope() as db:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "succeeded"
                job.progress = 1.0
                job.result = result
                job.finished_at = utcnow()
    except JobCancelled:
        with session_scope() as db:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "cancelled"
                job.finished_at = utcnow()
                job.message = "cancelled by user"
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded on the job
        log.exception("job %s (%s) failed", job_id, kind)
        with session_scope() as db:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.message = traceback.format_exc(limit=3)[-2000:]
                job.finished_at = utcnow()


def _thread_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="aevex-job")
        return _executor


def enqueue(job: Job) -> None:
    if get_settings().job_backend == "celery":
        from aevex.services.jobs.celery_app import run_job_task

        res = run_job_task.apply_async(args=[job.id], queue=QUEUES.get(job.kind, "media"))
        with session_scope() as db:
            j = db.get(Job, job.id)
            if j is not None:
                j.task_id = res.id
    else:
        _thread_executor().submit(run_job, job.id)


def supersede(db: Session, *, kind: str, project_id: str, reason: str) -> list[str]:
    """Cancel this project's queued and running jobs of ``kind`` (a newer request replaces them)."""
    ids = []
    for job in db.query(Job).filter(Job.kind == kind, Job.project_id == project_id, Job.status.in_(("queued", "running"))):
        request_cancel(db, job, commit=False)
        job.message = reason
        ids.append(job.id)
    db.commit()
    return ids


_recovered = False


def recover_interrupted(*, force: bool = False) -> int:
    """In-process (thread) jobs do not survive a restart: record the ones that were cut off as failed.
    Runs once per process (later app instances in the same process share its live thread pool)."""
    global _recovered
    if get_settings().job_backend == "celery" or (_recovered and not force):
        return 0
    _recovered = True
    n = 0
    with session_scope() as db:
        for job in db.query(Job).filter(Job.status.in_(("queued", "running"))):
            job.status = "failed"
            job.error = "Interrupted: the server restarted before this job finished. Start it again."
            job.finished_at = utcnow()
            n += 1
            if job.kind in ("ingest", "analyze") and job.project_id:
                # the project would otherwise say "analyzing" forever, with no way to retry
                from aevex.models import Project

                project = db.get(Project, job.project_id)
                if project is not None and project.status in ("queued", "ingesting", "analyzing"):
                    project.status = "error"
    if n:
        log.warning("marked %d interrupted job(s) as failed", n)
    return n


def request_cancel(db: Session, job: Job, *, commit: bool = True) -> Job:
    job.cancel_requested = True
    if job.status == "queued":
        job.status = "cancelled"
        job.finished_at = utcnow()
        if job.task_id and get_settings().job_backend == "celery":
            from aevex.services.jobs.celery_app import celery_app

            celery_app.control.revoke(job.task_id)
    if commit:
        db.commit()
    return job


def wait_for(job_id: str, timeout: float = 600.0) -> Job:
    """Testing/CLI helper: block until a job reaches a terminal state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with session_scope() as db:
            job = db.get(Job, job_id)
            if job and job.status in ("succeeded", "failed", "cancelled"):
                db.expunge(job)
                return job
        time.sleep(0.2)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")
