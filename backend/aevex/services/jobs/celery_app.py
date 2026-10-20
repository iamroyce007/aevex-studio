"""Celery application. Queues: media (CPU transcode), vision (GPU inference/render), audio, training."""

from __future__ import annotations

from celery import Celery

from aevex.core.config import get_settings

_s = get_settings()
celery_app = Celery("aevex", broker=_s.redis_url, backend=_s.redis_url)
celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_default_queue="media",
    task_track_started=True,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "retention-purge": {"task": "aevex.retention_purge", "schedule": 6 * 3600.0},
    },
)


@celery_app.task(name="aevex.run_job")
def run_job_task(job_id: str) -> None:
    from aevex.pipeline import register_all
    from aevex.services.jobs.runner import run_job

    register_all()
    run_job(job_id)


@celery_app.task(name="aevex.retention_purge")
def retention_purge_task() -> dict:
    from aevex.services.retention import purge_expired

    return purge_expired()
