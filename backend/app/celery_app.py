from __future__ import annotations

from celery import Celery

from .config import settings


def _build_celery() -> Celery:
    broker_url = settings.celery_broker_url
    backend_url = settings.celery_result_backend

    app = Celery("meeting_intelligence", broker=broker_url, backend=backend_url)
    app.conf.update(
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_reject_on_worker_lost=True,
        task_default_queue="default",
        # Quality/safety: don't silently drop results; errors should propagate to job status.
        task_track_started=True,
    )
    return app


celery_app = _build_celery()

