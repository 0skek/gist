from __future__ import annotations

import os
from celery import Celery


def _build_celery() -> Celery:
    broker_url = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    backend_url = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")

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

