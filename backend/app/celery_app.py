from __future__ import annotations

import os
from pathlib import Path

from celery import Celery
from dotenv import load_dotenv

# Load .env from project root (two levels up from this file).
_env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_env_path)


def _build_celery() -> Celery:
    broker_url = os.environ["CELERY_BROKER_URL"]
    backend_url = os.environ["CELERY_RESULT_BACKEND"]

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

