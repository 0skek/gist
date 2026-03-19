from __future__ import annotations

# Import tasks so Celery registers them.
from .processing import process_job  # noqa: F401

from .celery_app import celery_app

__all__ = ["celery_app"]

