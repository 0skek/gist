from __future__ import annotations

from pydantic import BaseModel


class JobCreateResponse(BaseModel):
    job_id: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    stage: str
    progress_percent: int
    original_filename: str | None = None
    error_message: str | None = None

