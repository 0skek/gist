from __future__ import annotations

import os
import shutil
import uuid
from typing import Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .celery_app import celery_app
from .db import SessionLocal, Job, init_db
from .schemas import JobCreateResponse, JobStatusResponse
from .storage import job_paths
from .processing import process_job


def create_app() -> FastAPI:
    init_db()
    app = FastAPI(title="Local Meeting Intelligence", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.post("/api/jobs", response_model=JobCreateResponse)
    async def create_job(file: UploadFile = File(...)) -> JobCreateResponse:
        if not file.filename or not file.filename.lower().endswith(".mp4"):
            raise HTTPException(status_code=400, detail="Please upload an .mp4 file.")

        job_id = str(uuid.uuid4())
        paths = job_paths(job_id)

        db = SessionLocal()
        try:
            job = Job(
                id=job_id,
                status="PENDING",
                stage="upload",
                progress_percent=0,
                original_filename=file.filename,
                artifact_dir=paths.job_dir,
            )
            db.add(job)
            db.commit()
        finally:
            db.close()

        # Save upload (quality-first: store raw input deterministically).
        dst = paths.input_video_path
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)

        # Enqueue async processing.
        process_job.delay(job_id)
        return JobCreateResponse(job_id=job_id)

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            return JobStatusResponse(
                job_id=job.id,
                status=job.status,
                stage=job.stage,
                progress_percent=job.progress_percent,
                original_filename=job.original_filename,
                error_message=job.error_message,
            )
        finally:
            db.close()

    @app.get("/api/jobs/{job_id}/report")
    def get_report(job_id: str) -> Any:
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if not job.report_json_path or not os.path.exists(job.report_json_path):
                raise HTTPException(status_code=404, detail="Report not ready")
            import json

            with open(job.report_json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        finally:
            db.close()

    return app


app = create_app()

