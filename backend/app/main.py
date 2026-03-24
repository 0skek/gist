from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any, List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc

from .celery_app import celery_app
from .db import SessionLocal, Job, init_db
from .schemas import JobCreateResponse, JobStatusResponse
from .storage import job_paths
from .processing import process_job

_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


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

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request as StarletteRequest

    class NoCacheHTMLMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: StarletteRequest, call_next):
            response = await call_next(request)
            if request.url.path == "/" or request.url.path.endswith(".html"):
                response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                response.headers["Pragma"] = "no-cache"
            return response

    app.add_middleware(NoCacheHTMLMiddleware)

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

    @app.get("/api/jobs", response_model=List[JobStatusResponse])
    def list_jobs() -> List[JobStatusResponse]:
        db = SessionLocal()
        try:
            jobs = db.query(Job).order_by(desc(Job.created_at)).limit(50).all()
            return [
                JobStatusResponse(
                    job_id=j.id,
                    status=j.status,
                    stage=j.stage,
                    progress_percent=j.progress_percent,
                    original_filename=j.original_filename,
                    error_message=j.error_message,
                )
                for j in jobs
            ]
        finally:
            db.close()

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

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            artifact_dir = job.artifact_dir
            db.delete(job)
            db.commit()
            # Clean up files on disk.
            if artifact_dir and os.path.isdir(artifact_dir):
                shutil.rmtree(artifact_dir, ignore_errors=True)
            return {"deleted": job_id}
        finally:
            db.close()

    # ── Admin: Database Viewer ──
    @app.get("/admin/db/api")
    def admin_db_api() -> Any:
        """Return all tables, rows, and stats from the SQLite database."""
        import sqlite3
        from .config import settings as _settings
        db_path = os.path.abspath(os.path.join(_settings.storage_root, "meetings.db"))

        if not os.path.exists(db_path):
            return {"tables": [], "total_rows": 0, "status_counts": {}, "db_size": "0 B"}

        # DB file size
        size_bytes = os.path.getsize(db_path)
        if size_bytes < 1024:
            db_size = f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            db_size = f"{size_bytes / 1024:.1f} KB"
        else:
            db_size = f"{size_bytes / (1024*1024):.1f} MB"

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            # Get table names
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            table_names = [row["name"] for row in cursor.fetchall()]

            tables = []
            total_rows = 0
            status_counts: dict[str, int] = {}

            for tname in table_names:
                # Get columns
                col_cursor = conn.execute(f"PRAGMA table_info('{tname}')")
                columns = [row["name"] for row in col_cursor.fetchall()]

                # Get all rows
                row_cursor = conn.execute(f"SELECT * FROM '{tname}' ORDER BY rowid DESC")
                rows = [dict(row) for row in row_cursor.fetchall()]
                total_rows += len(rows)

                tables.append({"name": tname, "columns": columns, "rows": rows})

                # Count statuses if this table has a 'status' column
                if "status" in columns:
                    for row in rows:
                        st = row.get("status", "UNKNOWN")
                        status_counts[st] = status_counts.get(st, 0) + 1

            return {
                "tables": tables,
                "total_rows": total_rows,
                "status_counts": status_counts,
                "db_size": db_size,
            }
        finally:
            conn.close()

    @app.get("/admin/db")
    def admin_db_page():
        """Serve the database viewer HTML page."""
        from fastapi.responses import FileResponse
        html_path = _FRONTEND_DIR / "db.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="DB viewer page not found")
        return FileResponse(str(html_path), media_type="text/html")

    # Serve frontend static files (must be last so API routes take priority).
    if _FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
