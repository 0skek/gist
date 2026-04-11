from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc

from .config import settings
from .db import SessionLocal, Job, init_db
from .job_logs import append_job_log, read_job_logs
from .local_llm import _derive_topic_timeline
from .processing import process_job
from .schemas import JobCreateResponse, JobStatusResponse
from .storage import job_paths

_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
_logger = logging.getLogger(__name__)


def _build_cors_settings() -> dict[str, Any]:
    return {
        "allow_origins": list(settings.cors_origins),
        "allow_credentials": True,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }


def _require_admin_access() -> None:
    if not settings.enable_admin_db:
        raise HTTPException(status_code=404, detail="Not found")


def _read_json_file(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_app() -> FastAPI:
    init_db()
    app = FastAPI(title="Local Meeting Intelligence", version="0.1.0")

    app.add_middleware(CORSMiddleware, **_build_cors_settings())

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
        filename = file.filename or ""
        content_type = (file.content_type or "").lower()
        if not filename.lower().endswith(".mp4") and content_type not in {"video/mp4", "application/mp4"}:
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
                original_filename=filename,
                artifact_dir=paths.job_dir,
            )
            db.add(job)
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

        append_job_log(job_id, "Upload accepted", status="PENDING", stage="upload", progress_percent=0)

        # Save upload (quality-first: store raw input deterministically).
        dst = paths.input_video_path
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            with open(dst, "wb") as out_f:
                shutil.copyfileobj(file.file, out_f)
            append_job_log(job_id, "Upload persisted to storage", status="PENDING", stage="upload", progress_percent=0)
        except Exception:
            shutil.rmtree(paths.job_dir, ignore_errors=True)
            raise
        finally:
            file.file.close()

        # Enqueue async processing.
        try:
            process_job.delay(job_id)
            append_job_log(job_id, "Job enqueued", status="PENDING", stage="queued", progress_percent=0)
        except Exception as exc:
            _logger.error("Failed to enqueue job %s: %s", job_id, exc, exc_info=True)
            append_job_log(job_id, f"Failed to enqueue job: {str(exc)}", level="ERROR", status="FAILED", stage="failed", progress_percent=100)
            db = SessionLocal()
            try:
                job = db.get(Job, job_id)
                if job is not None:
                    db.delete(job)
                    db.commit()
            finally:
                db.close()
            shutil.rmtree(paths.job_dir, ignore_errors=True)
            raise HTTPException(status_code=503, detail="Job queue is unavailable. Please try again.")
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

    @app.get("/api/jobs/{job_id}/logs")
    def get_job_logs(job_id: str, limit: int = 300) -> Any:
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            safe_limit = max(1, min(int(limit), 1000))
            logs = read_job_logs(job_id, limit=safe_limit)
            return {"job_id": job_id, "logs": logs}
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
            report = _read_json_file(job.report_json_path)
            if isinstance(report, dict):
                report["topic_timeline"] = _derive_topic_timeline(report)
            return report
        finally:
            db.close()

    @app.get("/api/jobs/{job_id}/video")
    def get_video(job_id: str):
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            video_path = job_paths(job_id).input_video_path
            if not os.path.exists(video_path):
                raise HTTPException(status_code=404, detail="Video not found")
            return FileResponse(video_path, media_type="video/mp4")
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
        _require_admin_access()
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

                # Keep admin responses bounded even when the DB grows.
                row_cursor = conn.execute(f'SELECT * FROM "{tname}" ORDER BY rowid DESC LIMIT 200')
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
        _require_admin_access()
        html_path = _FRONTEND_DIR / "db.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="DB viewer page not found")
        return FileResponse(str(html_path), media_type="text/html")

    # Serve frontend static files (must be last so API routes take priority).
    if _FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
