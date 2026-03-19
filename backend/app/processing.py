from __future__ import annotations

import json
import os
from typing import Any

from celery import states

from .celery_app import celery_app
from .db import SessionLocal, Job
from .ffmpeg_utils import extract_audio_and_keyframes
from .local_llm import generate_report
from .storage import (
    job_paths,
    path_for_report,
    path_for_screen_timeline,
    path_for_transcript,
)
from .transcription import transcribe
from .diarization import diarize, merge_transcript_with_diarization


def _set_job(session: Any, job: Job, *, status: str | None = None, stage: str | None = None, progress_percent: int | None = None, error_message: str | None = None) -> None:
    if status is not None:
        job.status = status
    if stage is not None:
        job.stage = stage
    if progress_percent is not None:
        job.progress_percent = int(progress_percent)
    if error_message is not None:
        job.error_message = error_message
    session.add(job)
    session.commit()


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


@celery_app.task(bind=True)
def process_job(self, job_id: str) -> dict:
    """
    Sequential pipelines:
    1) FFmpeg keyframes + audio
    2) Whisper transcription + optional PyAnnote diarization
    3) Visual screen timeline (stub for now)
    4) Fusion + structured report (local LLM or fallback)
    """
    session = SessionLocal()
    try:
        job = session.get(Job, job_id)
        if not job:
            raise RuntimeError(f"Job not found: {job_id}")

        input_path = job_paths(job_id).input_video_path
        if not os.path.exists(input_path):
            raise RuntimeError(f"Input video not found: {input_path}")

        _set_job(session, job, status="RUNNING", stage="preprocess", progress_percent=5)

        preprocess = extract_audio_and_keyframes(input_path, frames_dir=job_paths(job_id).frames_dir)
        duration_sec = float(preprocess.duration_sec)

        _set_job(session, job, stage="transcribe", progress_percent=25)
        transcript_segments = transcribe(job_paths(job_id).audio_wav_path)

        _set_job(session, job, stage="diarize_optional", progress_percent=45)
        transcript_speaker_tagged: list[dict]
        try:
            diar_segments = diarize(job_paths(job_id).audio_wav_path)
            transcript_speaker_tagged = merge_transcript_with_diarization(transcript_segments, diar_segments)
        except Exception as e:
            # Quality-first: keep running even if diarization fails (still return usable report).
            transcript_speaker_tagged = [
                {"start": float(seg.start), "end": float(seg.end), "speaker": "Speaker 1", "text": seg.text}
                for seg in transcript_segments
            ]

        transcript_path = path_for_transcript(job_id)
        _write_json(transcript_path, transcript_speaker_tagged)
        job.transcript_json_path = transcript_path
        session.commit()

        _set_job(session, job, stage="screen_timeline_stub", progress_percent=60)
        # Stub screen timeline: use keyframe timestamps, but leave screen_state unextracted.
        screen_timeline = [
            {"t_sec": float(kf["t_sec"]), "screen_state": None, "evidence": None}
            for kf in preprocess.keyframes[:2000]
        ]
        screen_path = path_for_screen_timeline(job_id)
        _write_json(screen_path, screen_timeline)
        job.screen_timeline_json_path = screen_path
        session.commit()

        _set_job(session, job, stage="fusion_report", progress_percent=80)
        report = generate_report(
            transcript_speaker_tagged=transcript_speaker_tagged,
            screen_timeline=screen_timeline,
            duration_sec=duration_sec,
        )
        report_path = path_for_report(job_id)
        _write_json(report_path, report)
        job.report_json_path = report_path

        _set_job(session, job, status="SUCCEEDED", stage="done", progress_percent=100)
        return report

    except Exception as e:
        if "job" in locals() and job is not None:
            _set_job(
                session,
                job,
                status="FAILED",
                stage="failed",
                progress_percent=100,
                error_message=str(e),
            )
        self.update_state(state=states.FAILURE, meta={"error": str(e)})
        raise
    finally:
        session.close()

