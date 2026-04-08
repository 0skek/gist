from __future__ import annotations

from bisect import bisect_left
import json
import logging
import os
from typing import Any

from celery import states

from .celery_app import celery_app
from .db import SessionLocal, Job
from .storage import job_paths, path_for_report, path_for_screen_timeline, path_for_screen_texts, path_for_transcript


_MAX_SCREEN_TIMELINE_KEYFRAMES = 2000

_PROGRESS_PREPROCESS = 5
_PROGRESS_TRANSCRIBE = 40
_PROGRESS_DIARIZE = 70
_PROGRESS_OCR = 82
_PROGRESS_REPORT = 92
_PROGRESS_DONE = 100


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


def _reload_job(session: Any, job_id: str) -> Job:
    """Refresh session state for long-running tasks and re-fetch the job row."""
    session.expire_all()
    job = session.get(Job, job_id)
    if not job:
        raise RuntimeError(f"Job not found: {job_id}")
    return job


def _attach_nearest_keyframe_refs(transcript_segments: list[dict], screen_timeline: list[dict]) -> None:
    """Attach nearest keyframe reference to each transcript segment in O(N log M)."""
    if not transcript_segments or not screen_timeline:
        return

    t_values = [float(ev.get("t_sec", 0.0)) for ev in screen_timeline]

    for seg in transcript_segments:
        seg_t = float(seg.get("start", 0.0))
        pos = bisect_left(t_values, seg_t)

        if pos <= 0:
            nearest = screen_timeline[0]
        elif pos >= len(screen_timeline):
            nearest = screen_timeline[-1]
        else:
            left = screen_timeline[pos - 1]
            right = screen_timeline[pos]
            nearest = left if abs(float(left["t_sec"]) - seg_t) <= abs(float(right["t_sec"]) - seg_t) else right

        seg["screen_state_id"] = nearest["screen_state_id"]
        seg["screen_state_t_sec"] = float(nearest["t_sec"])


@celery_app.task(bind=True)
def process_job(self, job_id: str) -> dict:
    """
    Sequential pipeline:
    1) FFmpeg keyframes + audio
    2) Whisper transcription (word-level timestamps)
    3) PyAnnote diarization (word-level merge) + fallback speaker detection
    4) Visual screen timeline + OCR
    5) Fusion + structured report (local LLM or fallback)
    """
    session = SessionLocal()
    logger = logging.getLogger(__name__)
    job: Job | None = None
    logger.info("Starting process_job for job_id=%s", job_id)
    try:
        from .diarization import diarize, merge_transcript_with_diarization, merge_words_with_diarization
        from .ffmpeg_utils import extract_audio_and_keyframes
        from .local_llm import generate_report
        from .ocr_utils import extract_screen_texts
        from .speaker_detect import assign_speakers
        from .transcription import transcribe

        job = session.get(Job, job_id)
        if not job:
            raise RuntimeError(f"Job not found: {job_id}")

        input_path = job_paths(job_id).input_video_path
        if not os.path.exists(input_path):
            raise RuntimeError(f"Input video not found: {input_path}")

        # ── Stage 1: Preprocess ──────────────────────────────────────
        _set_job(session, job, status="RUNNING", stage="preprocess", progress_percent=_PROGRESS_PREPROCESS)

        preprocess = extract_audio_and_keyframes(input_path, frames_dir=job_paths(job_id).frames_dir)
        duration_sec = float(preprocess.duration_sec)
        logger.info("[%s] Preprocess complete. Duration: %ss, Keyframes extracted: %s", job_id, duration_sec, len(preprocess.keyframes))
        job = _reload_job(session, job_id)

        # ── Stage 2: Transcribe (now with word-level timestamps) ─────
        _set_job(session, job, stage="transcribe", progress_percent=_PROGRESS_TRANSCRIBE)
        transcription_result = transcribe(job_paths(job_id).audio_wav_path)
        transcript_segments = transcription_result.segments
        transcript_words = transcription_result.words
        logger.info("[%s] Transcription complete. %s segments, %s words", job_id, len(transcript_segments), len(transcript_words))
        job = _reload_job(session, job_id)

        # ── Stage 3: Diarize + Speaker Attribution ───────────────────
        _set_job(session, job, stage="diarize", progress_percent=_PROGRESS_DIARIZE)
        transcript_speaker_tagged: list[dict]
        diarization_worked = False
        
        try:
            diar_segments = diarize(job_paths(job_id).audio_wav_path)
            
            # Word-level merge: assign each word individually to its speaker
            if transcript_words:
                transcript_speaker_tagged = merge_words_with_diarization(transcript_words, diar_segments)
                logger.info("[%s] Word-level diarization merge succeeded.", job_id)
            else:
                # Fallback to segment-level if no word data
                transcript_speaker_tagged = merge_transcript_with_diarization(transcript_segments, diar_segments)
                logger.info("[%s] Segment-level diarization merge (no word data).", job_id)
            
            diarization_worked = True
        except Exception as e:
            logger.warning("[%s] PyAnnote diarization failed (%s). Using gap-based speaker detection.", job_id, e)
            # Convert to dict format for speaker detection
            transcript_speaker_tagged = [
                {"start": float(seg.start), "end": float(seg.end), "speaker": "Speaker 1", "text": seg.text}
                for seg in transcript_segments
            ]

        diarization_speaker_count = len({seg.get("speaker") for seg in transcript_speaker_tagged})

        # Orchestrator decides: only run fallback/stabilization when needed.
        if diarization_worked and diarization_speaker_count > 1:
            transcript_speaker_tagged = assign_speakers(transcript_speaker_tagged, diarization_worked=True)
        else:
            transcript_speaker_tagged = assign_speakers(transcript_speaker_tagged, diarization_worked=False)
        
        unique_speakers = len({seg.get("speaker") for seg in transcript_speaker_tagged})
        logger.info("[%s] Speaker tagging complete. %s segments, %s unique speakers.", job_id, len(transcript_speaker_tagged), unique_speakers)

        transcript_speaker_tagged.sort(key=lambda s: float(s.get("start", 0.0)))

        # Temporal alignment to the screen keyframes.
        keyframes_slice = preprocess.keyframes[:_MAX_SCREEN_TIMELINE_KEYFRAMES]
        screen_timeline = [
            {
                "t_sec": float(kf["t_sec"]),
                "screen_state_id": f"keyframe_{int(kf.get('frame_index', idx)):06d}",
                "screen_state": None,
                "evidence": None,
            }
            for idx, kf in enumerate(keyframes_slice)
        ]
        screen_timeline.sort(key=lambda ev: float(ev.get("t_sec", 0.0)))
        _attach_nearest_keyframe_refs(transcript_speaker_tagged, screen_timeline)
            
        logger.info("[%s] Screen timeline generated. Entries count: %s", job_id, len(screen_timeline))

        transcript_path = path_for_transcript(job_id)
        _write_json(transcript_path, transcript_speaker_tagged)
        job.transcript_json_path = transcript_path
        session.commit()
        job = _reload_job(session, job_id)

        # ── Stage 4: OCR ─────────────────────────────────────────────
        _set_job(session, job, stage="screen_timeline_ocr", progress_percent=_PROGRESS_OCR)
        
        logger.info("[%s] Running OCR to find participant names...", job_id)
        screen_texts = extract_screen_texts(preprocess.keyframes)

        screen_texts_path = path_for_screen_texts(job_id)
        _write_json(screen_texts_path, screen_texts)
        logger.info("[%s] OCR complete. %s candidate names saved to %s", job_id, len(screen_texts), screen_texts_path)
        
        # Mark timeline artifact as finalized for downstream debugging/inspection.
        for ev in screen_timeline:
            if ev.get("screen_state") is None:
                ev["screen_state"] = "unknown"

        screen_path = path_for_screen_timeline(job_id)
        _write_json(screen_path, screen_timeline)
        job.screen_timeline_json_path = screen_path
        session.commit()
        job = _reload_job(session, job_id)

        # ── Stage 5: Fusion Report ───────────────────────────────────
        _set_job(session, job, stage="fusion_report", progress_percent=_PROGRESS_REPORT)
        report = generate_report(
            transcript_speaker_tagged=transcript_speaker_tagged,
            screen_timeline=screen_timeline,
            screen_texts=screen_texts,
            duration_sec=duration_sec,
            original_filename=job.original_filename or f"meeting_{job_id}",
        )
        logger.info("[%s] Report generated. Keys: %s", job_id, list(report.keys()))
        if not any(report.values()):
            logger.warning("[%s] Generated report appears to be empty or all nulls/falsy!", job_id)
        report_path = path_for_report(job_id)
        _write_json(report_path, report)
        job.report_json_path = report_path

        _set_job(session, job, status="SUCCEEDED", stage="done", progress_percent=_PROGRESS_DONE)
        logger.info("[%s] process_job SUCCEEDED.", job_id)
        return report

    except Exception as e:
        logger.error("[%s] process_job FAILED: %s", job_id, str(e), exc_info=True)
        if job is not None:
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


