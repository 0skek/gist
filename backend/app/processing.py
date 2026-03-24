from __future__ import annotations

import json
import logging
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
from .ocr_utils import extract_screen_texts
from .transcription import transcribe
from .diarization import diarize, merge_transcript_with_diarization, merge_words_with_diarization
from .speaker_detect import assign_speakers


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
    Sequential pipeline:
    1) FFmpeg keyframes + audio
    2) Whisper transcription (word-level timestamps)
    3) PyAnnote diarization (word-level merge) + fallback speaker detection
    4) Visual screen timeline + OCR
    5) Fusion + structured report (local LLM or fallback)
    """
    session = SessionLocal()
    logger = logging.getLogger(__name__)
    logger.info(f"Starting process_job for job_id={job_id}")
    try:
        job = session.get(Job, job_id)
        if not job:
            raise RuntimeError(f"Job not found: {job_id}")

        input_path = job_paths(job_id).input_video_path
        if not os.path.exists(input_path):
            raise RuntimeError(f"Input video not found: {input_path}")

        # ── Stage 1: Preprocess ──────────────────────────────────────
        _set_job(session, job, status="RUNNING", stage="preprocess", progress_percent=5)

        preprocess = extract_audio_and_keyframes(input_path, frames_dir=job_paths(job_id).frames_dir)
        duration_sec = float(preprocess.duration_sec)
        logger.info(f"[{job_id}] Preprocess complete. Duration: {duration_sec}s, Keyframes extracted: {len(preprocess.keyframes)}")

        # ── Stage 2: Transcribe (now with word-level timestamps) ─────
        _set_job(session, job, stage="transcribe", progress_percent=25)
        transcription_result = transcribe(job_paths(job_id).audio_wav_path)
        transcript_segments = transcription_result.segments
        transcript_words = transcription_result.words
        logger.info(f"[{job_id}] Transcription complete. {len(transcript_segments)} segments, {len(transcript_words)} words")

        # ── Stage 3: Diarize + Speaker Attribution ───────────────────
        _set_job(session, job, stage="diarize", progress_percent=45)
        transcript_speaker_tagged: list[dict]
        diarization_worked = False
        
        try:
            diar_segments = diarize(job_paths(job_id).audio_wav_path)
            
            # Word-level merge: assign each word individually to its speaker
            if transcript_words:
                transcript_speaker_tagged = merge_words_with_diarization(transcript_words, diar_segments)
                logger.info(f"[{job_id}] Word-level diarization merge succeeded.")
            else:
                # Fallback to segment-level if no word data
                transcript_speaker_tagged = merge_transcript_with_diarization(transcript_segments, diar_segments)
                logger.info(f"[{job_id}] Segment-level diarization merge (no word data).")
            
            diarization_worked = True
        except Exception as e:
            logger.warning(f"[{job_id}] PyAnnote diarization failed ({e}). Using gap-based speaker detection.")
            # Convert to dict format for speaker detection
            transcript_speaker_tagged = [
                {"start": float(seg.start), "end": float(seg.end), "speaker": "Speaker 1", "text": seg.text}
                for seg in transcript_segments
            ]
        
        # If diarization failed or only produced 1 speaker, use gap-based detection
        transcript_speaker_tagged = assign_speakers(transcript_speaker_tagged, diarization_worked=diarization_worked)
        
        unique_speakers = len({seg.get("speaker") for seg in transcript_speaker_tagged})
        logger.info(f"[{job_id}] Speaker tagging complete. {len(transcript_speaker_tagged)} segments, {unique_speakers} unique speakers.")

        transcript_speaker_tagged.sort(key=lambda s: float(s.get("start", 0.0)))

        # Temporal alignment to the screen keyframes.
        keyframes_slice = preprocess.keyframes[:2000]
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
        for seg in transcript_speaker_tagged:
            seg_t = float(seg.get("start", 0.0))
            nearest = min(screen_timeline, key=lambda ev: abs(float(ev["t_sec"]) - seg_t))
            seg["screen_state_id"] = nearest["screen_state_id"]
            seg["screen_state_t_sec"] = float(nearest["t_sec"])
            
        logger.info(f"[{job_id}] Screen timeline generated. Entries count: {len(screen_timeline)}")

        transcript_path = path_for_transcript(job_id)
        _write_json(transcript_path, transcript_speaker_tagged)
        job.transcript_json_path = transcript_path
        session.commit()

        # ── Stage 4: OCR ─────────────────────────────────────────────
        _set_job(session, job, stage="screen_timeline_ocr", progress_percent=60)
        
        logger.info(f"[{job_id}] Running OCR to find participant names...")
        screen_texts = extract_screen_texts(preprocess.keyframes)
        
        screen_path = path_for_screen_timeline(job_id)
        _write_json(screen_path, screen_timeline)
        job.screen_timeline_json_path = screen_path
        session.commit()

        # ── Stage 5: Fusion Report ───────────────────────────────────
        _set_job(session, job, stage="fusion_report", progress_percent=80)
        report = generate_report(
            transcript_speaker_tagged=transcript_speaker_tagged,
            screen_timeline=screen_timeline,
            screen_texts=screen_texts,
            duration_sec=duration_sec,
            original_filename=job.original_filename,
        )
        logger.info(f"[{job_id}] Report generated. Keys: {list(report.keys())}")
        if not any(report.values()):
            logger.warning(f"[{job_id}] Generated report appears to be empty or all nulls/falsy!")
        report_path = path_for_report(job_id)
        _write_json(report_path, report)
        job.report_json_path = report_path

        _set_job(session, job, status="SUCCEEDED", stage="done", progress_percent=100)
        logger.info(f"[{job_id}] process_job SUCCEEDED.")
        return report

    except Exception as e:
        logger.error(f"[{job_id}] process_job FAILED: {str(e)}", exc_info=True)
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


