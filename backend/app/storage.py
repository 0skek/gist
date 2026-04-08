from __future__ import annotations

import os
from dataclasses import dataclass

from .config import settings


@dataclass(frozen=True)
class JobPaths:
    job_dir: str
    media_dir: str
    frames_dir: str
    artifacts_dir: str

    input_video_path: str
    audio_wav_path: str


def job_paths(job_id: str) -> JobPaths:
    base_dir = os.path.abspath(settings.storage_root)
    job_dir = os.path.join(base_dir, "jobs", job_id)
    media_dir = os.path.join(job_dir, "media")
    frames_dir = os.path.join(job_dir, "frames")
    artifacts_dir = os.path.join(job_dir, "artifacts")

    os.makedirs(media_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    input_video_path = os.path.join(media_dir, "input.mp4")
    audio_wav_path = os.path.join(artifacts_dir, "audio.wav")

    return JobPaths(
        job_dir=job_dir,
        media_dir=media_dir,
        frames_dir=frames_dir,
        artifacts_dir=artifacts_dir,
        input_video_path=input_video_path,
        audio_wav_path=audio_wav_path,
    )


def path_for_transcript(job_id: str) -> str:
    return os.path.join(job_paths(job_id).artifacts_dir, "transcript_speaker_tagged.json")


def path_for_screen_timeline(job_id: str) -> str:
    return os.path.join(job_paths(job_id).artifacts_dir, "screen_timeline.json")


def path_for_screen_texts(job_id: str) -> str:
    return os.path.join(job_paths(job_id).artifacts_dir, "screen_texts.json")


def path_for_report(job_id: str) -> str:
    return os.path.join(job_paths(job_id).artifacts_dir, "report.json")

