from __future__ import annotations

import logging
import os
import re
import subprocess
from dataclasses import dataclass

from .config import settings


_SHOWINFO_PTS_RE = re.compile(r"n:\s*(\d+).*?pts_time:\s*([0-9.]+)")


def _run(cmd: list[str], *, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr[-4000:]}")
    return proc


def probe_duration_sec(input_video_path: str) -> float:
    proc = _run(
        [
            settings.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            input_video_path,
        ]
    )
    return float(proc.stdout.strip())


@dataclass(frozen=True)
class PreprocessOutput:
    duration_sec: float
    keyframes: list[dict]  # [{frame_index, t_sec, frame_path}, ...]


def extract_audio_and_keyframes(input_video_path: str, *, frames_dir: str) -> PreprocessOutput:
    duration_sec = probe_duration_sec(input_video_path)

    # Extract 1 frame every N seconds and report timestamps via showinfo parsing.
    # We downscale height for speed; quality remains sufficient for slide/OCR.
    interval = settings.keyframe_interval_sec
    showinfo_expr = f"fps=1/{interval},scale=-1:{settings.keyframe_max_height},showinfo"
    pattern = os.path.join(frames_dir, "frame_%06d.jpg")

    cmd = [
        settings.ffmpeg_bin,
        "-y",
        "-i",
        input_video_path,
        "-an",
        "-vf",
        showinfo_expr,
        "-vsync",
        "vfr",
        "-q:v",
        "2",
        pattern,
    ]

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg keyframe extraction failed ({proc.returncode})\nSTDERR:\n{proc.stderr[-4000:]}"
        )

    frame_entries: list[tuple[int, float]] = []
    for line in proc.stderr.splitlines():
        m = _SHOWINFO_PTS_RE.search(line)
        if not m:
            continue
        frame_entries.append((int(m.group(1)), float(m.group(2))))

    # The showinfo parser provides frame indices in order; map to file paths.
    keyframes: list[dict] = []
    for frame_index, t_sec in frame_entries:
        frame_path = os.path.join(frames_dir, f"frame_{frame_index:06d}.jpg")
        if os.path.exists(frame_path):
            keyframes.append(
                {
                    "frame_index": frame_index,
                    "t_sec": t_sec,
                    "frame_path": frame_path,
                }
            )

    # Extract audio to 16kHz mono WAV for Whisper/diarization.
    audio_out = os.path.join(os.path.dirname(frames_dir), "artifacts", "audio.wav")
    os.makedirs(os.path.dirname(audio_out), exist_ok=True)

    # Check if video has an audio stream.
    has_audio = _has_audio_stream(input_video_path)
    if has_audio:
        _run(
            [
                settings.ffmpeg_bin,
                "-y",
                "-i",
                input_video_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                audio_out,
            ]
        )
    else:
        # Generate a silent WAV so the rest of the pipeline can proceed.
        _run(
            [
                settings.ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r=16000:cl=mono",
                "-t",
                str(duration_sec),
                "-c:a",
                "pcm_s16le",
                audio_out,
            ]
        )

    logger = logging.getLogger(__name__)
    logger.info(f"ffmpeg_utils extraction complete. audio extracted={has_audio}, keyframes={len(keyframes)}, duration={duration_sec}")

    return PreprocessOutput(duration_sec=duration_sec, keyframes=keyframes)


def _has_audio_stream(video_path: str) -> bool:
    """Check if a video file contains at least one audio stream."""
    try:
        proc = _run(
            [
                settings.ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                video_path,
            ]
        )
        return bool(proc.stdout.strip())
    except Exception:
        return False

