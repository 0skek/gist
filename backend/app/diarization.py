from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pyannote.audio import Pipeline

from .config import settings


@dataclass(frozen=True)
class DiarizationSegment:
    start: float
    end: float
    speaker: str


def _label_to_speaker(label: str) -> str:
    # Normalize typical labels like "SPEAKER_00" -> "Speaker 1"
    if label.startswith("SPEAKER_"):
        try:
            return f"Speaker {int(label.split("_", 1)[1]) + 1}"
        except Exception:
            return "Speaker 1"
    return str(label)


def diarize(audio_wav_path: str) -> list[DiarizationSegment]:
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is required for PyAnnote diarization.")

    pipeline = Pipeline.from_pretrained(settings.diarization_model, use_auth_token=settings.hf_token)
    diarization = pipeline(audio_wav_path)

    out: list[DiarizationSegment] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        out.append(
            DiarizationSegment(
                start=float(turn.start),
                end=float(turn.end),
                speaker=_label_to_speaker(str(speaker)),
            )
        )
    return out


def merge_transcript_with_diarization(
    transcript_segments: list[Any],
    diar_segments: list[DiarizationSegment],
) -> list[dict]:
    """
    Assign each Whisper segment to the diarization speaker with maximum overlap.
    This is robust to small mismatches between models' segmentation boundaries.
    """
    merged: list[dict] = []

    for seg in transcript_segments:
        s0, s1 = float(seg.start), float(seg.end)
        best_speaker = "Speaker 1"
        best_overlap = 0.0

        for d in diar_segments:
            overlap = min(s1, d.end) - max(s0, d.start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = d.speaker

        merged.append(
            {
                "start": s0,
                "end": s1,
                "speaker": best_speaker if best_overlap > 0 else "Speaker 1",
                "text": str(seg.text),
            }
        )

    return merged

