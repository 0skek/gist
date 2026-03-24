from __future__ import annotations

import logging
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
            return f"Speaker {int(label.split('_', 1)[1]) + 1}"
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


def _find_speaker_for_time(t_start: float, t_end: float, diar_segments: list[DiarizationSegment]) -> str:
    """Find the diarization speaker with maximum overlap for a given time range."""
    best_speaker = "Speaker 1"
    best_overlap = 0.0
    for d in diar_segments:
        overlap = min(t_end, d.end) - max(t_start, d.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = d.speaker
    return best_speaker if best_overlap > 0 else "Speaker 1"


def merge_words_with_diarization(
    words: list[Any],
    diar_segments: list[DiarizationSegment],
) -> list[dict]:
    """
    Assign each individual WORD to its diarization speaker, then rebuild
    clean segments by grouping consecutive same-speaker words.
    
    This is far more accurate than segment-level merge because a single
    Whisper segment can span two speakers — word-level ensures the split
    happens at the exact word boundary.
    """
    logger = logging.getLogger(__name__)
    if not words:
        return []

    # Step 1: Tag each word with its speaker
    tagged_words: list[dict] = []
    for w in words:
        speaker = _find_speaker_for_time(float(w.start), float(w.end), diar_segments)
        tagged_words.append({
            "start": float(w.start),
            "end": float(w.end),
            "word": w.word,
            "probability": float(w.probability),
            "speaker": speaker,
        })

    # Step 2: Group consecutive words from the same speaker into segments
    segments: list[dict] = []
    current: dict | None = None

    for tw in tagged_words:
        if current is None or tw["speaker"] != current["speaker"]:
            # Start a new segment
            if current is not None:
                segments.append(current)
            current = {
                "start": tw["start"],
                "end": tw["end"],
                "speaker": tw["speaker"],
                "text": tw["word"],
                "words": [tw],
            }
        else:
            # Continue current segment
            current["end"] = tw["end"]
            current["text"] += " " + tw["word"]
            current["words"].append(tw)

    if current is not None:
        segments.append(current)

    unique_speakers = len({s["speaker"] for s in segments})
    logger.info(
        f"Word-level diarization merge: {len(words)} words → "
        f"{len(segments)} segments, {unique_speakers} speakers"
    )
    return segments


def merge_transcript_with_diarization(
    transcript_segments: list[Any],
    diar_segments: list[DiarizationSegment],
) -> list[dict]:
    """
    Segment-level fallback: assign each Whisper segment to the diarization
    speaker with maximum overlap.
    """
    merged: list[dict] = []

    for seg in transcript_segments:
        s0, s1 = float(seg.start), float(seg.end)
        speaker = _find_speaker_for_time(s0, s1, diar_segments)

        merged.append(
            {
                "start": s0,
                "end": s1,
                "speaker": speaker,
                "text": str(seg.text),
            }
        )

    return merged


