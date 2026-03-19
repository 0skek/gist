from __future__ import annotations

from dataclasses import dataclass

from faster_whisper import WhisperModel

from .config import settings


@dataclass(frozen=True)
class WhisperSegment:
    start: float
    end: float
    text: str


def transcribe(audio_wav_path: str) -> list[WhisperSegment]:
    model = WhisperModel(
        settings.whisper_model,
        device="cuda" if settings.whisper_compute_type == "float16" else "cpu",
        compute_type=settings.whisper_compute_type,
    )

    segments, _info = model.transcribe(
        audio_wav_path,
        language=settings.whisper_language,
        beam_size=settings.whisper_beam_size,
        temperature=settings.whisper_temperature,
        vad_filter=True,
        word_timestamps=False,
    )

    out: list[WhisperSegment] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        out.append(WhisperSegment(start=float(seg.start), end=float(seg.end), text=text))
    return out

