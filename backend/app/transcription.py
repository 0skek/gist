from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .config import settings


@dataclass(frozen=True)
class WhisperSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class WordInfo:
    """Per-word timing and confidence from Whisper."""
    start: float
    end: float
    word: str
    probability: float  # 0.0–1.0 confidence


@dataclass(frozen=True)
class TranscriptionResult:
    """Full transcription output with both segment-level and word-level data."""
    segments: list[WhisperSegment]
    words: list[WordInfo]


# Meeting-context hint improves Whisper accuracy on conversational speech
_INITIAL_PROMPT = (
    "This is a meeting conversation between multiple participants. "
    "They discuss topics, make decisions, and assign action items."
)


def transcribe(audio_wav_path: str) -> TranscriptionResult:
    logger = logging.getLogger(__name__)
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError(
            "faster-whisper is unavailable or misconfigured. Check the Python environment and FFmpeg shared libraries."
        ) from exc

    device = "cuda" if settings.whisper_compute_type == "float16" else "cpu"
    try:
        model = WhisperModel(
            settings.whisper_model,
            device=device,
            compute_type=settings.whisper_compute_type,
        )
        logger.info(f"Whisper model loaded: {settings.whisper_model} on {device}")
    except Exception:
        # Quality-first but robust: if GPU compute isn't available, fall back to CPU.
        model = WhisperModel(
            settings.whisper_model,
            device="cpu",
            compute_type="int8",
        )
        logger.info(f"Whisper model loaded: {settings.whisper_model} on cpu (fallback)")

    segments_iter, info = model.transcribe(
        audio_wav_path,
        language=settings.whisper_language,
        beam_size=settings.whisper_beam_size,
        temperature=settings.whisper_temperature,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt=_INITIAL_PROMPT,
        vad_parameters=dict(
            min_silence_duration_ms=300,   # shorter silence = better meeting turn capture
            speech_pad_ms=200,             # pad around speech for cleaner boundaries
        ),
    )

    logger.info(f"Whisper detected language: {info.language} (prob={info.language_probability:.2f})")

    out_segments: list[WhisperSegment] = []
    out_words: list[WordInfo] = []

    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        out_segments.append(WhisperSegment(start=float(seg.start), end=float(seg.end), text=text))

        # Collect word-level data
        if seg.words:
            for w in seg.words:
                word_text = w.word.strip()
                if word_text:
                    out_words.append(WordInfo(
                        start=float(w.start),
                        end=float(w.end),
                        word=word_text,
                        probability=float(w.probability),
                    ))

    logger.info(f"Transcription complete: {len(out_segments)} segments, {len(out_words)} words")
    return TranscriptionResult(segments=out_segments, words=out_words)

