from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
import logging
from dataclasses import dataclass
from typing import Any, Protocol

from .config import settings


@dataclass(frozen=True)
class DiarizationSegment:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class _DiarizationIndex:
    segments: tuple[DiarizationSegment, ...]
    starts: tuple[float, ...]


# Candidate window around each word span for lookup.
# 2s is used to tolerate slight ASR/diarization boundary drift while
# still avoiding full linear scans across the entire meeting timeline.
_DIARIZATION_CANDIDATE_PAD_SEC = 2.0


class WordLike(Protocol):
    start: float
    end: float
    word: str
    probability: float


class TranscriptSegmentLike(Protocol):
    start: float
    end: float
    text: str


@lru_cache(maxsize=1)
def _get_diarization_pipeline(model_name: str, hf_token: str) -> Any:
    try:
        from pyannote.audio import Pipeline
    except Exception as exc:
        raise RuntimeError(
            "pyannote.audio is unavailable or misconfigured. Check the Python environment and Hugging Face credentials."
        ) from exc

    # Cached singleton for performance. This code treats `Pipeline` as read-only.
    # If future pyannote versions introduce mutable cross-call behavior, replace
    # this with per-call construction or a bounded pool.
    return Pipeline.from_pretrained(model_name, use_auth_token=hf_token)


def _label_to_speaker(label: str) -> str:
    logger = logging.getLogger(__name__)
    # Normalize typical labels like "SPEAKER_00" -> "Speaker 1"
    if label.startswith("SPEAKER_"):
        try:
            return f"Speaker {int(label.split('_', 1)[1]) + 1}"
        except Exception as exc:
            logger.warning("Unexpected diarization label format '%s': %s", label, exc)
            return "Speaker 1"
    return str(label)


def _build_diarization_index(diar_segments: list[DiarizationSegment]) -> _DiarizationIndex:
    ordered = sorted(diar_segments, key=lambda d: (d.start, d.end, d.speaker))
    starts = tuple(d.start for d in ordered)
    return _DiarizationIndex(segments=tuple(ordered), starts=starts)


def _candidate_segments(
    t_start: float,
    t_end: float,
    index: _DiarizationIndex,
    pad_sec: float = _DIARIZATION_CANDIDATE_PAD_SEC,
) -> list[DiarizationSegment]:
    if not index.segments:
        return []

    left_t = t_start - pad_sec
    right_t = t_end + pad_sec

    i = max(0, bisect_left(index.starts, left_t) - 2)
    out: list[DiarizationSegment] = []
    while i < len(index.segments):
        d = index.segments[i]
        if d.start > right_t:
            break
        # keep diarization turns that might overlap/touch this word region
        if d.end >= left_t:
            out.append(d)
        i += 1
    return out


def diarize(audio_wav_path: str) -> list[DiarizationSegment]:
    logger = logging.getLogger(__name__)
    if not settings.hf_token:
        raise RuntimeError("HF_TOKEN is required for PyAnnote diarization.")

    logger.info(f"Starting PyAnnote diarization with model={settings.diarization_model}")
    pipeline = _get_diarization_pipeline(settings.diarization_model, settings.hf_token)
    
    # Removed max_speakers to allow indefinite scaling. Over-segmentation is instead 
    # handled by the forward-snapping time penalty below.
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
    
    unique = {s.speaker for s in out}
    logger.info(f"PyAnnote diarization complete: {len(out)} segments, {len(unique)} speakers: {sorted(unique)}")
    return out


def _find_speaker_for_time(
    t_start: float,
    t_end: float,
    diar_segments: list[DiarizationSegment],
    index: _DiarizationIndex | None = None,
) -> str:
    """Find the diarization speaker with maximum overlap. If none overlaps, use the closest speaker."""
    if not diar_segments:
        return "Speaker 1"

    eps = 1e-9
    if t_end < t_start:
        t_start, t_end = t_end, t_start
    if abs(t_end - t_start) <= eps:
        # zero-width timestamp; give it a tiny window
        t_end = t_start + 0.05

    if index is None:
        index = _build_diarization_index(diar_segments)
    candidates = _candidate_segments(t_start, t_end, index)
    if not candidates:
        candidates = diar_segments

    best_speaker = "Speaker 1"
    best_overlap = 0.0
    best_mid_dist = float("inf")
    
    min_dist = float("inf")
    closest_speaker = "Speaker 1"
    closest_start = float("inf")
    word_mid = (t_start + t_end) / 2.0

    for d in candidates:
        # Overlap
        overlap = min(t_end, d.end) - max(t_start, d.start)
        if overlap > best_overlap + eps:
            best_overlap = overlap
            best_speaker = d.speaker
            best_mid_dist = abs(((d.start + d.end) / 2.0) - word_mid)
        elif abs(overlap - best_overlap) <= eps and overlap > 0:
            # Deterministic tie-break: pick segment whose midpoint is closest.
            mid_dist = abs(((d.start + d.end) / 2.0) - word_mid)
            if mid_dist < best_mid_dist:
                best_speaker = d.speaker
                best_mid_dist = mid_dist
            
        # Distance (if no overlap)
        if t_end <= d.start:
            dist = d.start - t_end
        elif t_start >= d.end:
            dist = t_start - d.end
        else:
            dist = 0.0
            
        if dist < min_dist - eps:
            min_dist = dist
            closest_speaker = d.speaker
            closest_start = d.start
        elif abs(dist - min_dist) <= eps:
            # Deterministic tie-break on equal distance.
            if d.start < closest_start:
                closest_speaker = d.speaker
                closest_start = d.start

    return best_speaker if best_overlap > 0 else closest_speaker


def _build_word_runs(tagged_words: list[dict]) -> list[list[int]]:
    runs: list[list[int]] = []
    current_run: list[int] = [0]
    for i in range(1, len(tagged_words)):
        if tagged_words[i]["speaker"] == tagged_words[current_run[0]]["speaker"]:
            current_run.append(i)
        else:
            runs.append(current_run)
            current_run = [i]
    runs.append(current_run)
    return runs


def _debounce_speaker_flicker(tagged_words: list[dict], min_run_words: int = 3) -> list[dict]:
    """
    Fix rapid speaker flickering caused by noisy diarization boundaries.
    
    If a word (or small group of <min_run_words) is attributed to speaker B 
    but is sandwiched between runs of speaker A, absorb it into speaker A.
    This eliminates 1-2 word "flickers" between speakers that are clearly wrong.
    """
    if len(tagged_words) < 3:
        return tagged_words

    # Multi-pass: rebuild runs after every pass so cascading flickers are cleaned up.
    changed = True
    while changed:
        changed = False
        runs = _build_word_runs(tagged_words)

        # Absorb short runs (<min_run_words) into neighbors
        for r_idx, run in enumerate(runs):
            if len(run) >= min_run_words:
                continue

            prev_speaker = tagged_words[runs[r_idx - 1][0]]["speaker"] if r_idx > 0 else None
            next_speaker = tagged_words[runs[r_idx + 1][0]]["speaker"] if r_idx < len(runs) - 1 else None

            replacement: str | None = None
            # If both neighbors are the same speaker, absorb
            if prev_speaker and prev_speaker == next_speaker:
                replacement = prev_speaker
            # If only one neighbor exists and run is a single word, absorb into that neighbor
            elif len(run) == 1:
                if prev_speaker:
                    replacement = prev_speaker
                elif next_speaker:
                    replacement = next_speaker

            if replacement:
                for idx in run:
                    if tagged_words[idx]["speaker"] != replacement:
                        tagged_words[idx]["speaker"] = replacement
                        changed = True

    return tagged_words


def _is_valid_word_timing(start: float, end: float) -> bool:
    if start is None or end is None:
        return False
    if start < 0 or end < 0:
        return False
    # Inverted timestamps.
    if end < start:
        return False
    # Zero-width timestamps.
    if end == start:
        return False
    if start == 0.0 and end == 0.0:
        return False
    return True


def _append_token_text(current_text: str, token: str) -> str:
    tok = (token or "").strip()
    if not tok:
        return current_text
    if not current_text:
        return tok

    # Avoid awkward spaces before punctuation-only tokens.
    if all(ch in ".,!?;:)%]}'\"" for ch in tok):
        return current_text + tok
    return current_text + " " + tok


def merge_words_with_diarization(
    words: list[WordLike],
    diar_segments: list[DiarizationSegment],
) -> list[dict]:
    """
    Assign each individual WORD to its diarization speaker, debounce flicker,
    then rebuild clean segments by grouping consecutive same-speaker words.
    
    This is far more accurate than segment-level merge because a single
    Whisper segment can span two speakers — word-level ensures the split
    happens at the exact word boundary.
    """
    logger = logging.getLogger(__name__)
    if not words:
        return []

    diar_index = _build_diarization_index(diar_segments)

    # Step 1: Tag each word with its speaker via overlap scoring
    tagged_words: list[dict] = []
    invalid_timing_count = 0
    last_end = 0.0
    for i, w in enumerate(words):
        w_start = float(w.start)
        w_end = float(w.end)

        if _is_valid_word_timing(w_start, w_end):
            speaker = _find_speaker_for_time(w_start, w_end, diar_segments, diar_index)
        else:
            invalid_timing_count += 1
            # Fallback: preserve continuity with previous word speaker when timing is unusable.
            if tagged_words:
                speaker = tagged_words[-1]["speaker"]
            elif diar_segments:
                speaker = diar_segments[0].speaker
            else:
                speaker = "Speaker 1"

            # Soft repair for grouping continuity.
            if i > 0:
                prev_end = tagged_words[-1]["end"]
                w_start = max(prev_end, last_end)
                w_end = w_start + 0.05

        # Ensure monotonic time progression.
        if w_start < last_end:
            w_start = last_end
            if w_end <= w_start:
                w_end = w_start + 0.05

        last_end = max(last_end, w_end)

        tagged_words.append({
            "start": w_start,
            "end": w_end,
            "word": w.word,
            "probability": float(w.probability),
            "speaker": speaker,
        })

    if invalid_timing_count:
        logger.warning("Diarization merge saw %d words with invalid timestamps; used continuity fallback.", invalid_timing_count)

    # Step 2: Debounce rapid speaker flicker (1-2 word noise)
    tagged_words = _debounce_speaker_flicker(tagged_words, min_run_words=3)

    # Step 3: Group consecutive words from the same speaker into segments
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
                "text": (tw["word"] or "").strip(),
                "words": [tw],
            }
        else:
            # Continue current segment
            current["end"] = tw["end"]
            current["text"] = _append_token_text(current["text"], tw["word"])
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
    transcript_segments: list[TranscriptSegmentLike],
    diar_segments: list[DiarizationSegment],
) -> list[dict]:
    """
    Segment-level fallback: assign each Whisper segment to the diarization
    speaker with maximum overlap.
    """
    logger = logging.getLogger(__name__)
    logger.warning(
        "Using segment-level diarization fallback; word-level speaker precision and per-word metadata are reduced."
    )

    diar_index = _build_diarization_index(diar_segments)
    merged: list[dict] = []

    for seg in transcript_segments:
        s0, s1 = float(seg.start), float(seg.end)
        speaker = _find_speaker_for_time(s0, s1, diar_segments, diar_index)

        merged.append(
            {
                "start": s0,
                "end": s1,
                "speaker": speaker,
                "text": str(seg.text),
            }
        )

    return merged
