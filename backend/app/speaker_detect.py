"""
Lightweight speaker change detection and name extraction.
Works WITHOUT PyAnnote diarization — uses Whisper segment boundaries
and transcript text to identify speaker changes and real names.
"""
from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from typing import Any


# Patterns that signal a speaker change in meeting transcripts
_INTRO_PATTERNS = [
    # "This is Eric Johnson" / "My name is ..."
    re.compile(r"\b(?:this is|my name is|i'm|i am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", re.IGNORECASE),
    # "Hi Eric" / "Thanks Steve" / "Go ahead Sid"
    re.compile(r"\b(?:hi|hello|hey|thanks|thank you|go ahead|over to you|back to)\s+([A-Z][a-z]+)\b", re.IGNORECASE),
]

# Patterns that suggest a new speaker started (question → answer boundary)
_TURN_SIGNALS = [
    re.compile(r"^(?:yeah|yes|sure|so|well|right|okay|ok|no|I think|I agree|I'm|sorry|actually|but|and|totally|exactly)\b", re.IGNORECASE),
]


def _compute_adaptive_threshold(segments: list[dict]) -> float:
    """
    Compute an adaptive gap threshold based on the meeting's actual pacing.
    Uses 2× the median inter-segment gap, clamped to [0.3, 2.0] seconds.
    Falls back to 0.5s if there aren't enough gaps to measure.
    """
    if len(segments) < 3:
        return 0.5

    gaps: list[float] = []
    for i in range(1, len(segments)):
        prev_end = float(segments[i - 1].get("end", 0))
        curr_start = float(segments[i].get("start", 0))
        gap = curr_start - prev_end
        if gap > 0:
            gaps.append(gap)

    if len(gaps) < 3:
        return 0.5

    median_gap = statistics.median(gaps)
    threshold = max(0.3, min(2.0, median_gap * 2.0))
    return threshold


def _detect_speaker_changes(segments: list[dict]) -> list[dict]:
    """
    Detect likely speaker changes using silence gaps between segments
    and conversational cues. Assigns Speaker 1, Speaker 2, etc.
    
    Uses an adaptive gap threshold based on the meeting's actual pacing,
    and maintains a speaker history for better back-and-forth tracking.
    """
    if not segments:
        return []

    logger = logging.getLogger(__name__)
    gap_threshold = _compute_adaptive_threshold(segments)
    logger.info(f"Adaptive gap threshold: {gap_threshold:.2f}s")

    # Mark likely speaker change points
    changes: list[bool] = [True]  # First segment is always a new speaker
    for i in range(1, len(segments)):
        prev_end = float(segments[i - 1].get("end", 0))
        curr_start = float(segments[i].get("start", 0))
        gap = curr_start - prev_end

        prev_text = (segments[i - 1].get("text") or "").strip()
        curr_text = (segments[i].get("text") or "").strip()

        is_change = False

        # Signal 1: Large silence gap
        if gap >= gap_threshold:
            is_change = True

        # Signal 2: Previous ends with question or natural stopping point,
        # current starts with a conversational response word
        elif prev_text.endswith("?") or prev_text.endswith("."):
            for pat in _TURN_SIGNALS:
                if pat.search(curr_text[:15]):
                    is_change = True
                    break

        # Signal 3: Segment text contains an introduction
        if not is_change:
             for pat in _INTRO_PATTERNS:
                 if pat.search(curr_text):
                     is_change = True
                     break

        # Signal 4: Confidence drop — if word-level data is available,
        # a sharp confidence drop at segment boundary can signal speaker change
        if not is_change:
            prev_words = segments[i - 1].get("words", [])
            curr_words = segments[i].get("words", [])
            if prev_words and curr_words:
                # If last word of prev segment has high confidence and first word
                # of next has notably lower confidence, it may be a new speaker
                prev_last_conf = prev_words[-1].get("probability", 1.0) if isinstance(prev_words[-1], dict) else 1.0
                curr_first_conf = curr_words[0].get("probability", 1.0) if isinstance(curr_words[0], dict) else 1.0
                if prev_last_conf > 0.8 and curr_first_conf < 0.5 and gap > 0.1:
                    is_change = True

        changes.append(is_change)

    # Assign speaker labels using a speaker history for better tracking
    result = []
    speaker_history: list[int] = []  # Track last N speaker IDs
    current_speaker_id = 1
    max_speaker_id = 1

    for i, seg in enumerate(segments):
        if changes[i] and i > 0:
            gap = float(seg.get("start", 0)) - float(segments[i-1].get("end", 0))

            if gap > 2.0 and max_speaker_id < 6:
                # Big gap = likely someone new entering the conversation
                max_speaker_id += 1
                current_speaker_id = max_speaker_id
            else:
                # Back-and-forth: cycle through recent speakers
                if len(speaker_history) >= 2:
                    # Pick the most recent speaker that isn't the current one
                    for prev_id in reversed(speaker_history):
                        if prev_id != current_speaker_id:
                            current_speaker_id = prev_id
                            break
                    else:
                        # All history is the same speaker, introduce a new one
                        if max_speaker_id < 6:
                            max_speaker_id += 1
                            current_speaker_id = max_speaker_id
                elif max_speaker_id < 6:
                    max_speaker_id += 1
                    current_speaker_id = max_speaker_id

        # Track speaker history (keep last 4)
        speaker_history.append(current_speaker_id)
        if len(speaker_history) > 4:
            speaker_history.pop(0)

        result.append({
            **seg,
            "speaker": f"Speaker {current_speaker_id}",
        })

    logger.info(f"Detected {sum(changes)} speaker changes → {max_speaker_id} unique speakers via heuristics (threshold={gap_threshold:.2f}s)")
    return result


def _extract_names_from_text(segments: list[dict]) -> dict[str, str]:
    """
    Extract real names from the transcript text.
    Returns a map of partial matches to full detected names.
    """
    logger = logging.getLogger(__name__)
    all_names: list[str] = []

    for seg in segments:
        text = seg.get("text", "")
        for pat in _INTRO_PATTERNS:
            matches = pat.findall(text)
            for name in matches:
                name = name.strip()
                if len(name) > 2 and name[0].isupper():
                    all_names.append(name)

    # Count and pick canonical names
    counted = Counter(all_names)
    logger.info(f"Names found in transcript text: {dict(counted)}")
    return dict(counted)


def assign_speakers(
    segments: list[dict],
    diarization_worked: bool = False,
) -> list[dict]:
    """
    Main entry point. If diarization worked, just pass through.
    If not, use gap-based speaker change detection.
    """
    if diarization_worked:
        # Check if we actually have multiple speakers
        speakers = {seg.get("speaker") for seg in segments}
        if len(speakers) > 1:
            return segments

    # Diarization didn't work — use our lightweight detection
    return _detect_speaker_changes(segments)

