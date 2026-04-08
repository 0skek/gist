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


def _normalize_speaker_labels(segments: list[dict]) -> list[dict]:
    """
    Relabel speakers by order of first appearance to keep labels stable and compact:
    e.g. SPEAKER_00/Speaker 3 -> Speaker 1, next unseen -> Speaker 2, ...
    """
    mapping: dict[str, str] = {}
    next_id = 1
    out: list[dict] = []
    for seg in segments:
        raw = str(seg.get("speaker", "Speaker 1"))
        if raw not in mapping:
            mapping[raw] = f"Speaker {next_id}"
            next_id += 1
        out.append({**seg, "speaker": mapping[raw]})
    return out


def _smooth_short_speaker_runs(
    segments: list[dict],
    *,
    min_run_segments: int = 2,
    min_run_duration_sec: float = 2.0,
) -> list[dict]:
    """
    Reduce speaker flicker by absorbing very short runs into neighbors.

    Rules:
    - If a short run is sandwiched by the same speaker on both sides, absorb it.
    - If a short run is between two different speakers, absorb into the longer neighbor.
    """
    if len(segments) < 3:
        return segments

    out = [dict(seg) for seg in segments]

    def build_runs(items: list[dict]) -> list[dict]:
        runs: list[dict] = []
        i = 0
        while i < len(items):
            sp = items[i].get("speaker", "Speaker 1")
            j = i + 1
            while j < len(items) and items[j].get("speaker", "Speaker 1") == sp:
                j += 1
            start_t = float(items[i].get("start", 0.0))
            end_t = float(items[j - 1].get("end", start_t))
            runs.append({
                "speaker": sp,
                "i0": i,
                "i1": j - 1,
                "count": j - i,
                "duration": max(0.0, end_t - start_t),
            })
            i = j
        return runs

    # Two passes catches chained tiny runs.
    for _ in range(2):
        runs = build_runs(out)
        changed = False

        for r_idx, run in enumerate(runs):
            if r_idx == 0 or r_idx == len(runs) - 1:
                continue

            is_short = run["count"] <= min_run_segments or run["duration"] <= min_run_duration_sec
            if not is_short:
                continue

            prev_run = runs[r_idx - 1]
            next_run = runs[r_idx + 1]

            replacement: str | None = None
            if prev_run["speaker"] == next_run["speaker"]:
                replacement = prev_run["speaker"]
            else:
                replacement = prev_run["speaker"] if prev_run["duration"] >= next_run["duration"] else next_run["speaker"]

            for idx in range(run["i0"], run["i1"] + 1):
                out[idx]["speaker"] = replacement
            changed = True

        if not changed:
            break

    return out


def _compute_adaptive_threshold(segments: list[dict]) -> float:
    """
    Compute an adaptive gap threshold based on the meeting's actual pacing.
    Uses 2× the median inter-segment gap, clamped to [0.5, 3.0] seconds.
    Falls back to 1.0s if there aren't enough gaps to measure.
    """
    if len(segments) < 3:
        return 1.0

    gaps: list[float] = []
    for i in range(1, len(segments)):
        prev_end = float(segments[i - 1].get("end", 0))
        curr_start = float(segments[i].get("start", 0))
        gap = curr_start - prev_end
        if gap > 0:
            gaps.append(gap)

    if len(gaps) < 3:
        return 1.0

    median_gap = statistics.median(gaps)
    threshold = max(0.5, min(3.0, median_gap * 2.5))
    return threshold


def _detect_speaker_changes(segments: list[dict]) -> list[dict]:
    """
    Detect likely speaker changes using silence gaps between segments
    and conversational cues. Assigns Speaker 1, Speaker 2, etc.
    
    Uses an adaptive gap threshold and requires multiple signals
    before introducing a new speaker to avoid over-segmentation.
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

        signals = 0  # Count evidence signals before declaring a change

        # Signal 1: Large silence gap
        if gap >= gap_threshold:
            signals += 1

        # Signal 2: Previous ends with question, current starts with response word
        if prev_text.endswith("?"):
            for pat in _TURN_SIGNALS:
                if pat.search(curr_text[:15]):
                    signals += 1
                    break

        # Signal 3: Segment text contains an introduction
        for pat in _INTRO_PATTERNS:
            if pat.search(curr_text):
                signals += 2  # Strong signal
                break

        # Require at least 1 signal (gap alone is enough, or question+response)
        changes.append(signals >= 1)

    # Assign speaker labels with cooldown to prevent over-segmentation
    result = []
    speaker_history: list[int] = []  # Track last N speaker IDs
    current_speaker_id = 1
    max_speaker_id = 1
    segments_since_change = 0  # Cooldown counter

    for i, seg in enumerate(segments):
        if changes[i] and i > 0:
            segments_since_change += 1
            gap = float(seg.get("start", 0)) - float(segments[i-1].get("end", 0))

            # Require a cooldown of 3 segments before allowing another change
            if segments_since_change < 3:
                changes[i] = False
            elif gap > 5.0 and max_speaker_id < 4:
                # Very large gap = likely someone new (but cap at 4 speakers)
                max_speaker_id += 1
                current_speaker_id = max_speaker_id
                segments_since_change = 0
            else:
                # Back-and-forth: cycle through recent speakers
                if len(speaker_history) >= 2:
                    for prev_id in reversed(speaker_history):
                        if prev_id != current_speaker_id:
                            current_speaker_id = prev_id
                            break
                    else:
                        if max_speaker_id < 4:
                            max_speaker_id += 1
                            current_speaker_id = max_speaker_id
                elif max_speaker_id < 4:
                    max_speaker_id += 1
                    current_speaker_id = max_speaker_id
                segments_since_change = 0
        elif not changes[i]:
            segments_since_change += 1

        # Track speaker history (keep last 6)
        speaker_history.append(current_speaker_id)
        if len(speaker_history) > 6:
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
    Main entry point. If diarization worked and produced multiple speakers,
    trust it completely. Otherwise, use gap-based speaker change detection.
    """
    logger = logging.getLogger(__name__)
    
    if diarization_worked:
        speakers = {seg.get("speaker") for seg in segments}
        if len(speakers) > 1:
            stable = _normalize_speaker_labels(segments)
            stable = _smooth_short_speaker_runs(stable)
            speakers_after = {seg.get("speaker") for seg in stable}
            logger.info(
                f"Diarization produced {len(speakers)} speakers — stabilized to {len(speakers_after)} speakers."
            )
            return stable
        logger.warning("Diarization ran but produced only 1 speaker — falling back to heuristics.")

    # Diarization didn't work — use our lightweight detection
    heuristic = _detect_speaker_changes(segments)
    heuristic = _normalize_speaker_labels(heuristic)
    heuristic = _smooth_short_speaker_runs(heuristic)
    return heuristic
