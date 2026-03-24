from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from typing import Any

import httpx

from .config import settings


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL)


def _try_parse_json(text: str) -> Any:
    logger = logging.getLogger(__name__)
    logger.info("LLM raw response (first 500 chars): %s", text[:500])

    # 1. Try direct parse.
    try:
        return json.loads(text.strip())
    except Exception:
        pass

    # 2. Try extracting from markdown code fence ```json ... ```.
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except Exception:
            pass

    # 3. Try finding the outermost { ... } in the text.
    obj_match = _JSON_OBJECT_RE.search(text)
    if obj_match:
        try:
            return json.loads(obj_match.group(0))
        except Exception:
            pass

    # 4. Nothing worked — raise with context.
    raise ValueError(f"Could not extract JSON from LLM response ({len(text)} chars). First 200 chars: {text[:200]}")


def _heuristic_extract(transcript: list[dict]) -> dict:
    action_items = []
    decisions = []
    unresolved = []
    speakers = sorted({(seg.get("speaker") or "Speaker 1") for seg in transcript})

    for seg in transcript:
        t = seg.get("start", 0.0)
        speaker = seg.get("speaker", "Speaker 1")
        text = (seg.get("text") or "").strip()
        lower = text.lower()

        if lower.startswith(("action:", "action item:", "todo:", "to do:", "we will:", "next:", "owner:")):
            action_items.append(
                {"time_sec": t, "speaker": speaker, "owner": None, "text": text, "evidence": text}
            )
        elif "decision" in lower or lower.startswith(("we decided", "decision:", "agreed", "approved")):
            decisions.append({"time_sec": t, "speaker": speaker, "text": text, "evidence": text})
        elif lower.startswith(("open question:", "unresolved:", "still:", "we need to", "pending", "debate:")):
            unresolved.append({"time_sec": t, "speaker": speaker, "question": text, "evidence": text})

    return {
        "meeting_title": None,
        "participants": speakers,
        "duration_sec": None,
        "one_paragraph_summary": None,
        "topic_timeline": [],
        "action_items": action_items[:50],
        "decisions": decisions[:50],
        "unresolved_questions": unresolved[:50],
    }


_MAX_TRANSCRIPT_SEGMENTS = 2000


def _compact_transcript(segments: list[dict], max_segments: int = _MAX_TRANSCRIPT_SEGMENTS) -> list[dict]:
    """Trim transcript to fit model context. Keep start + end for full coverage, sample middle."""
    if len(segments) <= max_segments:
        return segments
    head_n = int(max_segments * 0.4)
    tail_n = int(max_segments * 0.2)
    mid_n = max_segments - head_n - tail_n
    middle = segments[head_n:-tail_n] if tail_n else segments[head_n:]
    step = max(1, len(middle) // mid_n)
    sampled_middle = middle[::step][:mid_n]
    return segments[:head_n] + sampled_middle + (segments[-tail_n:] if tail_n else [])


def _slim_segment(seg: dict) -> dict:
    """Strip bulky fields from a segment to reduce prompt size."""
    return {
        "s": round(float(seg.get("start", 0.0)), 1),
        "e": round(float(seg.get("end", 0.0)), 1),
        "sp": seg.get("speaker", "Speaker 1"),
        "t": (seg.get("text") or "").strip(),
    }


def _merge_consecutive_speaker_segments(segments: list[dict]) -> list[dict]:
    """
    Merge consecutive transcript segments from the same speaker into single entries.
    This produces cleaner, flowing sentences and reduces prompt/output size.
    Gap threshold: merge if the gap between segments is < 2 seconds.
    """
    if not segments:
        return []

    merged = []
    current = {
        "start": float(segments[0].get("start", 0.0)),
        "end": float(segments[0].get("end", 0.0)),
        "speaker": segments[0].get("speaker", "Speaker 1"),
        "text": (segments[0].get("text") or "").strip(),
    }

    for seg in segments[1:]:
        speaker = seg.get("speaker", "Speaker 1")
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        gap = start - current["end"]

        if speaker == current["speaker"] and gap < 2.0:
            # Same speaker, small gap — merge
            current["end"] = end
            current["text"] = current["text"] + " " + text
        else:
            merged.append(current)
            current = {"start": start, "end": end, "speaker": speaker, "text": text}

    merged.append(current)
    return merged


def _build_transcript_lines(segments: list[dict]) -> list[dict]:
    """Build a clean merged transcript with word-level detail for the report output."""
    merged = _merge_consecutive_speaker_segments(segments)
    lines: list[dict] = []
    for seg in merged:
        line: dict = {
            "time_sec": round(seg["start"], 1),
            "speaker": seg["speaker"],
            "text": seg["text"],
        }

        # Collect word-level data from constituent segments
        words_data: list[dict] = []
        uncertain_words: list[str] = []
        if seg.get("words"):
            for w in seg["words"]:
                if isinstance(w, dict):
                    word_entry = {
                        "word": w.get("word", ""),
                        "start": round(float(w.get("start", 0)), 2),
                        "end": round(float(w.get("end", 0)), 2),
                        "confidence": round(float(w.get("probability", 1.0)), 2),
                    }
                    words_data.append(word_entry)
                    if word_entry["confidence"] < 0.5:
                        uncertain_words.append(word_entry["word"])

        if words_data:
            line["words"] = words_data
        if uncertain_words:
            line["uncertain_words"] = uncertain_words

        lines.append(line)
    return lines


def _map_speaker_names_from_ocr(
    report: dict,
    screen_texts: list[str],
    transcript_speakers: list[str],
) -> dict:
    """
    If the LLM didn't map speaker labels to real names, try to do it ourselves.
    Match OCR names to Speaker N labels based on order/count.
    Also replace speaker labels in full_transcript.
    """
    if not screen_texts:
        return report

    # Build a mapping from generic labels to OCR names
    generic_labels = sorted([s for s in transcript_speakers if s.startswith("Speaker ")])
    if not generic_labels:
        return report

    # Filter OCR texts that look like person names (have spaces = first + last name)
    name_candidates = [t for t in screen_texts if " " in t and len(t) > 4]
    if not name_candidates:
        return report

    # Only map if number of names roughly matches speakers
    name_map: dict[str, str] = {}
    for i, label in enumerate(generic_labels):
        if i < len(name_candidates):
            name_map[label] = name_candidates[i]

    if not name_map:
        return report

    logger = logging.getLogger(__name__)
    logger.info(f"Speaker name mapping: {name_map}")

    # Update participants
    participants = report.get("participants", [])
    report["participants"] = [name_map.get(p, p) for p in participants]

    # Update full_transcript speaker labels
    for line in report.get("full_transcript", []):
        if line.get("speaker") in name_map:
            line["speaker"] = name_map[line["speaker"]]

    # Update topic_timeline, action_items, decisions, unresolved_questions
    for section_key in ["topic_timeline", "action_items", "decisions", "unresolved_questions"]:
        for item in report.get(section_key, []):
            if item.get("speaker") in name_map:
                item["speaker"] = name_map[item["speaker"]]
            if item.get("owner") in name_map:
                item["owner"] = name_map[item["owner"]]

    return report


def generate_report(
    *,
    transcript_speaker_tagged: list[dict],
    screen_timeline: list[dict],
    screen_texts: list[str] = [],
    duration_sec: float | None = None,
    original_filename: str | None = None,
) -> dict:
    """
    Quality-first: ask an LLM for strict JSON and ground each structured item to timestamps.
    Local fallback uses heuristics so the pipeline always returns something.
    """
    logger = logging.getLogger(__name__)

    # Compact inputs to fit within model context window.
    slim_transcript = [_slim_segment(s) for s in _compact_transcript(transcript_speaker_tagged)]

    # Build the full merged transcript for the report output
    full_transcript_lines = _build_transcript_lines(transcript_speaker_tagged)

    # Collect unique speakers for name mapping
    transcript_speakers = sorted({seg.get("speaker", "Speaker 1") for seg in transcript_speaker_tagged})

    # Only send screen_timeline entries that have actual data (not empty stubs)
    useful_timeline = [
        ev for ev in screen_timeline[:200]
        if ev.get("screen_state") or ev.get("evidence")
    ]

    # Concise prompt — uses short keys (s/e/sp/t) to save tokens
    prompt = (
        "Analyze the transcript and generate a structured meeting report.\n\n"
        "## TRANSCRIPT\n"
        f"Each entry has: s=start_sec, e=end_sec, sp=speaker, t=text.\n"
        f"{json.dumps(slim_transcript, ensure_ascii=False)}\n\n"
    )

    if screen_texts:
        prompt += (
            "## OCR TEXT FROM VIDEO FRAMES (use ONLY to identify real names)\n"
            f"{json.dumps(screen_texts, ensure_ascii=False)}\n\n"
        )

    prompt += (
        f"## MEETING DURATION: {duration_sec} seconds\n\n"
        "## OUTPUT (strict JSON)\n"
        "{\n"
        '  "meeting_title": "short title based on what was discussed",\n'
        '  "participants": ["real names from OCR, or keep Speaker 1/2/3 if unknown"],\n'
        '  "one_paragraph_summary": "2-4 sentence summary of the meeting",\n'
        '  "topic_timeline": [{"time_sec": 0, "topic": "what was discussed", "speaker": "who"}],\n'
        '  "action_items": [{"time_sec": 0, "speaker": "who", "owner": "who|null", "text": "what", "evidence": "exact quote"}],\n'
        '  "decisions": [{"time_sec": 0, "speaker": "who", "text": "what", "evidence": "exact quote"}],\n'
        '  "unresolved_questions": [{"time_sec": 0, "speaker": "who", "question": "what", "evidence": "exact quote"}]\n'
        "}\n\n"
        "## RULES\n"
        "- Topics = subjects DISCUSSED, not people's names\n"
        "- Every item must have a real timestamp from the transcript\n"
        "- Evidence must be an exact quote from what was spoken\n"
        "- Do NOT fabricate anything. If unknown, use null\n"
        "- OCR text is ONLY for mapping Speaker labels to real names\n"
    )

    system_prompt = (
        "You are a precise meeting transcript analyzer. "
        "Read the transcript and extract topics, action items, decisions, and open questions "
        "from what people SAID. OCR text is only for identifying real names. "
        "Return ONLY valid JSON. Never hallucinate."
    )

    try:
        logger.info("LLM prompt size: %d chars, %d transcript segments", len(prompt), len(slim_transcript))

        resp = httpx.post(
            f"{settings.local_llm_base_url}/api/generate",
            json={
                "model": settings.local_llm_model,
                "system": system_prompt,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {
                    "num_ctx": 32768,
                    "num_predict": 8192,
                    "temperature": 0.0,
                    "top_p": 0.1,
                    "repeat_penalty": 1.1,
                }
            },
            timeout=600,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")
        logger.info("LLM response length: %d chars", len(text))
        parsed = _try_parse_json(text)

        parsed = _post_process_report(parsed, duration_sec, original_filename, full_transcript_lines)
        parsed = _map_speaker_names_from_ocr(parsed, screen_texts, transcript_speakers)
        return parsed
    except Exception as exc:
        logger.error("LLM report generation failed: %s. Falling back to heuristic extract.", exc, exc_info=True)
        result = _heuristic_extract(transcript_speaker_tagged)
        result = _post_process_report(result, duration_sec, original_filename, full_transcript_lines)
        result = _map_speaker_names_from_ocr(result, screen_texts, transcript_speakers)
        return result


def _post_process_report(
    report: dict,
    duration_sec: float | None,
    original_filename: str | None,
    full_transcript_lines: list[dict],
) -> dict:
    """Fill in missing fields and always attach the full transcript."""

    # Always set duration from FFmpeg (don't rely on LLM)
    if duration_sec is not None:
        report["duration_sec"] = duration_sec

    # Fallback title from filename
    if not report.get("meeting_title") and original_filename:
        name = original_filename
        for ext in [".mp4", ".MP4", ".mkv", ".avi", ".mov"]:
            if name.endswith(ext):
                name = name[:-len(ext)]
                break
        report["meeting_title"] = name.replace("_", " ").replace("-", " ").strip()

    # Always include the full merged transcript
    report["full_transcript"] = full_transcript_lines

    return report
