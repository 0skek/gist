from __future__ import annotations

from bisect import bisect_left
import json
import logging
import os
import re
import time
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

import httpx

from .config import settings


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL)
_GENERIC_SPEAKER_RE = re.compile(r"^(Speaker\s+\d+|SPEAKER_\d+)$")
_MERGE_GAP_THRESHOLD_SEC = 2.0
_NAME_FUZZY_THRESHOLD = 0.90
_LLM_MAX_RETRIES = 3
_LLM_RETRY_BACKOFF_SEC = 1.5
_NAME_STOPWORDS = {
    "and",
    "or",
    "the",
    "of",
    "for",
    "with",
    "to",
    "in",
    "on",
    "at",
    "by",
    "from",
}
_INTRO_NAME_PATTERNS = [
    re.compile(r"\b(?:this is|my name is|i'm|i am)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", re.IGNORECASE),
]


def _is_generic_speaker_label(label: str) -> bool:
    return bool(_GENERIC_SPEAKER_RE.match((label or "").strip()))


def _unique_in_order(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _strip_empty_strings(values: list[str]) -> list[str]:
    return [value for value in values if isinstance(value, str) and value.strip()]


def _truncate_text(text: str | None, *, limit: int = 240) -> str | None:
    if not isinstance(text, str):
        return text
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return None
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _normalize_timestamp(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if value < 0:
            return None
        return round(float(value), 1)
    try:
        numeric = float(value)
    except Exception:
        return None
    if numeric < 0:
        return None
    return round(numeric, 1)


def _normalize_string_field(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    return cleaned or None


def _dedupe_dicts_by_text(items: list[dict], *, text_keys: tuple[str, ...]) -> list[dict]:
    seen: set[tuple] = set()
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        signature_parts: list[Any] = [round(float(item.get("time_sec", 0.0)), 1) if isinstance(item.get("time_sec"), (int, float)) else item.get("time_sec")]
        for key in text_keys:
            value = item.get(key)
            if isinstance(value, str):
                signature_parts.append(re.sub(r"\s+", " ", value).strip().lower())
            else:
                signature_parts.append(value)
        signature = tuple(signature_parts)
        if signature in seen:
            continue
        seen.add(signature)
        out.append(item)
    return out


def _normalize_report_items(items: Any, *, text_keys: tuple[str, ...]) -> list[dict]:
    normalized: list[dict] = []
    for item in _ensure_list(items):
        if not isinstance(item, dict):
            continue
        clean: dict[str, Any] = {}
        time_value = _normalize_timestamp(item.get("time_sec"))
        if time_value is not None:
            clean["time_sec"] = time_value
        for key in ("speaker", "owner"):
            if key in item:
                value = _normalize_string_field(item.get(key))
                if value is not None:
                    clean[key] = value
        for key in text_keys:
            value = _normalize_string_field(item.get(key))
            if value is not None:
                clean[key] = value
        if "evidence" in item:
            evidence = _truncate_text(_normalize_string_field(item.get("evidence")), limit=180)
            if evidence is not None:
                clean["evidence"] = evidence
        normalized.append(clean)
    normalized.sort(key=lambda row: row.get("time_sec", 0.0))
    return _dedupe_dicts_by_text(normalized, text_keys=text_keys)


def _derive_key_takeaways(report: dict) -> list[str]:
    takeaways: list[str] = []

    summary = _normalize_string_field(report.get("one_paragraph_summary"))
    if summary:
        takeaways.append(summary)

    decisions = _ensure_list(report.get("decisions"))
    for item in decisions[:3]:
        if isinstance(item, dict):
            text = _normalize_string_field(item.get("text"))
            if text:
                takeaways.append(text)

    action_items = _ensure_list(report.get("action_items"))
    for item in action_items[:3]:
        if isinstance(item, dict):
            text = _normalize_string_field(item.get("text"))
            if text:
                takeaways.append(text)

    return _strip_empty_strings(_unique_in_order(takeaways))[:5]


def _derive_risks(report: dict) -> list[str]:
    risks: list[str] = []
    unresolved = _ensure_list(report.get("unresolved_questions"))
    for item in unresolved[:3]:
        if isinstance(item, dict):
            question = _normalize_string_field(item.get("question"))
            if question:
                risks.append(question)

    action_items = _ensure_list(report.get("action_items"))
    if action_items and len(action_items) >= 4:
        risks.append("Several follow-ups remain open and should be tracked.")

    return _strip_empty_strings(_unique_in_order(risks))[:3]


def _derive_executive_summary(report: dict) -> str | None:
    title = _normalize_string_field(report.get("meeting_title"))
    takeaways = report.get("key_takeaways") if isinstance(report.get("key_takeaways"), list) else []
    takeaways = [t for t in takeaways if isinstance(t, str) and t.strip()]
    participants = [p for p in _ensure_list(report.get("participants")) if isinstance(p, str) and p.strip()]

    pieces: list[str] = []
    if title:
        pieces.append(f"Meeting focused on {title.lower()}")
    if participants:
        pieces.append(f"Participants: {', '.join(participants[:5])}")
    if takeaways:
        pieces.append(f"Key points: {takeaways[0]}")

    if not pieces:
        return None
    return " | ".join(pieces)


def _summarize_topic_text(text: str | None) -> str | None:
    cleaned = _normalize_string_field(text)
    if not cleaned:
        return None

    cleaned = re.sub(r"^(?:so|well|okay|cool|right|alright|anyway)[, ]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
    topic = _truncate_text(cleaned, limit=96)
    if not topic:
        return None
    return topic


def _topic_label_from_transcript_line(line: dict) -> str | None:
    text = _normalize_string_field(line.get("text"))
    if not text:
        return None

    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:so|well|okay|cool|right|alright|anyway)[, ]+", "", text, flags=re.IGNORECASE)

    first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    if len(first_sentence) > 96:
        first_sentence = first_sentence[:95].rstrip() + "…"
    if first_sentence:
        return first_sentence

    speaker = _normalize_string_field(line.get("speaker"))
    if speaker:
        return f"{speaker} discussion"
    return None


def _derive_topic_timeline(report: dict) -> list[dict]:
    existing = _normalize_report_items(report.get("topic_timeline"), text_keys=("topic",))
    transcript = [line for line in _ensure_list(report.get("full_transcript")) if isinstance(line, dict)]
    if not transcript:
        return existing

    duration_sec = _normalize_timestamp(report.get("duration_sec"))
    if duration_sec is None or duration_sec <= 0:
        duration_sec = max(
            (float(line.get("time_sec", 0.0)) for line in transcript if isinstance(line.get("time_sec"), (int, float))),
            default=0.0,
        )
    if duration_sec <= 0:
        return existing

    max_existing_time = max(
        (float(item.get("time_sec", 0.0)) for item in existing if isinstance(item.get("time_sec"), (int, float))),
        default=0.0,
    )
    duration_coverage = max_existing_time / duration_sec if duration_sec else 0.0

    # If the existing timeline already reaches late in the meeting and has
    # enough points, keep it as-is.
    if len(existing) >= 6 and duration_coverage >= 0.85:
        return existing[:12]

    target_count = max(6, min(12, int(round(duration_sec / 180.0)) + 1))
    transcript_times = [float(line.get("time_sec", 0.0)) for line in transcript if isinstance(line.get("time_sec"), (int, float))]
    if not transcript_times:
        return existing[:12]

    synthetic: list[dict] = []
    seen_topic_text: set[str] = set()

    for index in range(target_count):
        target_time = round(duration_sec * index / max(1, target_count - 1), 1)
        pos = bisect_left(transcript_times, target_time)
        if pos <= 0:
            candidate_idx = 0
        elif pos >= len(transcript):
            candidate_idx = len(transcript) - 1
        else:
            left_idx = pos - 1
            right_idx = pos
            left_time = float(transcript[left_idx].get("time_sec", 0.0))
            right_time = float(transcript[right_idx].get("time_sec", 0.0))
            candidate_idx = left_idx if abs(left_time - target_time) <= abs(right_time - target_time) else right_idx

        candidate = transcript[candidate_idx]
        topic = _topic_label_from_transcript_line(candidate)
        if not topic:
            continue

        topic_key = topic.lower()
        if topic_key in seen_topic_text:
            continue

        speaker = _normalize_string_field(candidate.get("speaker"))
        entry: dict[str, Any] = {"time_sec": target_time, "topic": topic}
        if speaker:
            entry["speaker"] = speaker
        synthetic.append(entry)
        seen_topic_text.add(topic_key)

    # Merge existing high-quality points with synthetic coverage points, then
    # re-sort and de-dup by time/topic.
    merged: list[dict] = []
    seen_pairs: set[tuple[float, str]] = set()
    for item in existing + synthetic:
        topic = _normalize_string_field(item.get("topic"))
        time_value = _normalize_timestamp(item.get("time_sec"))
        if not topic or time_value is None:
            continue
        pair = (time_value, topic.lower())
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        entry: dict[str, Any] = {"time_sec": time_value, "topic": topic}
        speaker = _normalize_string_field(item.get("speaker"))
        if speaker:
            entry["speaker"] = speaker
        merged.append(entry)

    merged.sort(key=lambda row: row.get("time_sec", 0.0))

    # Ensure the final point lands at the end of the meeting when possible.
    if merged and merged[-1].get("time_sec", 0.0) < duration_sec * 0.9:
        tail_candidate = transcript[-1]
        tail_topic = _topic_label_from_transcript_line(tail_candidate)
        if tail_topic:
            tail_time = round(duration_sec, 1)
            tail_speaker = _normalize_string_field(tail_candidate.get("speaker"))
            tail_entry: dict[str, Any] = {"time_sec": tail_time, "topic": tail_topic}
            if tail_speaker:
                tail_entry["speaker"] = tail_speaker
            merged.append(tail_entry)
            merged.sort(key=lambda row: row.get("time_sec", 0.0))

    return merged[:12]


def _clean_candidate_name(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = text.strip(".,:;!?()[]{}\"'")
    return text


def _looks_like_person_name(text: str) -> bool:
    text = _clean_candidate_name(text)
    if len(text) < 3 or len(text) > 40:
        return False
    if any(ch.isdigit() for ch in text):
        return False
    parts = [p for p in text.split(" ") if p]
    if not parts or len(parts) > 4:
        return False
    alpha_parts = [p for p in parts if re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", p)]
    if len(alpha_parts) != len(parts):
        return False
    if any(p.lower() in _NAME_STOPWORDS for p in parts):
        return False
    # Keep names with at least one capitalized token and avoid OCR fragments
    # that are just lowercase connectors or common words.
    if not any(p[0].isupper() for p in parts):
        return False
    if any(not p[0].isupper() and p.lower() not in {"jr", "sr", "ii", "iii", "iv"} for p in parts):
        return False
    return True


def _dedupe_name_candidates(candidates: list[str], threshold: float = 0.83) -> list[str]:
    if not candidates:
        return []

    cleaned = [_clean_candidate_name(c) for c in candidates if _looks_like_person_name(c)]
    if not cleaned:
        return []

    groups: list[list[str]] = []
    for cand in cleaned:
        placed = False
        for group in groups:
            best_ratio = max(
                SequenceMatcher(None, cand.lower(), existing.lower()).ratio()
                for existing in group
            )
            if best_ratio >= threshold:
                group.append(cand)
                placed = True
                break
        if not placed:
            groups.append([cand])

    deduped: list[str] = []
    for group in groups:
        counts = Counter(group)

        def _score(x: str) -> tuple[int, int, int]:
            proper_tokens = sum(1 for w in x.split() if w and w[0].isupper())
            return (counts[x], proper_tokens, len(x))

        deduped.append(max(counts.keys(), key=_score))

    return _unique_in_order(deduped)


def _extract_intro_names(segments: list[dict]) -> list[str]:
    names: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        for pat in _INTRO_NAME_PATTERNS:
            for match in pat.findall(text):
                name = _clean_candidate_name(match)
                if _looks_like_person_name(name):
                    names.append(name)
    return _unique_in_order(names)


def _build_speaker_name_map(transcript_segments: list[dict], screen_texts: list[str]) -> dict[str, str]:
    """Build a single speaker-label -> canonical-name map used across all report stages."""
    logger = logging.getLogger(__name__)

    # Generic speakers in first-seen speaking order.
    seen_order: list[str] = []
    for seg in transcript_segments:
        sp = (seg.get("speaker") or "").strip()
        if _is_generic_speaker_label(sp) and sp not in seen_order:
            seen_order.append(sp)

    if not seen_order:
        return {}

    # Direct self-introduction mapping is highest-confidence.
    intro_map: dict[str, str] = {}
    for seg in transcript_segments:
        sp = (seg.get("speaker") or "").strip()
        if not _is_generic_speaker_label(sp):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        for pat in _INTRO_NAME_PATTERNS:
            match = pat.search(text)
            if match:
                candidate = _clean_candidate_name(match.group(1))
                if _looks_like_person_name(candidate):
                    intro_map[sp] = candidate
                    break

    name_map: dict[str, str] = {}

    # 1) Exact intro mapping first.
    for label in seen_order:
        if label in intro_map:
            name_map[label] = intro_map[label]

    # Conservative fallback: keep generic speaker labels unless the transcript
    # explicitly ties a real name to that specific speaker.
    # OCR-derived names are still allowed to inform the LLM, but not to relabel
    # speakers by positional guesswork.
    ocr_names = _dedupe_name_candidates(screen_texts)
    if ocr_names and not name_map:
        logger.info("OCR name candidates detected but not mapped without explicit speaker evidence: %s", ocr_names)

    if name_map:
        logger.info("Speaker name map built: %s", name_map)
    return name_map


def _apply_name_map_to_segments(segments: list[dict], name_map: dict[str, str]) -> list[dict]:
    """Return a remapped copy of transcript segments using a canonical speaker-name map."""
    if not name_map:
        return segments

    out: list[dict] = []
    for seg in segments:
        item = dict(seg)
        sp = item.get("speaker")
        if isinstance(sp, str) and sp in name_map:
            item["speaker"] = name_map[sp]
        owner = item.get("owner")
        if isinstance(owner, str) and owner in name_map:
            item["owner"] = name_map[owner]
        out.append(item)
    return out


def _try_parse_json(text: str) -> Any:
    logger = logging.getLogger(__name__)
    logger.debug("LLM raw response (first 500 chars): %s", text[:500])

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
    """
    Lightweight fallback extractor.

    NOTE: This uses simple keyword heuristics and can produce false positives
    (e.g., intent statements that are not true action items).
    """
    action_items: list[dict] = []
    decisions: list[dict] = []
    unresolved: list[dict] = []
    topics: list[dict] = []
    speakers = sorted({(seg.get("speaker") or "Speaker 1") for seg in transcript})

    for seg in transcript:
        t = seg.get("start", 0.0)
        speaker = seg.get("speaker", "Speaker 1")
        text = (seg.get("text") or "").strip()
        lower = text.lower()
        topic_seed = None

        if any(marker in lower for marker in ("we discussed", "let's", "next", "moving on", "topic:", "agenda:")):
            topic_seed = text[:120]

        if (
            lower.startswith(("action:", "action item:", "todo:", "to do:", "next:", "owner:", "follow up:", "follow-up:"))
            or "we will " in lower
            or "i will " in lower
            or "let's " in lower
            or "please " in lower
        ):
            action_items.append(
                {"time_sec": t, "speaker": speaker, "owner": None, "text": text, "evidence": text}
            )
        elif "decision" in lower or lower.startswith(("we decided", "decision:", "agreed", "approved")):
            decisions.append({"time_sec": t, "speaker": speaker, "text": text, "evidence": text})
        elif lower.startswith(("open question:", "unresolved:", "still:", "we need to", "pending", "debate:")):
            unresolved.append({"time_sec": t, "speaker": speaker, "question": text, "evidence": text})
        elif topic_seed:
            topics.append({"time_sec": t, "topic": topic_seed, "speaker": speaker})

    return {
        "meeting_title": None,
        "participants": speakers,
        "duration_sec": None,
        "one_paragraph_summary": None,
        "executive_summary": None,
        "key_takeaways": [],
        "risks": [],
        "topic_timeline": topics[:8],
        "action_items": action_items[:50],
        "decisions": decisions[:50],
        "unresolved_questions": unresolved[:50],
    }


_MAX_TRANSCRIPT_SEGMENTS = 2000


def _compact_transcript(segments: list[dict], max_segments: int = _MAX_TRANSCRIPT_SEGMENTS) -> list[dict]:
    """Trim transcript to fit model context with near-uniform sampling across the meeting timeline."""
    if len(segments) <= max_segments:
        return segments

    # Keep small anchors from start/end for setup and wrap-up context.
    anchor = max(1, min(max_segments // 10, 100))
    keep_head = segments[:anchor]
    keep_tail = segments[-anchor:]

    remaining = max_segments - len(keep_head) - len(keep_tail)
    if remaining <= 0:
        return segments[:max_segments]

    middle = segments[anchor:-anchor] if anchor < len(segments) else []
    if not middle:
        return segments[:max_segments]

    # Uniformly sample middle to avoid over-biasing early/late discussion.
    if len(middle) <= remaining:
        sampled_middle = middle
    else:
        sampled_middle = []
        step = len(middle) / remaining
        pos = 0.0
        while len(sampled_middle) < remaining:
            sampled_middle.append(middle[min(int(pos), len(middle) - 1)])
            pos += step

    return keep_head + sampled_middle + keep_tail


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
    Gap threshold: merge if the gap between segments is < `_MERGE_GAP_THRESHOLD_SEC`.
    Also accumulates word-level data from constituent segments.
    """
    if not segments:
        return []

    merged = []
    first = segments[0]
    current = {
        "start": float(first.get("start", 0.0)),
        "end": float(first.get("end", 0.0)),
        "speaker": first.get("speaker", "Speaker 1"),
        "text": (first.get("text") or "").strip(),
        "words": list(first.get("words", [])),
    }

    for seg in segments[1:]:
        speaker = seg.get("speaker", "Speaker 1")
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        gap = max(0.0, start - float(current.get("end", start)))

        if speaker == current["speaker"] and gap < _MERGE_GAP_THRESHOLD_SEC:
            # Same speaker — merge text and word data until someone else interrupts
            current["end"] = end
            current["text"] = current["text"] + " " + text
            current["words"].extend(seg.get("words", []))
        else:
            merged.append(current)
            current = {
                "start": start, "end": end, "speaker": speaker,
                "text": text, "words": list(seg.get("words", [])),
            }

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
    transcript_segments: list[dict],
    precomputed_name_map: dict[str, str] | None = None,
) -> dict:
    """
    Map generic Speaker N labels to real names.
    Uses a single canonical mapping generated once per report flow.
    """
    name_map = precomputed_name_map or _build_speaker_name_map(transcript_segments, screen_texts)

    # Apply mapping everywhere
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

    # Always derive participants from who actually spoke (after mapping)
    spoken_in_order: list[str] = []
    for line in report.get("full_transcript", []):
        sp = (line.get("speaker") or "").strip()
        if sp and sp not in spoken_in_order:
            spoken_in_order.append(sp)

    # Include non-speaking assignees/owners as participants too.
    owners_in_order: list[str] = []
    for item in report.get("action_items", []):
        owner = (item.get("owner") or "").strip() if isinstance(item, dict) else ""
        if owner and owner not in owners_in_order:
            owners_in_order.append(owner)

    if spoken_in_order:
        report["participants"] = _unique_in_order(spoken_in_order + owners_in_order)
    elif transcript_speakers:
        report["participants"] = _unique_in_order([name_map.get(sp, sp) for sp in transcript_speakers] + owners_in_order)

    return report


def _reconcile_structured_speakers_by_time(report: dict) -> dict:
    """
    Enforce cross-section speaker consistency by aligning each structured item
    to the nearest full-transcript speaker at `time_sec`.
    """
    timeline = report.get("full_transcript", [])
    if not isinstance(timeline, list) or not timeline:
        return report

    pairs: list[tuple[float, str]] = []
    for line in timeline:
        if not isinstance(line, dict):
            continue
        t = line.get("time_sec")
        sp = line.get("speaker")
        if isinstance(t, (int, float)) and isinstance(sp, str) and sp.strip():
            pairs.append((float(t), sp.strip()))

    if not pairs:
        return report

    pairs.sort(key=lambda x: x[0])
    times = [p[0] for p in pairs]

    def _nearest_speaker(ts: float) -> str:
        pos = bisect_left(times, ts)
        if pos <= 0:
            return pairs[0][1]
        if pos >= len(times):
            return pairs[-1][1]
        left_t, left_sp = pairs[pos - 1]
        right_t, right_sp = pairs[pos]
        return left_sp if abs(left_t - ts) <= abs(right_t - ts) else right_sp

    for section in ("topic_timeline", "action_items", "decisions", "unresolved_questions"):
        for item in report.get(section, []):
            if not isinstance(item, dict):
                continue
            ts = item.get("time_sec")
            if isinstance(ts, (int, float)) and "speaker" in item:
                item["speaker"] = _nearest_speaker(float(ts))

    return report


def _canonicalize_person_references(report: dict) -> dict:
    """
    Keep person references consistent across all sections by snapping to
    canonical participant names from the transcript.
    """
    canonical = [p for p in report.get("participants", []) if isinstance(p, str) and p.strip()]
    if not canonical:
        return report

    canonical_norm = {c.lower(): c for c in canonical}

    def _resolve(raw: str | None) -> str | None:
        if not raw or not isinstance(raw, str):
            return raw
        val = raw.strip()
        if not val:
            return raw

        # Exact case-insensitive match
        low = val.lower()
        if low in canonical_norm:
            return canonical_norm[low]

        # First-name exact match
        first = low.split(" ")[0]
        first_matches = [c for c in canonical if c.lower().split(" ")[0] == first]
        if len(first_matches) == 1:
            return first_matches[0]

        # Fuzzy best match (conservative to avoid aliasing different people)
        best = None
        best_ratio = 0.0
        second_best_ratio = 0.0
        for c in canonical:
            r = SequenceMatcher(None, low, c.lower()).ratio()
            if r > best_ratio:
                second_best_ratio = best_ratio
                best_ratio = r
                best = c
            elif r > second_best_ratio:
                second_best_ratio = r
        if best and best_ratio >= _NAME_FUZZY_THRESHOLD:
            best_first = best.lower().split(" ")[0]
            # Require exact first-token agreement and clear margin over runner-up.
            # This avoids aliasing similar names like James/Jamie.
            if first == best_first and (best_ratio - second_best_ratio) >= 0.05:
                return best

        if best and best_ratio >= 0.98:
            return best

        return raw

    # Canonicalize transcript lines and refresh participants from actual speakers
    seen: list[str] = []
    for line in report.get("full_transcript", []):
        sp = _resolve(line.get("speaker"))
        if sp:
            line["speaker"] = sp
            if sp not in seen:
                seen.append(sp)
    if seen:
        report["participants"] = seen

    # Canonicalize structured sections
    extra_people: list[str] = []
    for section in ["topic_timeline", "action_items", "decisions", "unresolved_questions"]:
        for item in report.get(section, []):
            if "speaker" in item:
                item["speaker"] = _resolve(item.get("speaker"))
                if isinstance(item.get("speaker"), str) and item["speaker"] not in extra_people:
                    extra_people.append(item["speaker"])
            if "owner" in item:
                item["owner"] = _resolve(item.get("owner"))
                if isinstance(item.get("owner"), str) and item["owner"] not in extra_people:
                    extra_people.append(item["owner"])

    if extra_people:
        report["participants"] = _unique_in_order([p for p in report.get("participants", []) if isinstance(p, str)] + extra_people)

    return report


def _ensure_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _normalize_report_schema(report: Any) -> dict:
    """Best-effort schema normalization for LLM output."""
    if not isinstance(report, dict):
        report = {}

    normalized: dict[str, Any] = {
        "meeting_title": report.get("meeting_title") if isinstance(report.get("meeting_title"), str) else None,
        "participants": [p for p in _ensure_list(report.get("participants")) if isinstance(p, str)],
        "one_paragraph_summary": report.get("one_paragraph_summary") if isinstance(report.get("one_paragraph_summary"), str) else None,
        "executive_summary": report.get("executive_summary") if isinstance(report.get("executive_summary"), str) else None,
        "topic_timeline": _normalize_report_items(report.get("topic_timeline"), text_keys=("topic",)),
        "action_items": _normalize_report_items(report.get("action_items"), text_keys=("text",)),
        "decisions": _normalize_report_items(report.get("decisions"), text_keys=("text",)),
        "unresolved_questions": _normalize_report_items(report.get("unresolved_questions"), text_keys=("question",)),
        "key_takeaways": [t for t in _ensure_list(report.get("key_takeaways")) if isinstance(t, str) and t.strip()],
        "risks": [t for t in _ensure_list(report.get("risks")) if isinstance(t, str) and t.strip()],
    }

    # Keep compatible extra fields if present.
    for key in ("duration_sec", "full_transcript"):
        if key in report:
            normalized[key] = report[key]

    return normalized


def _call_local_llm(prompt: str, system_prompt: str, timeout: int = 600) -> str:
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
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")


def generate_report(
    *,
    transcript_speaker_tagged: list[dict],
    screen_timeline: list[dict],
    screen_texts: list[str] | None = None,
    duration_sec: float | None = None,
    original_filename: str | None = None,
) -> dict:
    """
    Quality-first: ask an LLM for strict JSON and ground each structured item to timestamps.
    Local fallback uses heuristics so the pipeline always returns something.
    """
    logger = logging.getLogger(__name__)
    screen_texts = screen_texts or []

    # Build single source-of-truth speaker map once, then reuse end-to-end.
    speaker_name_map = _build_speaker_name_map(transcript_speaker_tagged, screen_texts)
    resolved_transcript = _apply_name_map_to_segments(transcript_speaker_tagged, speaker_name_map)

    # Compact inputs to fit within model context window.
    slim_transcript = [_slim_segment(s) for s in _compact_transcript(resolved_transcript)]

    # Build the full merged transcript for the report output
    full_transcript_lines = _build_transcript_lines(resolved_transcript)

    # Collect unique speakers for name mapping
    transcript_speakers = sorted({seg.get("speaker", "Speaker 1") for seg in resolved_transcript})

    # Only send screen_timeline entries that have actual data (not empty stubs)
    useful_timeline = [
        ev for ev in screen_timeline[:200]
        if ev.get("screen_state") or ev.get("evidence")
    ]

    # Concise prompt — uses short keys (s/e/sp/t) to save tokens
    prompt = (
        "Analyze the transcript and generate a concise, evidence-grounded meeting brief.\n\n"
        "## TRANSCRIPT\n"
        f"Each entry has: s=start_sec, e=end_sec, sp=speaker, t=text.\n"
        f"{json.dumps(slim_transcript, ensure_ascii=False)}\n\n"
    )

    if screen_texts:
        prompt += (
            "## OCR TEXT FROM VIDEO FRAMES (use ONLY to identify real names)\n"
            f"{json.dumps(screen_texts, ensure_ascii=False)}\n\n"
        )

    if useful_timeline:
        prompt += (
            "## SCREEN TIMELINE SIGNALS (optional visual context)\n"
            f"{json.dumps(useful_timeline, ensure_ascii=False)}\n\n"
        )

    prompt += (
        f"## MEETING DURATION: {duration_sec} seconds\n\n"
        "## OUTPUT (strict JSON)\n"
        "{\n"
        '  "meeting_title": "short title based on what was discussed",\n'
        '  "participants": ["real names from OCR, or keep Speaker 1/2/3 if unknown"],\n'
        '  "one_paragraph_summary": "2-4 sentence summary of the meeting",\n'
        '  "executive_summary": "one sentence executive summary",\n'
        '  "key_takeaways": ["3-5 concise bullets about what mattered most"],\n'
        '  "risks": ["0-3 concise risks, blockers, or open concerns"],\n'
        '  "topic_timeline": [{"time_sec": 0, "topic": "what was discussed", "speaker": "who"}],\n'
        '  "action_items": [{"time_sec": 0, "speaker": "who", "owner": "who|null", "text": "what", "evidence": "exact quote"}],\n'
        '  "decisions": [{"time_sec": 0, "speaker": "who", "text": "what", "evidence": "exact quote"}],\n'
        '  "unresolved_questions": [{"time_sec": 0, "speaker": "who", "question": "what", "evidence": "exact quote"}]\n'
        "}\n\n"
        "## RULES\n"
        "- Prioritize decisions, concrete next steps, blockers, and unresolved issues\n"
        "- Keep the summary concise and avoid repeating the same point in multiple sections\n"
        "- Topics = subjects DISCUSSED, not people's names\n"
        "- Every item must have a real timestamp from the transcript\n"
        "- Evidence must be an exact quote from what was spoken\n"
        "- Do NOT fabricate anything. If unknown, use null or an empty list\n"
        "- Keep speaker labels generic (Speaker 1/2/3) unless the transcript explicitly identifies a person by name\n"
        "- Never guess speaker names from OCR order or meeting context alone\n"
        "- OCR text is only a weak hint for confirming an already explicit name\n"
        "- Use neutral, factual language; no hype, no filler\n"
    )

    system_prompt = (
        "You are a precise meeting transcript analyst. "
        "Read the transcript and extract the minimum high-value meeting brief: title, summary, key takeaways, risks, topics, action items, decisions, and open questions. "
        "Favor accuracy over verbosity, deduplicate repeated points, and ground every structured item in the transcript. "
        "Only use a real person name when the transcript explicitly identifies that speaker or when there is direct confirmation from the transcript text. "
        "Do not infer names from OCR ordering or assume every speaker has a real name. Return ONLY valid JSON. Never hallucinate."
    )

    try:
        logger.info("LLM prompt size: %d chars, %d transcript segments", len(prompt), len(slim_transcript))

        text = ""
        last_exc: Exception | None = None
        for attempt in range(1, _LLM_MAX_RETRIES + 1):
            try:
                text = _call_local_llm(prompt, system_prompt, timeout=600)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("LLM call attempt %d/%d failed: %s", attempt, _LLM_MAX_RETRIES, exc)
                if attempt < _LLM_MAX_RETRIES:
                    time.sleep(_LLM_RETRY_BACKOFF_SEC * attempt)
        if last_exc is not None:
            raise last_exc

        logger.info("LLM response length: %d chars", len(text))
        parsed = _normalize_report_schema(_try_parse_json(text))

        parsed = _post_process_report(parsed, duration_sec, original_filename, full_transcript_lines)
        parsed["_llm_used"] = True
        parsed = _map_speaker_names_from_ocr(
            parsed,
            screen_texts,
            transcript_speakers,
            resolved_transcript,
            precomputed_name_map=speaker_name_map,
        )
        parsed = _reconcile_structured_speakers_by_time(parsed)
        parsed = _canonicalize_person_references(parsed)
        parsed = _finalize_report_quality(parsed)
        return parsed
    except Exception as exc:
        logger.error("LLM report generation failed: %s. Falling back to heuristic extract.", exc, exc_info=True)
        result = _heuristic_extract(resolved_transcript)
        result = _post_process_report(result, duration_sec, original_filename, full_transcript_lines)
        result["_llm_used"] = False
        result["_llm_error"] = str(exc)
        result = _map_speaker_names_from_ocr(
            result,
            screen_texts,
            transcript_speakers,
            resolved_transcript,
            precomputed_name_map=speaker_name_map,
        )
        result = _reconcile_structured_speakers_by_time(result)
        result = _canonicalize_person_references(result)
        result = _finalize_report_quality(result)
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
        name, _ = os.path.splitext(original_filename)
        report["meeting_title"] = name.replace("_", " ").replace("-", " ").strip()

    # Always include the full merged transcript
    report["full_transcript"] = full_transcript_lines

    return report


def _finalize_report_quality(report: dict) -> dict:
    """Add derived fields and enforce consistent high-signal output."""
    report["participants"] = _unique_in_order(_strip_empty_strings([str(p).strip() for p in _ensure_list(report.get("participants"))]))

    report["topic_timeline"] = _derive_topic_timeline(report)
    report["action_items"] = _dedupe_dicts_by_text(_normalize_report_items(report.get("action_items"), text_keys=("text",)), text_keys=("text",))
    report["decisions"] = _dedupe_dicts_by_text(_normalize_report_items(report.get("decisions"), text_keys=("text",)), text_keys=("text",))
    report["unresolved_questions"] = _dedupe_dicts_by_text(_normalize_report_items(report.get("unresolved_questions"), text_keys=("question",)), text_keys=("question",))

    if not report.get("key_takeaways"):
        report["key_takeaways"] = _derive_key_takeaways(report)
    else:
        report["key_takeaways"] = _strip_empty_strings(_unique_in_order([str(t).strip() for t in _ensure_list(report.get("key_takeaways"))]))[:5]

    if not report.get("risks"):
        report["risks"] = _derive_risks(report)
    else:
        report["risks"] = _strip_empty_strings(_unique_in_order([str(t).strip() for t in _ensure_list(report.get("risks"))]))[:3]

    if not report.get("executive_summary"):
        report["executive_summary"] = _derive_executive_summary(report)

    if not report.get("one_paragraph_summary") and report.get("executive_summary"):
        report["one_paragraph_summary"] = report["executive_summary"]

    return report
