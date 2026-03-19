from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .config import settings


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _try_parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        m = _JSON_OBJECT_RE.search(text.strip())
        if not m:
            raise
        return json.loads(m.group(0))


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
                {
                    "time_sec": t,
                    "speaker": speaker,
                    "owner": None,
                    "text": text,
                    "evidence": text,
                }
            )
        elif "decision" in lower or lower.startswith(("we decided", "decision:", "agreed", "approved")):
            decisions.append({"time_sec": t, "speaker": speaker, "text": text, "evidence": text})
        elif lower.startswith(("open question:", "unresolved:", "still:", "we need to", "pending", "debate:")):
            unresolved.append(
                {
                    "time_sec": t,
                    "speaker": speaker,
                    "question": text,
                    "evidence": text,
                }
            )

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


def generate_report(
    *,
    transcript_speaker_tagged: list[dict],
    screen_timeline: list[dict],
    duration_sec: float | None = None,
) -> dict:
    """
    Quality-first: ask an LLM for strict JSON and ground each structured item to timestamps.
    Local fallback uses heuristics so the pipeline always returns something.
    """
    prompt = {
        "task": "Generate a structured meeting report in strict JSON.",
        "inputs": {
            "duration_sec": duration_sec,
            "transcript_speaker_tagged": transcript_speaker_tagged,
            "screen_timeline": screen_timeline,
        },
        "output_schema": {
            "meeting_title": "string|null",
            "participants": "array<string>",
            "duration_sec": "number|null",
            "one_paragraph_summary": "string|null",
            "topic_timeline": "array<{time_sec:number, topic:string, speaker?:string|null, screen_state?:string|null}>",
            "action_items": "array<{time_sec:number, speaker:string, owner:string|null, text:string, evidence:string}>",
            "decisions": "array<{time_sec:number, speaker:string, text:string, evidence:string}>",
            "unresolved_questions": "array<{time_sec:number, speaker:string, question:string, evidence:string}>",
        },
        "constraints": [
            "Ground every action item/decision/unresolved question to a specific timestamp (time_sec).",
            "Evidence should quote or closely paraphrase the relevant transcript segment.",
            "If a field is unknown, set it to null (not guess).",
            "Use screen_timeline if present to improve slide/screen grounding, but never fabricate screen states.",
        ],
    }

    system_prompt = (
        "You are a meeting intelligence extraction system. "
        "Return ONLY valid JSON that matches the schema."
    )

    # Quality-first default: use local LLM via Ollama if available.
    try:
        resp = httpx.post(
            f"{settings.local_llm_base_url}/api/generate",
            json={
                "model": settings.local_llm_model,
                "prompt": json.dumps(prompt, ensure_ascii=False),
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")
        parsed = _try_parse_json(text)
        return parsed
    except Exception:
        # Fallback keeps pipeline useful even if LLM is down.
        return _heuristic_extract(transcript_speaker_tagged)

