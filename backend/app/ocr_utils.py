from __future__ import annotations

import logging
import os
import re
from collections import Counter
from difflib import SequenceMatcher

from .config import settings

# Initialize reader once lazily
_reader = None

def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        logger = logging.getLogger(__name__)
        try:
            import easyocr
            import torch
        except Exception as exc:
            raise RuntimeError(
                "easyocr is unavailable or misconfigured. Check the Python environment and OpenCV/PyTorch dependencies."
            ) from exc

        cuda_available = bool(torch.cuda.is_available())
        should_use_gpu = bool(settings.ocr_use_gpu and cuda_available)

        if settings.ocr_use_gpu and not cuda_available:
            logger.warning("OCR_USE_GPU is enabled but CUDA is unavailable; falling back to CPU OCR.")

        try:
            _reader = easyocr.Reader(["en"], gpu=should_use_gpu)
            logger.info("EasyOCR initialized with %s", "GPU" if should_use_gpu else "CPU")
        except Exception as exc:
            if should_use_gpu:
                logger.warning("EasyOCR GPU initialization failed (%s). Falling back to CPU.", exc)
                _reader = easyocr.Reader(["en"], gpu=False)
                logger.info("EasyOCR initialized with CPU fallback")
            else:
                raise
    return _reader


# Common UI/noise words that EasyOCR picks up from meeting apps
_NOISE_PATTERNS = re.compile(
    r"^(mute|unmute|share|screen|chat|participants?|recording|leave|join|"
    r"raise hand|reactions?|more|settings|view|gallery|speaker view|"
    r"meeting|zoom|teams|meet|webex|google|microsoft|am|pm|"
    r"\d{1,2}:\d{2}|\d{1,2}/\d{1,2}|\d+%|call|end|stop|start|host|co-host|"
    r"you|me|pin|unpin|spotlight|rename|remove|allow|admit|"
    r"\d+|\W+)$",
    re.IGNORECASE
)


def _is_likely_name(text: str) -> bool:
    """Filter out UI elements, timestamps, and non-name junk from OCR results."""
    text = text.strip()
    # Too short or too long to be a name
    if len(text) < 3 or len(text) > 50:
        return False
    # Matches common UI noise
    if _NOISE_PATTERNS.match(text):
        return False
    # Pure numbers or punctuation
    if not any(c.isalpha() for c in text):
        return False
    # Has at least one uppercase letter (names are typically capitalized)
    if not any(c.isupper() for c in text):
        return False
    return True


def _fuzzy_dedup(texts: list[str], threshold: float = 0.60) -> list[str]:
    """
    Group near-duplicate strings and keep the best spelling.
    Picks the most frequent spelling; tie-breaks by:
    1. Proper capitalization (has title-case words)
    2. Longest string (more complete name)
    """
    if not texts:
        return []

    groups: list[list[str]] = []
    for txt in texts:
        placed = False
        for group in groups:
            # Compare against every item in the group, use best ratio
            best_ratio = max(
                SequenceMatcher(None, txt.lower(), g.lower()).ratio()
                for g in group
            )
            if best_ratio >= threshold:
                group.append(txt)
                placed = True
                break
        if not placed:
            groups.append([txt])

    deduped = []
    for group in groups:
        counts = Counter(group)
        # Score: frequency, then title-case words, then length
        def _score(x: str) -> tuple:
            title_words = sum(1 for w in x.split() if w and w[0].isupper())
            return (counts[x], title_words, len(x))
        best = max(counts.keys(), key=_score)
        deduped.append(best)

    return sorted(deduped)


def extract_screen_texts(keyframes: list[dict], max_samples: int = 20) -> list[str]:
    """
    Sample up to `max_samples` keyframes uniformly from the timeline.
    Extract text using easyocr, filter out UI noise, fuzzy-dedup
    near-duplicates, and return a clean list of likely participant names.
    """
    logger = logging.getLogger(__name__)
    if not keyframes:
        return []

    step = max(1, len(keyframes) // max_samples)
    sampled = keyframes[::step][:max_samples]

    all_texts: list[str] = []
    try:
        reader = _get_reader()
        for kf in sampled:
            path = kf.get("frame_path")
            if path and os.path.exists(path):
                results = reader.readtext(path, detail=0)
                for txt in results:
                    cleaned = txt.strip()
                    if _is_likely_name(cleaned):
                        all_texts.append(cleaned)
    except Exception as e:
        logger.error(f"OCR extraction failed: {e}", exc_info=True)

    # Fuzzy dedup to collapse OCR misreads of the same name
    final_texts = _fuzzy_dedup(all_texts)
    logger.info(f"OCR: {len(all_texts)} raw -> {len(final_texts)} deduped from {len(sampled)} frames: {final_texts}")
    return final_texts
