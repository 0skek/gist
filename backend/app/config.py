from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (two levels up from this file).
_env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_env_path)


def _require(key: str) -> str:
    """Read a required environment variable; raise if missing."""
    val = os.environ.get(key)
    if not val:
        raise RuntimeError(f"Missing required env var: {key}  (check your .env file)")
    return val


@dataclass(frozen=True)
class Settings:
    # Storage
    storage_root: str = _require("STORAGE_ROOT")

    # Audio/video processing
    ffmpeg_bin: str = _require("FFMPEG_BIN")
    ffprobe_bin: str = _require("FFPROBE_BIN")
    keyframe_interval_sec: float = float(_require("KEYFRAME_INTERVAL_SEC"))
    keyframe_max_height: int = int(_require("KEYFRAME_MAX_HEIGHT"))

    # Whisper (transcription)
    whisper_model: str = _require("WHISPER_MODEL")
    whisper_compute_type: str = _require("WHISPER_COMPUTE_TYPE")
    whisper_language: str | None = os.environ.get("WHISPER_LANGUAGE") or None
    whisper_beam_size: int = int(_require("WHISPER_BEAM_SIZE"))
    whisper_temperature: float = float(_require("WHISPER_TEMPERATURE"))

    # PyAnnote diarization
    diarization_model: str = _require("DIARIZATION_MODEL")
    hf_token: str | None = os.environ.get("HF_TOKEN") or None

    # Local LLM (Ollama)
    local_llm_base_url: str = _require("LOCAL_LLM_BASE_URL")
    local_llm_model: str = _require("LOCAL_LLM_MODEL")


settings = Settings()

