from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Local-first defaults; swap these to server later.
    storage_root: str = os.getenv("STORAGE_ROOT", "backend/data")

    # Audio/video processing
    ffmpeg_bin: str = os.getenv("FFMPEG_BIN", "ffmpeg")
    ffprobe_bin: str = os.getenv("FFPROBE_BIN", "ffprobe")
    keyframe_interval_sec: float = float(os.getenv("KEYFRAME_INTERVAL_SEC", "4.0"))
    keyframe_max_height: int = int(os.getenv("KEYFRAME_MAX_HEIGHT", "720"))

    # Whisper (quality-first defaults)
    whisper_model: str = os.getenv("WHISPER_MODEL", "medium")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "float16")
    whisper_language: str | None = os.getenv("WHISPER_LANGUAGE", "") or None
    whisper_beam_size: int = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
    whisper_temperature: float = float(os.getenv("WHISPER_TEMPERATURE", "0.0"))

    # PyAnnote diarization
    diarization_model: str = os.getenv(
        "DIARIZATION_MODEL",
        "pyannote/speaker-diarization-3.1",
    )
    # WARNING: PyAnnote often requires a Hugging Face token for the model weights.
    hf_token: str | None = os.getenv("HF_TOKEN", "") or None

    # Local LLM fusion (quality-first; assumes Ollama running, but supports fallback)
    local_llm_base_url: str = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434")
    local_llm_model: str = os.getenv("LOCAL_LLM_MODEL", "mistral:7b")


settings = Settings()

