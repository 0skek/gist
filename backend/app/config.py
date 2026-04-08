from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (two levels up from this file).
_env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_env_path)


_DEFAULT_CORS_ORIGINS = (
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:8008",
    "http://127.0.0.1:8008",
)


def _get_env(key: str, default: str | None = None) -> str | None:
    value = os.environ.get(key)
    if value is None or value == "":
        return default
    return value


def _require(key: str, default: str | None = None) -> str:
    """Read an environment variable; fall back to a default or raise."""
    value = _get_env(key, default)
    if value is None:
        raise RuntimeError(f"Missing required env var: {key}  (check your .env file)")
    return value


def _parse_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None, *, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    return parsed or default


@dataclass(frozen=True)
class Settings:
    """Centralized runtime configuration with safe local defaults."""

    # Storage
    storage_root: str = _require("STORAGE_ROOT", "backend/data")

    # Audio/video processing
    ffmpeg_bin: str = _require("FFMPEG_BIN", "ffmpeg")
    ffprobe_bin: str = _require("FFPROBE_BIN", "ffprobe")
    keyframe_interval_sec: float = float(_require("KEYFRAME_INTERVAL_SEC", "4.0"))
    keyframe_max_height: int = int(_require("KEYFRAME_MAX_HEIGHT", "720"))

    # Whisper (transcription)
    whisper_model: str = _require("WHISPER_MODEL", "base")
    whisper_compute_type: str = _require("WHISPER_COMPUTE_TYPE", "int8")
    whisper_language: str | None = _get_env("WHISPER_LANGUAGE") or None
    whisper_beam_size: int = int(_require("WHISPER_BEAM_SIZE", "5"))
    whisper_temperature: float = float(_require("WHISPER_TEMPERATURE", "0.0"))

    # PyAnnote diarization
    diarization_model: str = _require("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
    hf_token: str | None = _get_env("HF_TOKEN") or None

    # Local LLM (Ollama)
    local_llm_base_url: str = _require("LOCAL_LLM_BASE_URL", "http://localhost:11434")
    local_llm_model: str = _require("LOCAL_LLM_MODEL", "mistral:7b")

    # OCR
    ocr_use_gpu: bool = _parse_bool(_get_env("OCR_USE_GPU"), default=True)

    # Celery / Redis
    celery_broker_url: str = _require("CELERY_BROKER_URL", "redis://localhost:6379/0")
    celery_result_backend: str = _require("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")

    # API / UI
    cors_origins: tuple[str, ...] = _parse_csv(_get_env("CORS_ORIGINS"), default=_DEFAULT_CORS_ORIGINS)
    enable_admin_db: bool = _parse_bool(_get_env("ENABLE_ADMIN_DB"), default=False)

    @property
    def api_host(self) -> str:
        return _get_env("HOST", "0.0.0.0") or "0.0.0.0"

    @property
    def api_port(self) -> int:
        return int(_get_env("PORT", "8008") or "8008")


settings = Settings()

