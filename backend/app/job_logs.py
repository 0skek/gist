from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

from .storage import job_paths


def _log_path(job_id: str) -> str:
    return os.path.join(job_paths(job_id).artifacts_dir, "job.log.ndjson")


def append_job_log(
    job_id: str,
    message: str,
    *,
    level: str = "INFO",
    stage: str | None = None,
    progress_percent: int | None = None,
    status: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "message": message,
    }
    if stage is not None:
        payload["stage"] = stage
    if progress_percent is not None:
        payload["progress_percent"] = int(progress_percent)
    if status is not None:
        payload["status"] = status
    if extra:
        payload["extra"] = extra

    path = _log_path(job_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_job_logs(job_id: str, limit: int = 300) -> list[dict[str, Any]]:
    path = _log_path(job_id)
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out: list[dict[str, Any]] = []
    for line in lines[-max(1, int(limit)):]:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            if isinstance(data, dict):
                out.append(data)
        except json.JSONDecodeError:
            out.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "level": "INFO",
                    "message": line,
                }
            )
    return out
