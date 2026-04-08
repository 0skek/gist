# Local Meeting Intelligence (Prototype)

A local-first, quality-focused pipeline for processing meeting recordings (.mp4) into structured, insight-rich reports.

## Features
- **Video to Audio/Keyframes**: Automatic extraction for context.
- **Whisper Transcription**: High-quality local transcription using `faster-whisper`.
- **Speaker Diarization**: Speaker identification via `pyannote.audio`.
- **Ollama Fusion**: LLM-driven report generation from combined transcript and visual cues.

---

## Prerequisites

1.  **Python 3.10+**
2.  **FFmpeg**: Required for audio/video extraction.
3.  **Redis**: Required as the Celery message broker.
4.  **Ollama**: Required for local LLM processing.

---

## Installation

### 1. Clone & Set Up Environment
```bash
git clone <repo-url>
cd gist
python3 -m venv venv
source venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Configure `.env`
Copy the example and fill in your values:
```bash
cp .env.example .env
```

Open `.env` and configure the variables. The example file comes with sensible defaults — you only need to change values specific to your setup (e.g. `HF_TOKEN` for speaker diarization).

| Variable | Description |
|---|---|
| `STORAGE_ROOT` | Directory for job artifacts |
| `FFMPEG_BIN` | Path to `ffmpeg` binary |
| `FFPROBE_BIN` | Path to `ffprobe` binary |
| `WHISPER_MODEL` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large`) |
| `WHISPER_COMPUTE_TYPE` | Compute type (`float16`, `int8`, etc.) |
| `WHISPER_LANGUAGE` | Language code (leave empty for auto-detect) |
| `DIARIZATION_MODEL` | PyAnnote model name |
| `HF_TOKEN` | Hugging Face token (required for speaker diarization) |
| `LOCAL_LLM_BASE_URL` | Ollama API URL |
| `LOCAL_LLM_MODEL` | Ollama model to use |
| `CELERY_BROKER_URL` | Redis broker URL |
| `CELERY_RESULT_BACKEND` | Redis result backend URL |

---

## Running the Prototype

You need **three terminals** (or use `&` to background processes):

### 1. Start Redis
```bash
redis-server
# OR via Docker
docker run -d -p 6379:6379 redis:latest
```

### 2. Start the Celery Worker
```bash
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.
celery -A backend.app.worker worker --loglevel=info
```

### 3. Start the FastAPI Server
```bash
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Or start the full stack from the project root:
```bash
./start
```

### 4. Ensure Ollama is Ready
```bash
ollama run mistral:7b
```

---

## Usage

### Upload a Meeting
```bash
curl -X POST http://localhost:8000/api/jobs \
  -F "file=@meeting.mp4"
```

### Check Status
```bash
curl http://localhost:8000/api/jobs/<job_id>
```

### Download Report
```bash
curl http://localhost:8000/api/jobs/<job_id>/report
```

---

## API Documentation
Once the server is running, visit:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
