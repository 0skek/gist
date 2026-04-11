# Local Meeting Intelligence (Prototype)

Upload a meeting recording and automatically get:
- A **transcript** of what was said
- **Who said what** (speaker identification)
- An **AI-generated report** summarizing the meeting

Everything runs on your computer locally. No cloud services needed.

---

## What You Need to Install First

Before you start, download and install these four tools. They only take a few minutes:

### 1. **Python** (the programming language we use)
- Download from: https://www.python.org/downloads/
- **IMPORTANT**: During installation, check the box that says "Add Python to PATH"
- Verify it worked by opening Terminal/Command Prompt and typing: `python --version`

### 2. **FFmpeg** (extracts audio from videos)
- **macOS**: `brew install ffmpeg`
- **Windows**: Download from https://ffmpeg.org/download.html and add to PATH
- **Linux**: `sudo apt-get install ffmpeg`

### 3. **Redis** (a helper service that manages background jobs)
- **macOS**: `brew install redis`
- **Windows**: Download from https://github.com/microsoftarchive/redis/releases
- **Linux**: `sudo apt-get install redis-server`

### 4. **Ollama** (runs the AI model locally)
- Download from: https://ollama.ai
- After install, run: `ollama run mistral:7b`
- This downloads a ~4GB AI model (first time only, takes a few minutes)

---

## Installation Steps

### Step 1: Get the Code
Open Terminal/Command Prompt and run:
```bash
git clone <repo-url>
cd gist
```

### Step 2: Create a Workspace (Optional)
Think of this as a separate Python environment just for this project:
```bash
python -m venv venv
```

Activate it:
- **macOS/Linux**: `source venv/bin/activate`
- **Windows**: `venv\Scripts\activate`

### Step 3: Install Dependencies
```bash
pip install -r backend/requirements.txt
```

This downloads all the Python libraries we need. First time takes a few minutes.

### Step 4: Create Configuration File
```bash
cp .env.example .env
```

Open the `.env` file in a text editor. You only need to change ONE thing if you don't have a Hugging Face account:
- Find the line with `HF_TOKEN`
- Leave it empty for now (you can get a free token later from https://huggingface.co/settings/tokens)

Everything else should have good defaults.

---

## Running It (First Time)

You need to open **4 different Terminal/Command Prompt windows** and start each one. Leave them all running:

### Window 1: Start Redis
```bash
redis-server
```
You should see something like: `* Ready to accept connections`

### Window 2: Start the Background Job Worker
```bash
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.
celery -A backend.app.worker worker --loglevel=info
```
(On Windows, use `set PYTHONPATH=%PYTHONPATH:%;.%` instead)

You should see: `celery@... ready to accept tasks`

### Window 3: Start the Web Server
```bash
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```
(On Windows, use `set PYTHONPATH=%PYTHONPATH:%;.%` instead)

You should see: `Uvicorn running on http://127.0.0.1:8000`

### Window 4: Make Sure Ollama is Running
```bash
ollama run mistral:7b
```

---

## Using It

Once all 4 windows show their "ready" messages, open a new Terminal/Command Prompt window and:

### Upload a Meeting File
```bash
curl -X POST http://localhost:8000/api/jobs \
  -F "file=@meeting.mp4"
```

You'll get back a long ID number. Copy it.

### Check Status
```bash
curl http://localhost:8000/api/jobs/<paste-id-here>
```

Replace `<paste-id-here>` with the ID from the upload. Keep checking until you see `"status": "completed"`

### Download Your Report
```bash
curl http://localhost:8000/api/jobs/<paste-id-here>/report
```

---

## Easier Way (If You Have All 4 Running)

Once you've done the 4 windows thing once, you can use the auto-start script:

```bash
./start.sh
```

This starts everything for you. Still need to keep the terminal open.

---

## Web Interface

After the web server starts (Window 3), you can also visit these in your browser:

- **Interactive API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative API Docs**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

You can upload files and check status from there instead of using the command line.

---

## Troubleshooting

**"Python not found"**
- You didn't check "Add to PATH" during installation. Reinstall Python.

**"Redis server already in use"**
- You already have Redis running. You only need one instance.

**"Ollama connection failed"**
- Make sure Ollama is running in Window 4 before trying to upload.

**"pip install failed"**
- Make sure you're in the `venv` (activated in Step 2) first.

**Slow first run**
- First time downloading the AI model takes 10-30 minutes depending on internet. Be patient.
