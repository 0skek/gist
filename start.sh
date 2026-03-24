#!/bin/bash
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Activate virtual environment
source venv/bin/activate
export PYTHONPATH="$DIR:$PYTHONPATH"

# Kill any stale workers from previous runs
pkill -9 -f "celery.*worker" 2>/dev/null || true
pkill -9 -f "uvicorn.*main:app" 2>/dev/null || true
sleep 1

echo "Starting Redis (Docker)..."
docker start frontend-redis-1 2>/dev/null || docker run -d -p 6379:6379 --name gist-redis redis:alpine

echo "Starting Celery worker..."
celery -A backend.app.worker worker --loglevel=info &
CELERY_PID=$!

echo "Starting FastAPI server on port 8008..."
uvicorn backend.app.main:app --host 0.0.0.0 --port 8008 &
UVICORN_PID=$!

echo ""
echo "✅ All services running!"
echo "   API:     http://localhost:8008"
echo "   Swagger: http://localhost:8008/docs"
echo ""
echo "Press Ctrl+C to stop all services."

trap "kill $CELERY_PID $UVICORN_PID 2>/dev/null; echo 'Stopped.'; exit" SIGINT SIGTERM
wait
