#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Verify runtime prerequisites early.
if [[ ! -d "venv" ]]; then
	echo "Virtual environment not found at $DIR/venv"
	echo "Create it with: python3 -m venv venv && source venv/bin/activate && pip install -r backend/requirements.txt"
	exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
	echo "Docker is required to start Redis automatically."
	exit 1
fi

# Activate virtual environment
# shellcheck disable=SC1091
source venv/bin/activate
export PYTHONPATH="$DIR:${PYTHONPATH:-}"

REDIS_CONTAINER_NAME="gist-redis"
REQUESTED_API_PORT="${PORT:-}"

port_open() {
	local port="$1"
	(echo > "/dev/tcp/127.0.0.1/${port}") >/dev/null 2>&1
}

choose_api_port() {
	if [[ -n "$REQUESTED_API_PORT" ]]; then
		echo "$REQUESTED_API_PORT"
		return
	fi

	for candidate in 8008 8000 8080; do
		if ! port_open "$candidate"; then
			echo "$candidate"
			return
		fi
	done

	echo "8008"
}

redis_port_open() {
	(echo > /dev/tcp/127.0.0.1/6379) >/dev/null 2>&1
}

cleanup() {
	kill "${CELERY_PID:-}" "${UVICORN_PID:-}" 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM

echo "Starting Redis (Docker)..."
if redis_port_open; then
	echo "Redis already available on 127.0.0.1:6379"
else
	docker start "$REDIS_CONTAINER_NAME" 2>/dev/null || docker run -d -p 6379:6379 --name "$REDIS_CONTAINER_NAME" redis:alpine >/dev/null
fi

echo "Starting Celery worker..."
celery -A backend.app.worker:celery_app worker --loglevel=info -n "gist-$$-$(date +%s)@${HOSTNAME:-local}" &
CELERY_PID=$!

API_PORT="$(choose_api_port)"
if [[ -z "$REQUESTED_API_PORT" && "$API_PORT" != "8008" ]]; then
	echo "Default port 8008 is busy; falling back to ${API_PORT}."
fi

echo "Starting FastAPI server on port ${API_PORT}..."
uvicorn backend.app.main:app --host "${HOST:-0.0.0.0}" --port "$API_PORT" &
UVICORN_PID=$!

echo ""
echo "✅ All services running!"
echo "   API:     http://localhost:${API_PORT}"
echo "   Swagger: http://localhost:${API_PORT}/docs"
echo ""
echo "Press Ctrl+C to stop all services."

wait
