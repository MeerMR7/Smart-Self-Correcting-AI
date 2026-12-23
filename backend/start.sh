#!/usr/bin/env bash
# One-command backend startup: creates venv if needed, installs deps,
# copies .env if missing, and launches uvicorn.
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "Installing dependencies (first run only takes a minute)..."
pip install --quiet --disable-pip-version-check -r requirements.txt

if [ ! -f ".env" ]; then
  echo "No .env found — copying .env.example. Edit it with your real API keys before chatting."
  cp .env.example .env
fi

echo ""
echo "Starting backend at http://localhost:8000  (docs at /docs)"
echo "Press CTRL+C to stop."
echo ""
uvicorn main:app --reload --host 0.0.0.0 --port 8000
