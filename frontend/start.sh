#!/usr/bin/env bash
# One-command frontend startup: installs deps, copies .env.local if missing,
# and launches the Next.js dev server.
set -e
cd "$(dirname "$0")"

if [ ! -f ".env.local" ]; then
  echo "No .env.local found — copying .env.local.example."
  cp .env.local.example .env.local
fi

if [ ! -d "node_modules" ]; then
  echo "Installing dependencies (first run only takes a minute)..."
  npm install
fi

echo ""
echo "Starting frontend at http://localhost:3000"
echo "Make sure the backend is already running at http://localhost:8000"
echo "Press CTRL+C to stop."
echo ""
npm run dev
