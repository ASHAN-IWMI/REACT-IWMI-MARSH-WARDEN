#!/usr/bin/env bash
# start.sh — launch backend + frontend in parallel
set -e

echo "🌿 Starting Marsh Warden..."

# Backend
(
  cd backend
  if [ ! -d venv ]; then python3 -m venv venv; fi
  source venv/bin/activate
  pip install -q -r requirements.txt
  echo "✅ Backend dependencies ready"
  python app.py &
  BACKEND_PID=$!
  echo "🟢 Backend running (PID $BACKEND_PID) on http://localhost:5000"
)

sleep 2

# Frontend
(
  cd frontend
  if [ ! -d node_modules ]; then npm install; fi
  echo "✅ Frontend dependencies ready"
  npm run dev
)
