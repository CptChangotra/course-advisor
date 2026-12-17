#!/usr/bin/env sh
set -eu

echo "[startup] Loading UdS course graph into Neo4j..."
python -m scripts.load

echo "[startup] Starting FastAPI server on 0.0.0.0:8000..."
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
