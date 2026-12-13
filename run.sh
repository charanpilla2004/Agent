#!/usr/bin/env bash
# Quickstart script for Agent 01 Document Ingestion & Multi-Agent Chat
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

PORT="${PORT:-8050}"
export PYTHONPATH="$DIR:$PYTHONPATH"

echo "=========================================================="
echo " Starting Multi-Agent RAG System"
echo " 📁 Architecture Structure:"
echo "   - Frontend:  frontend/ (SPA & Login Portal)"
echo "   - Backend:   backend/  (FastAPI REST Gateways)"
echo "   - Database:  database/ (SQLite & Repositories)"
echo "   - Agents:    agents/   (Autonomous Multi-Agent Pipelines)"
echo " 🌐 Interactive UI:   http://localhost:${PORT}"
echo " 🔐 Login & Signup:   http://localhost:${PORT}/login"
echo " 📖 Swagger API Docs: http://localhost:${PORT}/docs"
echo "=========================================================="

python3 -m uvicorn backend.main:app \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --reload
