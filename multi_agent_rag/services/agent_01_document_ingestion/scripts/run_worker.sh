#!/usr/bin/env bash
set -e

echo "Starting Celery worker for Agent 01 - Document Ingestion..."
celery -A multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app.celery_app worker \
  --loglevel=INFO \
  -Q document_ingestion \
  --concurrency=4

