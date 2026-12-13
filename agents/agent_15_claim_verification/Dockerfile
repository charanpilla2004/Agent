FROM python:3.11-slim

WORKDIR /app
COPY agents/agent_15_claim_verification/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app
ENV PYTHONPATH=/app
EXPOSE 8015

CMD ["uvicorn", "agents.agent_15_claim_verification.app.main:app", "--host", "0.0.0.0", "--port", "8015"]
