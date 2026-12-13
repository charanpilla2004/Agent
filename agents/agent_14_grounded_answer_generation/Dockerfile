FROM python:3.11-slim

WORKDIR /app
COPY agents/agent_14_grounded_answer_generation/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8014
CMD ["uvicorn", "agents.agent_14_grounded_answer_generation.app.main:app", "--host", "0.0.0.0", "--port", "8014"]
