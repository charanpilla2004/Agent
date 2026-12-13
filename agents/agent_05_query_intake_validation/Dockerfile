FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

EXPOSE 8005

CMD ["uvicorn", "agents.agent_05_query_intake_validation.app.main:app", "--host", "0.0.0.0", "--port", "8005"]
