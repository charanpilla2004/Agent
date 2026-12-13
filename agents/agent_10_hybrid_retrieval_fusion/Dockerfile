FROM python:3.13-slim

WORKDIR /app

COPY agents/agent_10_hybrid_retrieval_fusion/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY agents ./agents
COPY database ./database
COPY shared ./shared

EXPOSE 8010

CMD ["uvicorn", "agents.agent_10_hybrid_retrieval_fusion.app.main:app", "--host", "0.0.0.0", "--port", "8010"]
