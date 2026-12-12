FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY data/ ./data/
COPY pyproject.toml .

ENV PYTHONPATH=/app/src
ENV USE_MOCK_LLM=true
EXPOSE 8000
CMD ["uvicorn", "whatsapp_ai_agent.app:app", "--host", "0.0.0.0", "--port", "8000"]
