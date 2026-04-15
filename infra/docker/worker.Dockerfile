FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml /app/
RUN pip install --upgrade pip && pip install .

COPY backend /app/backend
COPY knowledge /app/knowledge
COPY ml /app/ml
COPY shared /app/shared
COPY configs /app/configs

CMD ["python", "-m", "backend.workers.temporal.runner"]
