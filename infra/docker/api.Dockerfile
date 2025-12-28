FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1

COPY pyproject.toml /app/
RUN pip install --upgrade pip && pip install .

COPY backend /app/backend
COPY knowledge /app/knowledge
COPY ml /app/ml
COPY shared /app/shared
COPY configs /app/configs
COPY docs /app/docs
COPY scripts /app/scripts

CMD ["uvicorn", "backend.api.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
