# Multi-stage build: React + TypeScript frontend -> FastAPI + ML backend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY tests/ ./tests/
COPY app.py ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Pre-build synthetic dataset, extraction benchmark, and ML artifact in image
RUN python -c "from src.data_gen import load_synthetic_dataset; from src.model import load_model_artifact; from src.extractor import build_and_evaluate_extraction_benchmark; load_synthetic_dataset(); load_model_artifact(); build_and_evaluate_extraction_benchmark()"

EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
