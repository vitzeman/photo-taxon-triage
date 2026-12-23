# Stage 1: Build React + Vite + Tailwind SPA
FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python backend serving FastAPI API + built SPA
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    IMAGES_DIR=/images \
    DATA_DIR=/data \
    TAXONOMY_PATH=/config/taxonomy.example.yaml \
    THUMBNAIL_DIR=/data/thumbnails \
    OLLAMA_BASE_URL=http://ollama:11434 \
    OLLAMA_MODEL=clef-flash \
    MAX_INFERENCE_DIM=1024 \
    MAX_QUESTIONS_PER_REQUEST=24

RUN apt-get update && apt-get install -y --no-install-recommends \
    libheif1 \
    libjpeg62-turbo \
    libwebp7 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN pip install .

COPY config/ ./config/
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

RUN mkdir -p /data/thumbnails /images /config

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "image_classifier.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
