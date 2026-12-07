# syntax=docker/dockerfile:1
# =============================================================================
# DISCOVR Phase 6 images (local use only). Two targets:
#   api       FastAPI backend: query understanding + hybrid retrieval + XGBoost ranking
#   frontend  Streamlit UI (talks to the API over HTTP; no ML dependencies)
#
# Models, indexes and data are NOT copied into the images: docker-compose.yml mounts
# the existing models/, data/processed/ and data/synthetic/ directories read-only.
# Build and run with:  docker compose up --build
# =============================================================================

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# --------------------------------------------------------------------------- #
FROM base AS api
# libgomp: OpenMP runtime used by XGBoost and FAISS wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch: the default Linux wheel bundles CUDA (several GB).
RUN pip install "torch>=2.8,<3" --index-url https://download.pytorch.org/whl/cpu
# Install the dependencies declared in pyproject.toml (cached unless it changes), then
# drop the project package itself: the source is used from /app/src.
COPY pyproject.toml README.md LICENSE ./
COPY src/__init__.py src/__init__.py
RUN pip install ".[data,query,semantic,ml,serving]" && pip uninstall -y discovr
COPY configs ./configs
COPY src ./src
ENV PYTHONPATH=/app \
    DISCOVR_PROJECT_ROOT=/app \
    DISCOVR_API_HOST=0.0.0.0 \
    DISCOVR_API_PORT=8000 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1
EXPOSE 8000
CMD ["python", "-m", "src.api.main"]

# --------------------------------------------------------------------------- #
FROM base AS frontend
# Keep in sync with the "dashboard" / "serving" extras in pyproject.toml.
RUN pip install "streamlit>=1.48,<2" "httpx>=0.28,<1"
COPY src/__init__.py src/__init__.py
COPY src/api/__init__.py src/api/client.py src/api/
COPY dashboard ./dashboard
ENV PYTHONPATH=/app \
    DISCOVR_API_URL=http://api:8000
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", \
     "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
