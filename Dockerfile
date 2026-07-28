# ──────────────────────────────────────────────────────
# Dockerfile — Search Agent
# Build:  docker build -t search-agent .
# Run:    docker run -p 8000:8000 --env-file .env search-agent
# ──────────────────────────────────────────────────────

# ── Stage 1: Base image ───────────────────────────────
# python:3.11-slim keeps the image small (~150MB vs ~900MB for full)
FROM python:3.11-slim

# Best practice: don't run as root inside the container
# Security principle: least privilege
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# ── Install system deps first (cached layer) ──────────
# These rarely change, so Docker caches this layer.
# Only rebuild when you add a new system package.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Install Python dependencies ───────────────────────
# Copy only pyproject.toml first (separate layer from source code).
# WHY? Docker layer caching: if your code changes but dependencies
# don't, Docker reuses the pip install layer → much faster rebuilds.
COPY pyproject.toml ./

# Install the package in editable mode so src/ is importable
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e .

# ── Copy source code ──────────────────────────────────
# This layer is invalidated when code changes (expected).
COPY src/ ./src/
COPY api/ ./api/

# ── Switch to non-root user ───────────────────────────
RUN chown -R appuser:appuser /app
USER appuser

# ── Runtime configuration ─────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# API keys are injected at runtime via --env-file or env vars
# NEVER set API keys in Dockerfile

EXPOSE 8000

# ── Healthcheck ───────────────────────────────────────
# Docker / k8s will hit this endpoint to know if the container is alive
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Entrypoint ────────────────────────────────────────
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
