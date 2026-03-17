# ─────────────────────────────────────────────────────────────────────────────
# Multi-stage Dockerfile
# Stage 1: builder  — installs Python dependencies
# Stage 2: runtime  — lean production image
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps for torch + yfinance
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libssl-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into /app/wheels
COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip wheel --no-cache-dir --wheel-dir /app/wheels -r requirements.txt


# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Copy pre-built wheels
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache-dir --find-links /wheels /wheels/*.whl \
 && rm -rf /wheels

# Copy project source
COPY . .

# Create writable directories
RUN mkdir -p /app/data /app/models \
 && chown -R appuser:appuser /app

USER appuser

# Environment
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app

# Expose FastAPI port
EXPOSE 8000

# Default: run FastAPI API server
# Override CMD to run Streamlit:
#   docker run ... streamlit run dashboard/app.py --server.port 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
