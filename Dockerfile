# ── Stage 1: builder ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime
RUN useradd --uid 1001 --create-home appuser
USER appuser
WORKDIR /home/appuser/app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY --chown=appuser:appuser . .

# Runtime env vars (override at deploy time via Kubernetes Secrets)
ENV PORT="3000"
ENV LOG_LEVEL="INFO"
ENV CONFIGURATION_PATH="/home/appuser/app/configuration.json"
# MONGODB_CLUSTER_URI, LLM_API_KEY, EMBEDDINGS_API_KEY — set via K8s Secret

EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD curl -f http://localhost:3000/-/health || exit 1

ENTRYPOINT ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port $PORT --workers 2"]
