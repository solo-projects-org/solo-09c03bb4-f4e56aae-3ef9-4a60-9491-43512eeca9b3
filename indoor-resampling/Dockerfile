# Runtime image for the resampling audit + shard ESS API.
#
# Runtime dependencies are vendored under ./vendor (wheels installed for the
# image's Python 3.11 on this platform), so the image build needs no network
# access to package indexes.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/vendor:/app \
    COORDINATOR_DB=/data/frames.json

WORKDIR /app

# Vendored runtime deps first (layer caching), then the application package.
COPY vendor /app/vendor
COPY app /app/app

# Persisted shard-coordination state (survives container restarts when the
# docker-compose named volume is mounted at /data).
RUN mkdir -p /data && \
    useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /data
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
