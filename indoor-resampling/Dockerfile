# Runtime image for the systematic-resampling audit API.
# Runtime dependencies are vendored under ./vendor (cp311 manylinux wheels),
# so the image build needs no network access to package indexes.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/vendor

WORKDIR /app

# Vendored runtime deps first (layer caching), then the application package.
COPY vendor /app/vendor
COPY app /app/app

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
