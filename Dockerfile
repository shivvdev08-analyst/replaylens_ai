# ReplayLens AI backend (FastAPI). Build from the repo root:
#   docker build -t replaylens-ai .
# Or use docker-compose.yml, which also builds the Next.js frontend.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    REPLAYLENS_DB_PATH=/data/replaylens.db

WORKDIR /app

# Dependencies first so code changes don't bust the pip layer cache.
# requirements-postgres.txt is included so REPLAYLENS_DATABASE_URL works
# in the image without a rebuild; SQLite remains the default store.
COPY requirements.txt requirements-postgres.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-postgres.txt

COPY app ./app
COPY static ./static
COPY examples ./examples

# Run unprivileged; /data holds the SQLite file (a named volume in compose,
# so traces survive container recreation).
RUN useradd --create-home --uid 10001 replaylens \
    && mkdir -p /data \
    && chown -R replaylens:replaylens /app /data
USER replaylens

EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
