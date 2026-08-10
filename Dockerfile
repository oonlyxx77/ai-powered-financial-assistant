# Production image for the Financial Research Assistant API.
# Build:  docker build -t fra-api .
# Run:    docker run -p 8080:8080 --env-file .env fra-api
FROM python:3.12-slim

# Faster, quieter, no .pyc clutter
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# Install deps first (better layer caching)
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# App code + sample data (data/ is used only in fake-tools mode)
COPY app ./app
COPY data ./data
COPY eval ./eval

# Run as a non-root user
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

# Bind 0.0.0.0 and honor the platform-provided $PORT (App Runner/ECS/Fly all set it).
# No --reload in production.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
