
# --------------------------------------------------
# BASE IMAGE
# --------------------------------------------------

FROM python:3.11-slim


# --------------------------------------------------
# PYTHON CONFIGURATION
# --------------------------------------------------

ENV PYTHONDONTWRITEBYTECODE=1

ENV PYTHONUNBUFFERED=1

WORKDIR /app


# --------------------------------------------------
# SYSTEM DEPENDENCIES
# --------------------------------------------------

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*


# --------------------------------------------------
# PYTHON DEPENDENCIES
# --------------------------------------------------

COPY requirements-api.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt


# --------------------------------------------------
# APPLICATION SOURCE CODE
# --------------------------------------------------

COPY src/ ./src/


# --------------------------------------------------
# DEPLOYMENT MODEL
# --------------------------------------------------

COPY artifacts/deployment/ ./artifacts/deployment/


# --------------------------------------------------
# RUNTIME DIRECTORIES AND PERMISSIONS
# --------------------------------------------------

RUN mkdir -p /app/artifacts/predictions \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app


# --------------------------------------------------
# SECURITY
# --------------------------------------------------

USER appuser


# --------------------------------------------------
# PORT CONFIGURATION
# --------------------------------------------------

EXPOSE 8000


# --------------------------------------------------
# START FASTAPI APPLICATION
# --------------------------------------------------

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]