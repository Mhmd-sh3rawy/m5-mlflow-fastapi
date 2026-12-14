FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.txt

COPY m5svc ./m5svc
COPY web ./web
COPY scripts ./scripts
COPY config ./config
COPY ensemble.json* models_manifest.json* selection_report.md* test_metrics.json* ./

RUN mkdir -p /app/data/jobs

EXPOSE 8000

CMD ["uvicorn", "m5svc.api:app", "--host", "0.0.0.0", "--port", "8000"]
