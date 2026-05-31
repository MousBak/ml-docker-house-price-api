FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && pip install --prefix=/install --no-cache-dir -r requirements.txt

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8001

WORKDIR /app

COPY --from=builder /install /usr/local

RUN useradd --create-home --shell /bin/bash appuser

COPY . .

RUN mkdir -p models reports data/processed \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=20s \
    CMD python scripts/healthcheck.py

CMD ["sh", "-c", "test -f ${MODEL_PATH:-models/house_price_model.joblib} || python scripts/train_model.py && uvicorn house_price_api.main:app --host 0.0.0.0 --port ${PORT:-8001}"]

