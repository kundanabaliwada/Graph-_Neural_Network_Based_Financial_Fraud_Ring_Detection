FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && pip install --no-cache-dir --force-reinstall torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY backend/app /app/app

ENV PYTHONPATH=/app
ENV DATA_DIR=/data
ENV DATABASE_URL=sqlite:////data/neurotrace.db
ENV CORS_ORIGINS=http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:43127,http://localhost:43127

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --retries=5 CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
