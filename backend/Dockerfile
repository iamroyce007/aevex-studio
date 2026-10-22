# AEVEX Studio backend: API server and Celery worker share this image.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY aevex ./aevex
RUN pip install --no-cache-dir -e . && aevex models download

ENV AEVEX_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
CMD ["aevex", "serve", "--host", "0.0.0.0", "--port", "8000"]
