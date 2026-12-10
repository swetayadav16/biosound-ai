FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production

WORKDIR /app

# Install libsndfile and ffmpeg so soundfile/audio decoding works across WAV/OGG/MP3/FLAC.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY shared/ /app/shared/
COPY ml/__init__.py /app/ml/__init__.py
COPY ml/src/__init__.py /app/ml/src/__init__.py
COPY ml/src/config.py /app/ml/src/config.py
COPY ml/src/audio_io.py /app/ml/src/audio_io.py
COPY ml/src/mel.py /app/ml/src/mel.py
COPY ml/src/inference.py /app/ml/src/inference.py
COPY backend/ /app/backend/

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
