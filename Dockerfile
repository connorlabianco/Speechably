# Speechably: one container serves the React app and the Flask API.
# Built for Hugging Face Spaces (Docker SDK, port 7860) but runs anywhere.

# ---------- 1. build the frontend ----------
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
# The lockfile was regenerated without the Deepgram SDK, so builds are reproducible.
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
ENV CI=false GENERATE_SOURCEMAP=false REACT_APP_API_URL=/api
RUN npm run build

# ---------- 2. python runtime ----------
FROM python:3.11-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    TORCH_THREADS=2 WHISPER_THREADS=2 OMP_NUM_THREADS=2 \
    PORT=7860 \
    FRONTEND_BUILD=/app/frontend/build

WORKDIR /app
COPY backend/requirements.txt /app/requirements.txt
# CPU-only torch is much smaller than the default CUDA wheel.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user backend/ /app/backend/
COPY --from=web --chown=user /web/build /app/frontend/build
USER user

# Bake the acoustic model into the image so cold starts don't download ~1 GB.
# Pin the revision: this model uses trust_remote_code.
ARG ACOUSTIC_MODEL=3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes
ARG ACOUSTIC_MODEL_REVISION=00d0e12ba9bf957f5aeea36e8663c8c61cb50ac9
ARG PRELOAD_MODEL_AT_BUILD=1
ENV ACOUSTIC_MODEL=${ACOUSTIC_MODEL} ACOUSTIC_MODEL_REVISION=${ACOUSTIC_MODEL_REVISION}
RUN if [ "$PRELOAD_MODEL_AT_BUILD" = "1" ]; then \
      cd /app/backend && SPEECHABLY_EAGER_APP=0 python -c "from services.acoustic_model import get_acoustic_model; get_acoustic_model().load()"; \
    fi

# Keyless mode: bake in the local transcription model (base.en is ~150 MB) ...
ARG WHISPER_MODEL=base.en
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN if [ "$PRELOAD_MODEL_AT_BUILD" = "1" ]; then \
      cd /app/backend && SPEECHABLY_EAGER_APP=0 python -c "from services.transcribe_local import get_local_transcriber; get_local_transcriber().load()"; \
    fi

# ... and the local text-affect model for the words channel, when you have one
# (a Hub repo id or a path produced by training/finetune_text_vad.py). Empty = use Gemini for the words.
ARG TEXT_AFFECT_MODEL=
ENV TEXT_AFFECT_MODEL=${TEXT_AFFECT_MODEL}
RUN if [ "$PRELOAD_MODEL_AT_BUILD" = "1" ] && [ -n "$TEXT_AFFECT_MODEL" ]; then \
      cd /app/backend && SPEECHABLY_EAGER_APP=0 python -c "from services.text_affect import get_text_affect_model; get_text_affect_model().load()"; \
    fi

WORKDIR /app/backend
EXPOSE 7860
# One worker (the model is shared in memory), threads for concurrent requests.
CMD gunicorn app:app --bind 0.0.0.0:${PORT} --workers 1 --threads 8 --timeout 300
