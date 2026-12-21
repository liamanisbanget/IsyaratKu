# =============================================================================
# IsyaratKu — Production Dockerfile (Hugging Face Spaces, Railway, Render, Fly)
# =============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# Dependensi sistem untuk OpenCV & MediaPipe Hands di Linux container
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (direkomendasikan untuk keamanan & kompatibel Hugging Face Spaces)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Instal dependensi Python lebih dulu agar cache layer Docker optimal
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Salin seluruh kode aplikasi, model terlatih, dan aset statis
COPY --chown=appuser:appuser . .

# Pastikan direktori runtime & upload dapat ditulis oleh appuser
RUN mkdir -p data dataset models static/images/kamus \
    && chown -R appuser:appuser data dataset models static/images/kamus

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
