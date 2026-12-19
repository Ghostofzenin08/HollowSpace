# Production Render Web Service Dockerfile (FastAPI + ONNX Runtime + CPU PyTorch for Grad-CAM)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Minimal system deps for scientific wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image lean, then package dependencies
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY backend ./backend
COPY configs ./configs
COPY data/processed ./data/processed
COPY artifacts/baselines ./artifacts/baselines
COPY artifacts/evaluation ./artifacts/evaluation
COPY artifacts/rediscovery ./artifacts/rediscovery
COPY artifacts/checkpoints/astroresnet ./artifacts/checkpoints/astroresnet
COPY artifacts/checkpoints/astronet/ensemble_meta.json ./artifacts/checkpoints/astronet/ensemble_meta.json
COPY artifacts/checkpoints/astronet/predictions.npz ./artifacts/checkpoints/astronet/predictions.npz
COPY artifacts/onnx ./artifacts/onnx

RUN pip install --no-deps -e . && \
    pip install "astropy>=6.0,<8.0" "fastapi>=0.115" "h5py>=3.11" "httpx>=0.27" \
    "lightgbm>=4.5" "lightkurve>=2.6.0" "matplotlib>=3.9" "numpy>=1.26,<2.3" \
    "onnx>=1.16" "onnxruntime>=1.19" "pandas>=2.2,<3.0.0" "protobuf>=4.25" \
    "pyarrow>=17.0" "pyyaml>=6.0" "requests>=2.32" "scikit-learn>=1.5" \
    "scipy>=1.13" "seaborn>=0.13" "tqdm>=4.66" "uvicorn>=0.32" "wotan>=1.10" \
    "python-multipart>=0.0.12"

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
