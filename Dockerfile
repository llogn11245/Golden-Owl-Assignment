# Resume Intelligence System - runtime image.
#
# Mirrors the setup documented in README.md: Python 3.10 plus the pinned
# requirements.txt, no model weights and no API key baked in. The key arrives at
# run time through `--env-file .env`; `out/` is mounted as a volume so the page
# cache, the retrieval index and the ONNX embedder survive between runs.
#
#   docker build -t resume-intelligence .
#   docker run --rm --env-file .env -v "$PWD/out:/app/out" \
#       -v "$PWD/dataset:/app/dataset:ro" resume-intelligence \
#       extract --input dataset/resumes --output out/extracted
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# onnxruntime (OCR boxes and the dense embedder) loads libgomp at import time.
# pillow, pypdfium2, opencv-python-headless and rapidocr all ship their native
# dependencies inside their wheels, so this is the only apt package needed.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# First `index` fetches the pinned ONNX embedder (133 MB) into out/cache/models
# unless rag.embedding.local_dir points at a pre-downloaded copy, so that one
# command needs network access; `extract` and `ask` need DEEPSEEK_API_KEY.
VOLUME ["/app/out"]

ENTRYPOINT ["python", "run.py"]
CMD ["--help"]
