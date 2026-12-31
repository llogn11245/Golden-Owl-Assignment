"""RapidOCR (PP-OCRv6-small, ONNX, CPU) wrapper.

The OCR engine is the only heavy dependency of the ingestion stage, so it is
created lazily and reused for the whole run: model loading costs ~2s, inference
~2-3s per page.

Output is line level (`bbox`, `text`, `confidence`) in the coordinate space of
the array that was passed in, so `layout_reconstructor` can reason about geometry
without knowing which engine produced it.

The ONNX weights ship inside the `rapidocr` wheel, so nothing is stored in the
repository and `pip install -r requirements.txt` is enough to run OCR.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from resume_intelligence.config import OCRSettings
from resume_intelligence.errors import DocumentError
from resume_intelligence.utils import get_logger

LOGGER = get_logger("ingestion.ocr")

ENGINE_NAME = "rapidocr/PP-OCRv6-small"

_engine: Any = None
_engine_signature: tuple | None = None


@dataclass(frozen=True)
class OCRLine:
    text: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 (top-down)
    confidence: float

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "bbox": [round(value, 2) for value in self.bbox],
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True)
class OCRResult:
    lines: list[OCRLine]
    width: int
    height: int
    seconds: float


def get_engine(settings: OCRSettings):
    """Create (once) and return the shared RapidOCR engine."""
    global _engine, _engine_signature

    signature = (settings.text_score, settings.max_side_len)
    if _engine is not None and _engine_signature == signature:
        return _engine

    params: dict[str, Any] = {
        "Global.text_score": settings.text_score,
        "Global.log_level": "warning",
        # RapidOCR shrinks the page to this long side before detection; at the
        # default 2000 a 300-DPI page loses small glyphs ("CI/CD" reads "Cl/CD").
        "Global.max_side_len": settings.max_side_len,
    }
    try:
        from rapidocr import RapidOCR

        engine = RapidOCR(params=params)
    except Exception as exc:  # import failure, missing ONNX runtime, bad model
        raise DocumentError(f"cannot initialise the OCR engine: {exc}") from exc

    _engine, _engine_signature = engine, signature
    LOGGER.info("OCR engine ready (%s)", ENGINE_NAME)
    return engine


def warm_up(settings: OCRSettings) -> str:
    """Load the models (used by `selftest`); returns the engine description."""
    get_engine(settings)
    return ENGINE_NAME


def read(image: np.ndarray, settings: OCRSettings) -> OCRResult:
    """OCR one prepared RGB image."""
    engine = get_engine(settings)
    height, width = image.shape[:2]
    started = time.monotonic()
    try:
        output = engine(image)
    except Exception as exc:
        raise DocumentError(f"OCR failed: {exc}") from exc
    seconds = time.monotonic() - started

    boxes = getattr(output, "boxes", None)
    texts = getattr(output, "txts", None) or ()
    scores = getattr(output, "scores", None) or ()
    if boxes is None or len(texts) == 0:
        return OCRResult([], width, height, seconds)

    lines: list[OCRLine] = []
    for box, text, score in zip(np.asarray(boxes), texts, scores):
        text = str(text).strip()
        if not text:
            continue
        confidence = float(score) if score is not None else 0.0
        if confidence < settings.text_score:
            continue
        points = np.asarray(box, dtype=float).reshape(-1, 2)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        lines.append(OCRLine(text, (float(x0), float(y0), float(x1), float(y1)), confidence))
    return OCRResult(lines, width, height, seconds)


__all__ = [
    "ENGINE_NAME",
    "OCRLine",
    "OCRResult",
    "get_engine",
    "read",
    "warm_up",
]
