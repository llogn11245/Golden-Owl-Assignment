"""OCR backend: PP-OCRv6-small through RapidOCR + onnxruntime (CPU)."""
from __future__ import annotations

import threading

from .config import ConfigError

_ENGINE = None
_LOCK = threading.Lock()
_ENGINE_NAME = "rapidocr/PP-OCRv6-small"


def engine_name() -> str:
    return _ENGINE_NAME


def get_engine():
    """Process-wide singleton; loading the ONNX models takes a few seconds."""
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    with _LOCK:
        if _ENGINE is None:
            try:
                from rapidocr import RapidOCR
            except ImportError as exc:  # pragma: no cover
                raise ConfigError(
                    "rapidocr is not installed (pip install rapidocr onnxruntime)"
                ) from exc
            try:
                _ENGINE = RapidOCR()
            except Exception as exc:  # pragma: no cover - model download/IO
                raise ConfigError(f"could not initialise RapidOCR: {exc}") from exc
    return _ENGINE


def ocr_images(images: list) -> list[str]:
    """OCR a list of PIL images; returns one text block per page."""
    import numpy as np

    engine = get_engine()
    out: list[str] = []
    for image in images:
        try:
            result = engine(np.asarray(image))
        except Exception:
            out.append("")
            continue
        lines = getattr(result, "txts", None) or ()
        out.append("\n".join(str(line) for line in lines if line).strip())
    return out


def warm_up() -> str:
    """Force model loading; used by `run.py selftest` and preflight."""
    get_engine()
    return _ENGINE_NAME
