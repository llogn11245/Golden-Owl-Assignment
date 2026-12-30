"""Image preparation for OCR.

Scans and phone photos arrive with EXIF rotation, huge or tiny pixel dimensions
and uneven contrast. This module normalises them into one predictable array so
`ocr_engine` only has to run the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from resume_intelligence.config import OCRSettings
from resume_intelligence.errors import DocumentError
from resume_intelligence.utils import get_logger

LOGGER = get_logger("ingestion.images")

# Bumped whenever `prepare()` changes the pixels it hands to OCR, so the page
# cache cannot serve text produced by an older preprocessing recipe.
PREPROCESS_VERSION = 2


def load_image(path: Path) -> Image.Image:
    """Open an image file as upright RGB."""
    try:
        with Image.open(path) as handle:
            image = ImageOps.exif_transpose(handle)
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise DocumentError(f"cannot read image {path.name}: {exc}") from exc


def to_rgb_array(image: Image.Image) -> np.ndarray:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def resize_for_ocr(image: Image.Image, settings: OCRSettings) -> Image.Image:
    """Upscale small scans, downscale oversized photos, keep the aspect ratio."""
    width, height = image.size
    if max(width, height) > settings.max_image_side:
        scale = settings.max_image_side / max(width, height)
    elif max(width, height) < settings.min_image_side:
        scale = settings.min_image_side / max(width, height)
    else:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    LOGGER.debug("resize %sx%s -> %sx%s", width, height, size[0], size[1])
    return image.resize(size, Image.LANCZOS)


def prepare(image: Image.Image, settings: OCRSettings) -> np.ndarray:
    """One image in, one OCR-ready RGB array out.

    `autocontrast` is applied to the RGB channels, never through a grey copy:
    the colour of a skill pill is what tells the recogniser "CI/CD" from "Cl/CD"
    and "MLOps" from "ML0ps". It only touches the histogram, so it cannot move
    text position — the geometry `layout_reconstructor` relies on stays intact.
    """
    image = resize_for_ocr(image, settings)
    if settings.autocontrast:
        image = ImageOps.autocontrast(image.convert("RGB"), cutoff=1)
    return to_rgb_array(image)


def prepare_file(path: Path, settings: OCRSettings) -> np.ndarray:
    return prepare(load_image(path), settings)


__all__ = [
    "PREPROCESS_VERSION",
    "load_image",
    "prepare",
    "prepare_file",
    "resize_for_ocr",
    "to_rgb_array",
]
