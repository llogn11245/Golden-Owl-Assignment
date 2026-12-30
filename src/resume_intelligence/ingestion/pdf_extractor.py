"""PDFium reader: text layer with line geometry, and page rasterisation.

PDFium is the only PDF backend here, used for both jobs:

* text pages -> `extract_lines()` returns every text line with its bounding box,
  so the layout stage keeps geometry instead of a flat string;
* scanned pages -> `render_pages()` rasterises at a chosen dpi for OCR.

PDF user space has the origin at the bottom-left while image space has it at the
top-left, so every box is converted once, here, and never again downstream
(`bbox` tuples are always `(x0, y0, x1, y1)` with y growing downwards).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from resume_intelligence.errors import DocumentError
from resume_intelligence.utils import get_logger

LOGGER = get_logger("ingestion.pdf")

SOURCE_PDFIUM = "pdfium"
SOURCE_OCR = "ocr"


@dataclass(frozen=True)
class PDFLine:
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float | None = None


def open_pdf(path: Path) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(str(path))
    except Exception as exc:
        raise DocumentError(f"cannot open PDF {Path(path).name}: {exc}") from exc


def page_count(path: Path) -> int:
    document = open_pdf(path)
    try:
        return len(document)
    finally:
        document.close()


def page_size(path: Path, page_index: int = 0) -> tuple[float, float]:
    document = open_pdf(path)
    try:
        return tuple(document[page_index].get_size())  # type: ignore[return-value]
    finally:
        document.close()


def extract_lines(path: Path, page_index: int) -> tuple[list[PDFLine], float, float]:
    """Lines of the text layer of one page, in top-down coordinates."""
    document = open_pdf(path)
    try:
        page = document[page_index]
        width, height = page.get_size()
        textpage = page.get_textpage()
        try:
            lines: list[PDFLine] = []
            for rect_index in range(textpage.count_rects()):
                left, bottom, right, top = textpage.get_rect(rect_index)
                text = textpage.get_text_bounded(left, bottom, right, top)
                text = " ".join(text.replace("\r", "\n").split())
                if not text:
                    continue
                lines.append(PDFLine(
                    text=text,
                    bbox=(float(left), float(height - top), float(right), float(height - bottom)),
                ))
            return lines, float(width), float(height)
        finally:
            textpage.close()
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"cannot read the text layer of {Path(path).name}: {exc}") from exc
    finally:
        document.close()


def text_layer_chars(path: Path) -> int:
    """Characters of real text in the document (whitespace does not count)."""
    document = open_pdf(path)
    try:
        total = 0
        for index in range(len(document)):
            textpage = document[index].get_textpage()
            try:
                total += len("".join(textpage.get_text_bounded().split()))
            finally:
                textpage.close()
            if total >= 1000:  # enough to call it a text PDF
                break
        return total
    finally:
        document.close()


def render_page(path: Path, page_index: int, dpi: int) -> Image.Image:
    """Rasterise one page to an upright RGB PIL image."""
    document = open_pdf(path)
    try:
        page = document[page_index]
        bitmap = page.render(scale=dpi / 72.0)
        try:
            image = bitmap.to_pil()
        finally:
            bitmap.close()
        return image.convert("RGB")
    except Exception as exc:
        raise DocumentError(f"cannot rasterise {Path(path).name} page {page_index + 1}: {exc}") from exc
    finally:
        document.close()


def render_pages(path: Path, dpi: int) -> list[Image.Image]:
    document = open_pdf(path)
    try:
        count = len(document)
    finally:
        document.close()
    return [render_page(path, index, dpi) for index in range(count)]


def lines_to_array(lines: list[PDFLine]) -> np.ndarray:  # pragma: no cover - debug helper
    """Debug helper: render extracted lines as a text array."""
    return np.array([line.text for line in lines], dtype=object)


__all__ = [
    "PDFLine",
    "SOURCE_OCR",
    "SOURCE_PDFIUM",
    "extract_lines",
    "lines_to_array",
    "open_pdf",
    "page_count",
    "page_size",
    "render_page",
    "render_pages",
    "text_layer_chars",
]
