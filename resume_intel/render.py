"""Turning an input document into per-page text.

Text PDFs are read with pdfminer's text layer (fast, exact). PDFs without a
text layer and JPG page sets are rasterised with pypdfium2/Pillow and handed to
OCR. The split is decided by *text length*, never by file extension.
"""
from __future__ import annotations

import re
from pathlib import Path

from .config import ConfigError

PAGE_RE = re.compile(r"page[_-]?(\d+)", re.IGNORECASE)


def _pdfium():
    try:
        import pypdfium2  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ConfigError("pypdfium2 is required for PDF rendering") from exc
    import pypdfium2

    return pypdfium2


def pdf_page_count(path: Path) -> int:
    pdfium = _pdfium()
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def pdf_text_pages(path: Path) -> list[str]:
    """Text layer, one string per page (empty strings when there is none)."""
    from pdfminer.high_level import extract_text

    pages: list[str] = []
    for index in range(pdf_page_count(path)):
        try:
            raw = extract_text(str(path), page_numbers=[index]) or ""
        except Exception:  # a broken page must not kill the whole document
            raw = ""
        pages.append(raw.replace("\x0c", "").strip())
    return pages


def rasterize_pdf(path: Path, dpi: int) -> list:
    """Render every page of a PDF to a PIL image at `dpi`."""
    pdfium = _pdfium()
    doc = pdfium.PdfDocument(str(path))
    images = []
    try:
        scale = dpi / 72.0
        for page in doc:
            images.append(page.render(scale=scale).to_pil().convert("RGB"))
    finally:
        doc.close()
    return images


def load_page_images(paths: list[Path]) -> list:
    """Load JPG/PNG pages, ordered by the page number in the filename."""
    from PIL import Image

    def sort_key(p: Path) -> tuple[int, str]:
        m = PAGE_RE.search(p.stem)
        return (int(m.group(1)) if m else 0, p.name)

    images = []
    for path in sorted(paths, key=sort_key):
        with Image.open(path) as img:
            images.append(img.convert("RGB").copy())
    return images


def page_marker_pages(pages: list[str]) -> str:
    """Join pages with explicit markers so the model can attribute content."""
    chunks = []
    for number, text in enumerate(pages, start=1):
        chunks.append(f"[[page {number}]]\n{text}".strip())
    return "\n\n".join(chunks)
