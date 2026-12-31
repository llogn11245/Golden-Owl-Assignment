"""Resume Intelligence System.

Structured extraction from text PDFs, scanned PDFs and page images, plus the
field-level evaluation used by `run.py eval`.

Layout:
    ingestion/   document -> ordered text blocks (PDFium text layer or OCR)
    extraction/  blocks -> schema-valid resume JSON (DeepSeek)
    evaluation/  predictions + labels -> metrics (never imported by inference)
"""
from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
