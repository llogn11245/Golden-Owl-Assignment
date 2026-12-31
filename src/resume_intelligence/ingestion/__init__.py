"""Ingestion: turn a resume folder (or flat files) into ordered text blocks.

    discover()  -> what documents are in the input directory
    ingest()    -> Document (pages, blocks, geometry, source) with a page cache

Three input forms are supported, classified by content rather than by extension:

* text PDF   - the text layer has enough characters, read with PDFium;
* scanned PDF- the text layer is empty, rendered at `ocr.dpi` and OCR'd;
* page images- JPG/PNG pages of one resume, OCR'd.

The result is deliberately not a flat string: page number, bounding box,
reading order, source and OCR confidence are kept for the extraction prompt and
for `out/intermediate/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence.config import PathSettings, Settings
from resume_intelligence.errors import InputError, ResumeIntelligenceError
from resume_intelligence.ingestion import image_preprocessor, ocr_engine, pdf_extractor
from resume_intelligence.ingestion.layout_reconstructor import (
    LAYOUT_VERSION,
    Document,
    PageContent,
    TextBlock,
    build_document,
    build_page,
)
from resume_intelligence.utils import get_logger, read_json, slug, write_json

LOGGER = get_logger("ingestion")

TEXT_PDF = "text_pdf"
SCANNED_PDF = "scanned_pdf"
IMAGE = "image"
PDF_SUFFIXES = (".pdf",)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass
class ResumeSource:
    resume_id: str
    input_type: str
    files: list[Path]
    pages: int = 1

    @property
    def primary(self) -> Path:
        return self.files[0]


@dataclass
class IngestResult:
    document: Document
    cached: bool = False
    seconds: float = 0.0
    pages: int = 0
    chars: int = 0
    sources: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def _image_page_key(path: Path) -> int:
    stem = path.stem
    for part in reversed(stem.replace("-", "_").split("_")):
        if part.isdigit():
            return int(part)
    return 0


def _group_images(files: list[Path]) -> list[tuple[str, list[Path]]]:
    """Group page images of one resume: `page_1.jpg`, `page_2.jpg` -> one resume."""
    groups: dict[str, list[Path]] = {}
    for path in files:
        stem = path.stem
        parts = stem.replace("-", "_").split("_")
        if len(parts) >= 2 and parts[-1].isdigit() and parts[-2].lower() in {"page", "img", "image"}:
            resume_id = "_".join(parts[:-2]) or stem
        else:
            resume_id = stem
        groups.setdefault(resume_id, []).append(path)
    return [(name, sorted(paths, key=_image_page_key)) for name, paths in sorted(groups.items())]


def _classify_pdf(path: Path, settings: Settings) -> str:
    chars = pdf_extractor.text_layer_chars(path)
    return TEXT_PDF if chars >= settings.ocr.min_text_chars else SCANNED_PDF


def classify_folder(folder: Path, settings: Settings) -> ResumeSource:
    pdfs = sorted(p for p in folder.iterdir() if p.suffix.lower() in PDF_SUFFIXES)
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if pdfs:
        pdf = pdfs[0]
        input_type = _classify_pdf(pdf, settings)
        return ResumeSource(folder.name, input_type, [pdf],
                            pages=pdf_extractor.page_count(pdf))
    if images:
        return ResumeSource(folder.name, IMAGE, images, pages=len(images))
    raise InputError(f"{folder} contains no PDF or image document")


def discover(input_dir: Path, settings: Settings, *,
             tolerant: bool = False,
             skipped: list[str] | None = None) -> list[ResumeSource]:
    """Resume folders (`<id>/`) or a flat directory of PDFs and page images.

    `tolerant` decides what an unusable document does: the extraction path needs
    to know its corpus up front, so a PDF that cannot even be classified aborts
    discovery; the indexer instead skips it (with a warning) and keeps going,
    because a single broken file must not cost the raw-CV index its other resumes.
    Skipped documents are appended to `skipped` when a caller needs to report them.
    """
    directory = Path(input_dir).expanduser()
    if not directory.exists():
        raise InputError(f"input directory not found: {directory}")
    if not directory.is_dir():
        raise InputError(f"input is not a directory: {directory}")

    skip_errors: tuple[type[Exception], ...] = (
        ResumeIntelligenceError if tolerant else InputError
    )

    def _skip(name: str, exc: Exception) -> None:
        LOGGER.warning("skipping %s: %s", name, exc)
        if skipped is not None:
            skipped.append(f"{name}: {type(exc).__name__}: {exc}")

    folders = sorted(p for p in directory.iterdir() if p.is_dir())
    sources: list[ResumeSource] = []
    if folders:
        for folder in folders:
            try:
                sources.append(classify_folder(folder, settings))
            except skip_errors as exc:
                _skip(folder.name, exc)
        if sources:
            return sources

    files = sorted(p for p in directory.iterdir() if p.is_file())
    pdfs = [p for p in files if p.suffix.lower() in PDF_SUFFIXES]
    images = [p for p in files if p.suffix.lower() in IMAGE_SUFFIXES]
    for pdf in pdfs:
        try:
            sources.append(ResumeSource(pdf.stem, _classify_pdf(pdf, settings), [pdf],
                                        pages=pdf_extractor.page_count(pdf)))
        except skip_errors as exc:
            _skip(pdf.name, exc)
    for resume_id, paths in _group_images(images):
        sources.append(ResumeSource(resume_id, IMAGE, paths, pages=len(paths)))
    if not sources:
        raise InputError(f"no PDF or image documents found in {directory}")
    return sources


# --------------------------------------------------------------------------- #
# ingestion
# --------------------------------------------------------------------------- #
def _cache_path(paths: PathSettings, source: ResumeSource, settings: Settings) -> Path:
    layout = f"-lay{LAYOUT_VERSION}"
    suffix = (f"--dpi{settings.ocr.dpi}-max{settings.ocr.max_side_len}"
              f"-prep{image_preprocessor.PREPROCESS_VERSION}{layout}"
              if source.input_type != TEXT_PDF else layout)
    return paths.page_cache / f"{slug(source.resume_id)}--{source.input_type}{suffix}.json"


def _document_from_cache(payload: dict, source: ResumeSource) -> Document:
    pages: list[PageContent] = []
    for raw_page in payload.get("pages", []):
        blocks = [
            TextBlock(
                page=int(raw_page["number"]),
                order=int(raw["order"]),
                text=str(raw["text"]),
                bbox=tuple(float(value) for value in raw["bbox"]),  # type: ignore[arg-type]
                source=str(raw.get("source", raw_page.get("source", "cache"))),
                confidence=raw.get("confidence"),
                column=int(raw.get("column", 1)),
                columns_on_page=int(raw_page.get("columns", 1)),
            )
            for raw in raw_page.get("blocks", [])
        ]
        pages.append(PageContent(number=int(raw_page["number"]),
                                 width=float(raw_page["width"]),
                                 height=float(raw_page["height"]),
                                 source=str(raw_page.get("source", "cache")),
                                 blocks=blocks, columns=int(raw_page.get("columns", 1))))
    return build_document(source.resume_id, source.input_type, pages)


def _pdf_pages(source: ResumeSource, settings: Settings) -> list[PageContent]:
    path = source.primary
    if source.input_type == TEXT_PDF:
        count = pdf_extractor.page_count(path)
        pages: list[PageContent] = []
        for index in range(count):
            lines, width, height = pdf_extractor.extract_lines(path, index)
            pages.append(build_page(
                number=index + 1, width=width, height=height, source=pdf_extractor.SOURCE_PDFIUM,
                lines=[(line.text, line.bbox, None) for line in lines],
                settings=settings.layout,
            ))
        return pages

    pages = []
    for index, image in enumerate(pdf_extractor.render_pages(path, settings.ocr.dpi)):
        prepared = image_preprocessor.prepare(image, settings.ocr)
        result = ocr_engine.read(prepared, settings.ocr)
        pages.append(build_page(
            number=index + 1, width=float(result.width), height=float(result.height),
            source=pdf_extractor.SOURCE_OCR,
            lines=[(line.text, line.bbox, line.confidence) for line in result.lines],
            settings=settings.layout,
        ))
    return pages


def _image_pages(source: ResumeSource, settings: Settings) -> list[PageContent]:
    pages = []
    for index, path in enumerate(source.files):
        prepared = image_preprocessor.prepare_file(path, settings.ocr)
        result = ocr_engine.read(prepared, settings.ocr)
        pages.append(build_page(
            number=index + 1, width=float(result.width), height=float(result.height),
            source=pdf_extractor.SOURCE_OCR,
            lines=[(line.text, line.bbox, line.confidence) for line in result.lines],
            settings=settings.layout,
        ))
    return pages


def ingest(source: ResumeSource, settings: Settings, refresh: bool = False) -> IngestResult:
    """Read one resume, using the page cache unless `refresh` is set."""
    import time

    cache_file = _cache_path(settings.paths, source, settings)
    if cache_file.is_file() and not refresh:
        try:
            payload = read_json(cache_file)
            document = _document_from_cache(payload, source)
            if document.chars:
                LOGGER.debug("page cache hit: %s", source.resume_id)
                return IngestResult(document=document, cached=True, pages=len(document.pages),
                                    chars=document.chars, sources=document.sources)
        except (OSError, ValueError, KeyError) as exc:
            LOGGER.warning("ignoring corrupt page cache %s (%s)", cache_file.name, exc)

    started = time.monotonic()
    if source.input_type == IMAGE:
        pages = _image_pages(source, settings)
    else:
        pages = _pdf_pages(source, settings)
    document = build_document(source.resume_id, source.input_type, pages)
    seconds = time.monotonic() - started

    if source.input_type != TEXT_PDF:
        write_json(cache_file, document.to_dict(), indent=1)
    return IngestResult(document=document, cached=False, seconds=seconds,
                        pages=len(document.pages), chars=document.chars,
                        sources=document.sources)


def warm_up(settings: Settings) -> str:
    return ocr_engine.warm_up(settings.ocr)


__all__ = [
    "IMAGE",
    "IngestResult",
    "ResumeSource",
    "SCANNED_PDF",
    "TEXT_PDF",
    "classify_folder",
    "discover",
    "ingest",
    "warm_up",
]
