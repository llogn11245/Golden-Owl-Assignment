"""Reconstruct reading order and geometry from raw lines.

Input is a flat list of text lines per page (from the PDFium text layer or from
OCR). Output is a `Document` that keeps, for every block:

* the text,
* the page number,
* the bounding box in top-down page coordinates,
* the reading order,
* the extraction source (`pdfium` or `ocr`),
* the OCR confidence when it exists,
* the column label when the page is multi-column.

Nothing here decides *meaning* (which line is a company, a degree, a skill): that
is the model's job. This module only does deterministic geometry — a gutter is
detected by projecting line x-ranges, and a page is reordered column by column
only when the geometry is unambiguous (a wide gutter, both sides populated and
vertically overlapping). Otherwise the plain top-to-bottom order is kept, so a
right-aligned date column can never be mistaken for a sidebar.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

from resume_intelligence.config import LayoutSettings
from resume_intelligence.utils import get_logger

LOGGER = get_logger("ingestion.layout")

# A right-aligned date column is short, flush with the right margin and holds
# fewer lines than the entries beside it. It is never a sidebar, so a page with
# this signature is left in plain reading order.
_DATE_MAX_CHARS = 30
_DATE_RIGHT_EDGE = 0.97
_DATE_LEFT_EDGE = 0.55
_DATE_ALIGN_SPREAD = 0.02
_EPS = 1.0

# Bumped whenever column detection or reading order changes, so the page cache
# cannot serve blocks ordered by an older rule.
LAYOUT_VERSION = 2


@dataclass(frozen=True)
class TextBlock:
    page: int
    order: int
    text: str
    bbox: tuple[float, float, float, float]
    source: str
    confidence: float | None = None
    column: int = 1
    columns_on_page: int = 1

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict:
        payload = {
            "order": self.order,
            "text": self.text,
            "bbox": [round(value, 2) for value in self.bbox],
            "source": self.source,
            "column": self.column,
        }
        if self.confidence is not None:
            payload["confidence"] = round(self.confidence, 4)
        return payload


@dataclass
class PageContent:
    number: int
    width: float
    height: float
    source: str
    blocks: list[TextBlock] = field(default_factory=list)
    columns: int = 1

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "source": self.source,
            "columns": self.columns,
            "blocks": [block.to_dict() for block in self.blocks],
        }

    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)


@dataclass
class Document:
    resume_id: str
    input_type: str
    pages: list[PageContent] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(page.text()) for page in self.pages)

    @property
    def sources(self) -> list[str]:
        return sorted({page.source for page in self.pages})

    def prompt_text(self) -> str:
        """Document as the model sees it: page markers plus column hints."""
        chunks: list[str] = []
        for page in self.pages:
            if page.columns <= 1:
                chunks.append(f"[[page {page.number}]]")
                chunks.append(page.text())
                continue
            current_column = None
            chunk: list[str] = []
            for block in page.blocks:
                if block.column != current_column:
                    current_column = block.column
                    label = ("full width" if block.column == 0
                             else f"column {block.column} of {page.columns}")
                    chunk.append(f"[[page {page.number} · {label}]]")
                chunk.append(block.text)
            chunks.append("\n".join(chunk))
        return "\n\n".join(chunk for chunk in chunks if chunk.strip())

    def to_dict(self) -> dict:
        return {
            "resume_id": self.resume_id,
            "input_type": self.input_type,
            "chars": self.chars,
            "sources": self.sources,
            "pages": [page.to_dict() for page in self.pages],
        }


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Gutter:
    start: float
    end: float

    @property
    def width(self) -> float:
        return self.end - self.start


def _coverage_gaps(spans: Sequence[tuple[float, float]], tolerance: int
                   ) -> list[tuple[float, float]]:
    """x-intervals covered by at most `tolerance` spans.

    Sweep line over span endpoints: coverage is a step function, so the gaps are
    exact and the result is order-independent.
    """
    events: list[tuple[float, int]] = []
    for start, end in spans:
        if end <= start:
            continue
        events.append((start, 1))
        events.append((end, -1))
    events.sort()

    gaps: list[tuple[float, float]] = []
    coverage = 0
    previous = events[0][0] if events else 0.0
    for position, delta in events:
        if coverage <= tolerance and position > previous:
            gaps.append((previous, position))
        coverage += delta
        previous = position
    return gaps


def _detect_gutter(blocks: Sequence[TextBlock], page_width: float,
                   settings: LayoutSettings) -> _Gutter | None:
    """Find one vertical gutter that splits the page into two real columns."""
    if len(blocks) < 6:
        return None
    tolerance = int(len(blocks) * settings.max_crossing)
    spans = [(block.bbox[0], block.bbox[2]) for block in blocks]
    minimum = settings.gutter_ratio * page_width

    best: _Gutter | None = None
    for start, end in _coverage_gaps(spans, tolerance):
        gutter = _Gutter(start, end)
        if gutter.width < minimum or gutter.width < 0:
            continue
        left = [b for b in blocks if b.bbox[2] <= start + _EPS]
        right = [b for b in blocks if b.bbox[0] >= end - _EPS]
        crossing = len(blocks) - len(left) - len(right)

        if len(left) < max(3, settings.column_share * len(blocks)):
            continue
        if len(right) < max(3, settings.column_share * len(blocks)):
            continue
        if crossing > tolerance:
            continue
        if (_is_date_column(left, right, page_width)
                or _is_date_column(right, left, page_width)):
            continue
        if best is None or gutter.width > best.width:
            best = gutter
    return best


def _is_date_column(narrow: Sequence[TextBlock], wide: Sequence[TextBlock],
                    page_width: float) -> bool:
    """True when `narrow` looks like a right-aligned date column, not a sidebar."""
    if not narrow or not wide or page_width <= 0:
        return False
    x_starts = [block.bbox[0] for block in narrow]
    x_ends = [block.bbox[2] for block in narrow]
    if min(x_starts) < _DATE_LEFT_EDGE * page_width:
        return False                       # not on the right half of the page
    if max(x_ends) < _DATE_RIGHT_EDGE * page_width:
        return False                       # not flush with the right margin
    if max(x_ends) - min(x_ends) > _DATE_ALIGN_SPREAD * page_width:
        return False                       # not right-aligned
    if max(len(block.text) for block in narrow) > _DATE_MAX_CHARS:
        return False                       # holds phrases, not dates
    return len(narrow) < len(wide)          # one date per entry


def _assign_columns(blocks: list[TextBlock], gutter: _Gutter | None,
                    page_width: float = 0.0) -> tuple[list[TextBlock], int]:
    """Label blocks 0 (full width) / 1 (left) / 2 (right) and order the page."""
    def key(block: TextBlock) -> tuple[float, float]:
        return (round(block.bbox[1], 1), block.bbox[0])

    if gutter is None:
        return sorted(blocks, key=key), 1

    # A line that merely runs past the gutter is still a line of its own column;
    # only a band that starts at the left margin and reaches where the right
    # column really starts is genuinely full width (a title, a footer). The
    # typical left edge (median) is used because headers often start inside the
    # gutter and would otherwise pass for the right column's margin.
    tolerance = max(_EPS, 0.02 * page_width)
    left_edges = [block.bbox[0] for block in blocks if block.bbox[0] < gutter.start + _EPS]
    right_edges = [block.bbox[0] for block in blocks if block.bbox[0] >= gutter.end - _EPS]
    left_start = statistics.median(left_edges) if left_edges else gutter.start
    right_start = statistics.median(right_edges) if right_edges else gutter.end

    def column_of(block: TextBlock) -> int:
        if block.bbox[2] <= gutter.start + _EPS:
            return 1
        if block.bbox[0] >= gutter.end - _EPS:
            return 2
        if block.bbox[0] <= left_start + tolerance and block.bbox[2] >= right_start - tolerance:
            return 0
        return 1 if block.bbox[0] <= gutter.start + _EPS else 2

    labelled = [(column_of(block), block) for block in blocks]
    left = [b for column, b in labelled if column == 1]
    right = [b for column, b in labelled if column == 2]
    full = [b for column, b in labelled if column == 0]
    left.sort(key=key)
    right.sort(key=key)
    full.sort(key=key)

    column_blocks = left + right
    if not column_blocks:
        return full, 1

    first_top = min(block.bbox[1] for block in column_blocks)
    last_bottom = max(block.bbox[3] for block in column_blocks)
    leading = [b for b in full if b.bbox[3] <= first_top + _EPS]
    trailing = [b for b in full if b.bbox[1] >= last_bottom - _EPS]
    middle = [b for b in full if b not in leading and b not in trailing]

    ordered = ([(0, b) for b in leading] + [(1, b) for b in left]
               + [(2, b) for b in right] + [(0, b) for b in middle]
               + [(0, b) for b in trailing])
    labelled_ordered = [replace(block, column=column) for column, block in ordered]
    return labelled_ordered, 2


def _finalise(blocks: Iterable[TextBlock], columns: int) -> list[TextBlock]:
    """Drop empty blocks, carry the page column count, renumber reading order."""
    result: list[TextBlock] = []
    for block in blocks:
        if not block.text.strip():
            continue
        result.append(replace(block, order=len(result), text=block.text.strip(),
                              columns_on_page=columns))
    return result


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def build_page(number: int, width: float, height: float, source: str,
               lines: Sequence[tuple[str, tuple[float, float, float, float], float | None]],
               settings: LayoutSettings) -> PageContent:
    """Assemble one page from raw lines."""
    blocks = [
        TextBlock(page=number, order=index, text=text, bbox=tuple(bbox),  # type: ignore[arg-type]
                  source=source, confidence=confidence)
        for index, (text, bbox, confidence) in enumerate(lines)
        if text.strip()
    ]
    gutter = _detect_gutter(blocks, width, settings)
    if gutter is not None:
        LOGGER.debug("page %s: gutter %.1f-%.1f", number, gutter.start, gutter.end)
    ordered, columns = _assign_columns(blocks, gutter, width)
    final = _finalise(ordered, columns)
    page = PageContent(number=number, width=width, height=height, source=source,
                       blocks=final, columns=columns)
    return page


def build_document(resume_id: str, input_type: str,
                   pages: Sequence[PageContent]) -> Document:
    return Document(resume_id=resume_id, input_type=input_type, pages=list(pages))


__all__ = [
    "Document",
    "PageContent",
    "TextBlock",
    "build_document",
    "build_page",
]
