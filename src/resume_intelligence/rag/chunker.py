"""Split a resume into retrievable chunks that keep their provenance.

Chunk boundaries are pure geometry: consecutive blocks of one page, in reading
order, grouped into a fixed window with a fixed overlap. Nothing here decides what
a line *means* (no section keywords, no field patterns).

Two texts travel with each chunk:

* `text`   — the contiguous block window, verbatim. This is the quote a citation
  may carry, so it must never be stitched from non-adjacent lines.
* `header` — the page's first block in reading order (the identity line: candidate
  name, contact line, ...). It exists only for lexical matching: a question that
  names the candidate can reach the chunk that holds the answer even when that
  chunk does not repeat the name. It is never quoted.

    <resume>-p<page>-b<first>-b<last>
"""
from __future__ import annotations

from dataclasses import dataclass

from resume_intelligence.config import RAGSettings
from resume_intelligence.ingestion.layout_reconstructor import Document
from resume_intelligence.utils import slug

CHUNKER_VERSION = 2

PAGE_TEXT = "page_text"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    resume_id: str
    page: int
    text: str
    first_block: int
    last_block: int
    kind: str = PAGE_TEXT
    header: str = ""

    @property
    def citable(self) -> bool:
        """Only verbatim page text may be cited; derived context may not."""
        return self.kind == PAGE_TEXT

    @property
    def search_text(self) -> str:
        """What the lexical index sees: identity line + the window itself."""
        return f"{self.header}\n{self.text}" if self.header else self.text

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "resume_id": self.resume_id,
            "page": self.page,
            "text": self.text,
            "header": self.header,
            "first_block": self.first_block,
            "last_block": self.last_block,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Chunk":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            resume_id=str(payload["resume_id"]),
            page=int(payload["page"]),
            text=str(payload["text"]),
            first_block=int(payload.get("first_block", 0)),
            last_block=int(payload.get("last_block", 0)),
            kind=str(payload.get("kind", PAGE_TEXT)),
            header=str(payload.get("header", "")),
        )


def chunk_id_for(resume_id: str, page: int, first_block: int, last_block: int) -> str:
    return f"{slug(resume_id)}-p{page:02d}-b{first_block:03d}-{last_block:03d}"


def chunk_document(document: Document, settings: RAGSettings) -> list[Chunk]:
    """Chunks of one document: per page, sliding block window with overlap."""
    window = max(1, int(settings.window_blocks))
    overlap = min(max(0, int(settings.overlap_blocks)), window - 1)
    step = max(1, window - overlap)

    chunks: list[Chunk] = []
    for page in document.pages:
        blocks = page.blocks
        if not blocks:
            continue
        header = blocks[0].text
        start = 0
        while start < len(blocks):
            window_blocks = blocks[start:start + window]
            text = "\n".join(block.text for block in window_blocks).strip()
            if text:
                last = start + len(window_blocks) - 1
                chunks.append(Chunk(
                    chunk_id=chunk_id_for(document.resume_id, page.number, start, last),
                    resume_id=document.resume_id,
                    page=page.number,
                    text=text,
                    first_block=start,
                    last_block=last,
                    header=header,
                ))
            if start + window >= len(blocks):
                break
            start += step
    return chunks


__all__ = ["CHUNKER_VERSION", "PAGE_TEXT", "Chunk", "chunk_document", "chunk_id_for"]
