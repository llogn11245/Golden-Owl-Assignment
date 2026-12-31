"""Query-side retrieval over the persisted index.

BM25 still does the ranking, but it ranks *chunks* and the retriever reports
*resume pages*: citations and the gold evidence are page-level, and a comparison
question needs the whole page of each candidate rather than three near-duplicate
windows of one long page. A page's score is the sum of its two best chunk scores,
so a page that mentions the query once, strongly, still beats a page that mentions
it weakly many times.

The public surface (`search_pages` -> `PageGroup`s with chunk provenance) is small
on purpose: a dense or hybrid scorer can be plugged in behind it later without
touching chunking, indexing or answer generation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from resume_intelligence.config import RAGSettings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.rag.bm25 import BM25Index
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.indexer import INDEX_FILE, INDEX_VERSION
from resume_intelligence.utils import read_json

PAGE_SCORE_DEPTH = 2   # how many chunk scores of one page contribute to its score


@dataclass(frozen=True)
class PageGroup:
    """One retrieved page: all of its chunks, in reading order."""

    resume_id: str
    page: int
    score: float
    chunks: tuple[Chunk, ...]

    @property
    def chunk_ids(self) -> list[str]:
        return [chunk.chunk_id for chunk in self.chunks]

    def to_dict(self) -> dict:
        return {
            "resume_id": self.resume_id,
            "page": self.page,
            "score": round(self.score, 4),
            "chunk_ids": self.chunk_ids,
        }


class Retriever:
    """BM25 retriever with provenance: every hit knows its resume, page and text."""

    def __init__(self, payload: dict):
        version = int(payload.get("version", 0))
        if version != INDEX_VERSION:
            raise ConfigurationError(
                f"index format {version} is not {INDEX_VERSION}; re-run `python run.py index`"
            )
        self.fingerprint = str(payload.get("fingerprint", ""))
        self.built_at = str(payload.get("built_at", ""))
        self.chunks = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        self.roster = list(payload.get("roster") or [])
        self._by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self._by_page: dict[tuple[str, int], list[Chunk]] = {}
        for chunk in self.chunks:
            self._by_page.setdefault((chunk.resume_id, chunk.page), []).append(chunk)
        self._bm25 = BM25Index.from_dict(payload.get("bm25") or {}, self.chunks)

    @classmethod
    def load(cls, path: Path) -> "Retriever":
        path = Path(path)
        if not path.is_file():
            raise ConfigurationError(
                f"index not found: {path}\n  run `python run.py index --input <dir>` first"
            )
        try:
            payload = read_json(path)
        except ValueError as exc:
            raise ConfigurationError(f"{path} is not a valid index ({exc}); re-run `run.py index`") from exc
        return cls(payload)

    @property
    def size(self) -> int:
        return len(self.chunks)

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(str(chunk_id))

    def page_chunks(self, resume_id: str, page: int) -> list[Chunk]:
        return list(self._by_page.get((resume_id, page), ()))

    def search_pages(self, query: str, pages: int | None = None,
                     settings: RAGSettings | None = None) -> list[PageGroup]:
        """Best pages first, each with every chunk of that page in reading order."""
        limit = pages if pages is not None else (settings.top_pages if settings else 5)
        scored = self._bm25.scores(query)
        by_page: dict[tuple[str, int], list[float]] = {}
        for position, score in scored.items():
            chunk = self.chunks[position]
            by_page.setdefault((chunk.resume_id, chunk.page), []).append(score)

        ranked: list[PageGroup] = []
        for (resume_id, page), scores in by_page.items():
            top = sorted(scores, reverse=True)[:PAGE_SCORE_DEPTH]
            ranked.append(PageGroup(
                resume_id=resume_id,
                page=page,
                score=float(sum(top)),
                chunks=tuple(self._by_page[(resume_id, page)]),
            ))
        ranked.sort(key=lambda group: (-group.score, group.resume_id, group.page))
        return ranked[: max(0, limit)]


__all__ = ["INDEX_FILE", "PageGroup", "Retriever"]
