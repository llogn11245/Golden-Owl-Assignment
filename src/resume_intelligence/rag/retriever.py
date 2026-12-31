"""Query-side retrieval over the persisted index.

Two chunk rankers share one page layer. BM25 is the baseline (`rag.retrieval:
bm25`); dense retrieval (`rag.retrieval: dense`) ranks the *same* chunks with a
local sentence-embedding model. Whichever scores the chunks, the retriever reports
*resume pages*: citations and the gold evidence are page-level, and a comparison
question needs the whole page of each candidate rather than three near-duplicate
windows of one long page. A page's score is the sum of its two best chunk scores,
so a page that mentions the query once, strongly, still beats a page that mentions
it weakly many times.

The public surface (`search_pages` -> `PageGroup`s with chunk provenance) is small
on purpose: chunking, indexing, context construction and citation verification do
not know or care which ranker produced the scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from resume_intelligence.config import RAGSettings, Settings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.rag.bm25 import BM25Index
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.dense import DENSE_FILE, DenseIndex
from resume_intelligence.rag.embedder import EmbeddingModel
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


def load_dense_index(index_path: Path, chunks: list[Chunk],
                     settings: Settings, embedder: EmbeddingModel | None = None
                     ) -> tuple[DenseIndex, EmbeddingModel]:
    """Load `dense.json` next to the BM25 index, refusing a stale one."""
    path = Path(index_path).with_name(DENSE_FILE)
    if not path.is_file():
        raise ConfigurationError(
            f"dense index not found: {path}\n"
            "  run `python run.py index --input <dir>` with rag.retrieval: dense")
    try:
        dense = DenseIndex.from_dict(read_json(path))
    except ValueError as exc:
        raise ConfigurationError(f"{path} is not a usable dense index ({exc}); re-run `run.py index`") from exc
    model = embedder or EmbeddingModel(settings.rag.embedding, settings.paths.cache)
    reason = dense.matches(chunks, settings.rag.embedding)
    if reason:
        raise ConfigurationError(
            f"dense index {path} is stale: {reason}\n  re-run `python run.py index --refresh`")
    return dense, model


class Retriever:
    """Page retriever with provenance: every hit knows its resume, page and text."""

    def __init__(self, payload: dict, *, dense: DenseIndex | None = None,
                 mode: str = "bm25", embedder: EmbeddingModel | None = None,
                 rrf_k: int = 60):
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
        self.mode = mode
        self.dense = dense
        self.embedder = embedder
        self.rrf_k = rrf_k
        if mode in ("dense", "hybrid") and (dense is None or embedder is None):
            raise ConfigurationError(f"{mode} retrieval needs a dense index and an embedder")

    @classmethod
    def load(cls, path: Path, settings: Settings | None = None,
             embedder: EmbeddingModel | None = None) -> "Retriever":
        path = Path(path)
        if not path.is_file():
            raise ConfigurationError(
                f"index not found: {path}\n  run `python run.py index --input <dir>` first"
            )
        try:
            payload = read_json(path)
        except ValueError as exc:
            raise ConfigurationError(f"{path} is not a valid index ({exc}); re-run `run.py index`") from exc
        mode = settings.rag.retrieval if settings else "bm25"
        dense = None
        if mode in ("dense", "hybrid"):
            dense, embedder = load_dense_index(path, [Chunk.from_dict(item)
                                                      for item in payload.get("chunks", [])],
                                               settings, embedder)
        return cls(payload, dense=dense, mode=mode, embedder=embedder,
                   rrf_k=settings.rag.rrf_k if settings else 60)

    @property
    def size(self) -> int:
        return len(self.chunks)

    def describe(self) -> dict:
        """What ranked the chunks, for the run manifest."""
        info = {"mode": self.mode, "index_fingerprint": self.fingerprint,
                "indexed_chunks": self.size}
        if self.mode == "hybrid":
            info["fusion"] = {"method": "rrf", "rrf_k": self.rrf_k,
                              "rankers": ["bm25", "dense"]}
        if self.mode in ("dense", "hybrid") and self.dense is not None:
            info["embedding"] = {
                "model": self.dense.model,
                "revision": self.dense.revision,
                "dim": self.dense.dim,
                "pooling": self.dense.pooling,
                "normalized": True,
            }
        return info

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(str(chunk_id))

    def page_chunks(self, resume_id: str, page: int) -> list[Chunk]:
        return list(self._by_page.get((resume_id, page), ()))

    def chunk_scores(self, query: str) -> dict[int, float]:
        """Score every chunk position: BM25 term match, cosine, or RRF of both."""
        if self.mode == "dense":
            return self.dense.scores(self.embedder.encode_query(query))
        if self.mode == "hybrid":
            return self._rrf_scores(query)
        return self._bm25.scores(query)

    def _rrf_scores(self, query: str) -> dict[int, float]:
        """Reciprocal Rank Fusion over the two chunk rankings.

        RRF(d) = sum over rankers of 1 / (k + rank_r(d)), with ranks counted from 1
        and k fixed at `rag.hybrid.rrf_k`. Only positive-scored chunks are ranked:
        a chunk no term of the query matches, or one whose embedding similarity is
        not positive, is not a candidate for either ranker.
        """
        fused: dict[int, float] = {}
        rankings = (self._bm25.scores(query),
                    self.dense.scores(self.embedder.encode_query(query)))
        for scores in rankings:
            ordered = sorted((position for position, score in scores.items() if score > 0.0),
                             key=lambda position: (-scores[position], position))
            for rank, position in enumerate(ordered, start=1):
                fused[position] = fused.get(position, 0.0) + 1.0 / (self.rrf_k + rank)
        return fused

    def search_pages(self, query: str, pages: int | None = None,
                     settings: RAGSettings | None = None) -> list[PageGroup]:
        """Best pages first, each with every chunk of that page in reading order."""
        limit = pages if pages is not None else (settings.top_pages if settings else 5)
        scored = self.chunk_scores(query)
        by_page: dict[tuple[str, int], list[float]] = {}
        for position, score in scored.items():
            chunk = self.chunks[position]
            by_page.setdefault((chunk.resume_id, chunk.page), []).append(score)

        ranked: list[PageGroup] = []
        for (resume_id, page), scores in by_page.items():
            top = sorted(scores, reverse=True)[:PAGE_SCORE_DEPTH]
            total = float(sum(top))
            if total <= 0.0:      # no lexical hit, or orthogonal/opposite embedding
                continue
            ranked.append(PageGroup(
                resume_id=resume_id,
                page=page,
                score=total,
                chunks=tuple(self._by_page[(resume_id, page)]),
            ))
        ranked.sort(key=lambda group: (-group.score, group.resume_id, group.page))
        return ranked[: max(0, limit)]


__all__ = ["INDEX_FILE", "PageGroup", "Retriever", "load_dense_index"]
