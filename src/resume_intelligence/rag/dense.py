"""Dense retrieval index: one unit vector per chunk, cosine similarity.

Deliberately small and dependency-light (numpy only): the corpus is a few hundred
chunks, so an exhaustive dot product is faster than any approximate index and has
no recall loss to explain.

The index stores the chunk ids it was built from, in order. That is the staleness
check: if the corpus, the chunker or the embedding model changes, the ids or the
pinned model identity no longer match and `Retriever.load` refuses the file instead
of silently ranking with a vector that belongs to different text.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.embedder import (
    POOLING,
    EmbeddingModel,
    _normalise,
    decode_vectors,
    encode_vectors,
)

DENSE_VERSION = 1
DENSE_FILE = "dense.json"


@dataclass
class DenseIndex:
    """Chunk vectors plus the identity of whatever produced them."""

    chunk_ids: tuple[str, ...] = ()
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    model: str = ""
    revision: str = ""
    dim: int = 0
    pooling: str = POOLING

    # -- construction ------------------------------------------------------ #
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: EmbeddingModel) -> "DenseIndex":
        vectors = embedder.encode_chunks(chunks)
        if vectors.shape[0] != len(chunks):
            raise ValueError("embedding model returned a different number of rows")
        if vectors.size and vectors.shape[1] != embedder.dim:
            raise ValueError(
                f"embedding model returned {vectors.shape[1]} values per chunk, "
                f"config says {embedder.dim}")
        return cls(
            chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
            vectors=_normalise(vectors),   # the cosine contract, enforced here
            model=embedder.settings.model,
            revision=embedder.settings.revision or "main",
            dim=embedder.dim,
        )

    # -- scoring ----------------------------------------------------------- #
    def scores(self, query_vector: np.ndarray) -> dict[int, float]:
        """Cosine similarity of one query vector against every chunk."""
        if self.vectors.size == 0 or query_vector.size == 0:
            return {}
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"query vector has {query.shape[0]} values, index has {self.vectors.shape[1]}")
        similarity = self.vectors @ query
        return {position: float(value) for position, value in enumerate(similarity)}

    # -- persistence ------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "version": DENSE_VERSION,
            "model": self.model,
            "revision": self.revision,
            "dim": self.dim,
            "pooling": self.pooling,
            "normalized": True,
            "chunks": len(self.chunk_ids),
            "chunk_ids": list(self.chunk_ids),
            "vectors": encode_vectors(self.vectors),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "DenseIndex":
        version = int(payload.get("version", 0))
        if version != DENSE_VERSION:
            raise ValueError(f"dense index version {version} is not {DENSE_VERSION}")
        dim = int(payload.get("dim", 0))
        chunk_ids = tuple(str(item) for item in payload.get("chunk_ids") or [])
        vectors = decode_vectors(str(payload.get("vectors") or ""), dim)
        if len(chunk_ids) != vectors.shape[0]:
            raise ValueError(
                f"dense index has {len(chunk_ids)} chunk ids but {vectors.shape[0]} vectors")
        return cls(chunk_ids=chunk_ids, vectors=vectors,
                   model=str(payload.get("model", "")),
                   revision=str(payload.get("revision", "")),
                   dim=dim, pooling=str(payload.get("pooling", POOLING)))

    # -- validation -------------------------------------------------------- #
    def matches(self, chunks: list[Chunk], settings) -> str:
        """Empty string when this index can rank `chunks`, else the reason it cannot."""
        if tuple(chunk.chunk_id for chunk in chunks) != self.chunk_ids:
            return "chunk list changed (different corpus or chunker)"
        if self.model != settings.model or self.revision != (settings.revision or "main"):
            return (f"index was built with {self.model}@{self.revision}, "
                    f"config pins {settings.model}@{settings.revision or 'main'}")
        if self.dim != settings.dim:
            return f"index is {self.dim}-wide, config says {settings.dim}"
        return ""


__all__ = ["DENSE_FILE", "DENSE_VERSION", "DenseIndex"]
