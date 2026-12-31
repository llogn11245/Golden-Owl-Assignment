"""Okapi BM25 over resume chunks — the Task 1 retrieval baseline.

Deliberately dependency-free (stdlib only) and index-format-stable: the retriever
speaks to `BM25Index` through `search()`, so a later dense/hybrid retriever can be
added next to it without touching chunking or answer generation.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from resume_intelligence.rag.chunker import Chunk

BM25_VERSION = 3

# Keeps technical tokens whole: "c#", "c++", "m.tech.", "2022-06", "hl7".
_TOKEN = re.compile(r"[a-z0-9][a-z0-9#+.\-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase lexical tokens; single characters carry no signal in this corpus.

    Trailing dots and hyphens are stripped so that "Python." matches "python" and
    "retrieval." matches "retrieval" (an OCR'd resume ends a line with a full stop
    far more often than with a word). Internal punctuation stays, so "m.tech.",
    "c++", "c#" and "2022-06" remain single terms.

    Dropping length-1 tokens (digits and letters) keeps OCR noise pages — which in
    this corpus contain lines like "8" or "s" — out of the ranking, and keeps the
    possessive split of "Miles's" from matching every stray "s".
    """
    cleaned = (token.rstrip(".-") for token in _TOKEN.findall(text.lower()))
    return [token for token in cleaned if len(token) > 1]


@dataclass
class BM25Index:
    """Inverted index over chunk texts; picklable through to_dict/from_dict."""

    chunks: list[Chunk] = field(default_factory=list)
    postings: dict[str, dict[int, int]] = field(default_factory=dict)
    lengths: list[int] = field(default_factory=list)
    avg_length: float = 0.0
    k1: float = 1.5
    b: float = 0.75

    # -- construction ------------------------------------------------------ #
    @classmethod
    def build(cls, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        postings: dict[str, dict[int, int]] = {}
        lengths: list[int] = []
        for position, chunk in enumerate(chunks):
            tokens = tokenize(chunk.search_text)
            lengths.append(len(tokens))
            if not tokens:
                continue
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                postings.setdefault(token, {})[position] = count
        average = (sum(lengths) / len(lengths)) if lengths else 0.0
        return cls(chunks=list(chunks), postings=postings, lengths=lengths,
                   avg_length=average, k1=k1, b=b)

    # -- scoring ----------------------------------------------------------- #
    def _idf(self, term: str) -> float:
        total = len(self.chunks)
        df = len(self.postings.get(term, ()))
        if not total or not df:
            return 0.0
        return math.log(1.0 + (total - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score per chunk position; terms absent from the index score 0."""
        terms = tokenize(query)
        if not terms or not self.chunks:
            return {}
        result: dict[int, float] = {}
        for term in terms:
            hits = self.postings.get(term)
            if not hits:
                continue
            idf = self._idf(term)
            for position, tf in hits.items():
                length = self.lengths[position] or 0
                norm = self.k1 * (1.0 - self.b + self.b * length / (self.avg_length or 1.0))
                result[position] = result.get(position, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + norm)
        return result

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Top-k chunks with a positive score, best first (stable tie-break)."""
        scored = self.scores(query)
        ordered = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        return [(self.chunks[position], score) for position, score in ordered[: max(0, k)]
                if score > 0.0]

    # -- persistence ------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {
            "version": BM25_VERSION,
            "k1": self.k1,
            "b": self.b,
            "avg_length": round(self.avg_length, 4),
            "lengths": self.lengths,
            # JSON object keys are strings; positions travel as strings too.
            "postings": {term: {str(position): count for position, count in hits.items()}
                         for term, hits in self.postings.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict, chunks: list[Chunk]) -> "BM25Index":
        version = int(payload.get("version", 0))
        if version != BM25_VERSION:
            raise ValueError(f"bm25 index version {version} is not {BM25_VERSION}")
        postings = {
            str(term): {int(position): int(count) for position, count in hits.items()}
            for term, hits in (payload.get("postings") or {}).items()
        }
        lengths = [int(value) for value in payload.get("lengths") or []]
        if len(lengths) != len(chunks):
            raise ValueError("bm25 index length table does not match the chunk list")
        return cls(chunks=list(chunks), postings=postings, lengths=lengths,
                   avg_length=float(payload.get("avg_length", 0.0)),
                   k1=float(payload.get("k1", 1.5)), b=float(payload.get("b", 0.75)))


__all__ = ["BM25_VERSION", "BM25Index", "tokenize"]
