"""Hybrid retrieval tests: RRF fusion, determinism, tie handling, provenance.

Both rankers are stubbed (BM25 through the index payload, dense through a stub
embedder), so the fused scores are exact numbers and nothing is downloaded.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from resume_intelligence.rag.bm25 import BM25Index
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.dense import DenseIndex
from resume_intelligence.rag.indexer import INDEX_VERSION
from resume_intelligence.rag.retriever import Retriever

CHUNKS = [
    Chunk(chunk_id="cv_a-p01-b000-005", resume_id="cv_a", page=1,
          text="python sql snowflake", first_block=0, last_block=5),
    Chunk(chunk_id="cv_a-p01-b006-010", resume_id="cv_a", page=1,
          text="nursing leadership", first_block=6, last_block=10),
    Chunk(chunk_id="cv_b-p01-b000-005", resume_id="cv_b", page=1,
          text="snowflake pipelines airflow", first_block=0, last_block=5),
]


class StubEmbedder:
    """Query vector is fixed; chunk vectors are set per test."""

    def __init__(self, rows, query):
        self.settings = SimpleNamespace(model="stub", revision="rev1")
        self.dim = len(rows[0])
        self._rows = np.asarray(rows, dtype=np.float32)
        self._query = np.asarray(query, dtype=np.float32)

    def encode_chunks(self, chunks):
        return self._rows

    def encode_query(self, query):
        return self._query


def payload() -> dict:
    return {
        "version": INDEX_VERSION,
        "fingerprint": "abc123",
        "built_at": "2026-12-31T00:00:00",
        "chunks": [chunk.to_dict() for chunk in CHUNKS],
        "roster": [],
        "bm25": BM25Index.build(CHUNKS).to_dict(),
    }


def hybrid(rows, query, rrf_k: int = 60) -> Retriever:
    embedder = StubEmbedder(rows, query)
    dense = DenseIndex.build(CHUNKS, embedder)
    return Retriever(payload(), dense=dense, mode="hybrid", embedder=embedder,
                     rrf_k=rrf_k)


class RRFTest(unittest.TestCase):
    def test_fused_score_is_one_over_k_plus_rank_from_each_ranker(self):
        # BM25: chunk 0 ("snowflake") then chunk 2 ("snowflake"). Dense prefers
        # chunk 2, then chunk 1, then chunk 0.
        # Both rankers order these two chunks first and second (the dense cosine
        # of chunk 1 is 0, so it is not a dense candidate at all).
        retriever = hybrid([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], [1.0, 0.0])
        scores = retriever.chunk_scores("snowflake")
        self.assertAlmostEqual(scores[0], 2 / 61, places=9)
        self.assertAlmostEqual(scores[2], 2 / 62, places=9)
        self.assertNotIn(1, scores)

    def test_pages_keep_their_provenance_and_reading_order(self):
        retriever = hybrid([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], [1.0, 0.0])
        groups = retriever.search_pages("snowflake", pages=2)
        self.assertEqual([(group.resume_id, group.page) for group in groups],
                         [("cv_a", 1), ("cv_b", 1)])
        self.assertEqual(groups[0].chunk_ids,
                         [CHUNKS[0].chunk_id, CHUNKS[1].chunk_id])
        for group in groups:
            for chunk in group.chunks:
                self.assertTrue(chunk.citable)

    def test_rrf_k_changes_the_flatness_not_the_metadata(self):
        small = hybrid([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], [1.0, 0.0], rrf_k=1)
        self.assertAlmostEqual(small.chunk_scores("snowflake")[0], 1.0, places=9)

    def test_ties_are_broken_by_chunk_position(self):
        class EqualDense(Retriever):
            pass

        embedder = StubEmbedder([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], [1.0, 0.0])
        dense = DenseIndex.build(CHUNKS, embedder)
        retriever = EqualDense(payload(), dense=dense, mode="hybrid",
                               embedder=embedder, rrf_k=60)
        # BM25 has no match at all, so only the dense ranking contributes; equal
        # similarities must fall back to ascending chunk position.
        scores = retriever.chunk_scores("kubernetes")
        self.assertEqual(sorted(scores, key=lambda position: (-scores[position], position)),
                         [0, 1, 2])

    def test_a_negative_similarity_is_not_a_dense_candidate(self):
        retriever = hybrid([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]], [1.0, 0.0])
        scores = retriever.chunk_scores("kubernetes")
        self.assertNotIn(1, scores)

    def test_describe_names_the_fusion_and_both_rankers(self):
        info = hybrid([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], [1.0, 0.0]).describe()
        self.assertEqual(info["mode"], "hybrid")
        self.assertEqual(info["fusion"], {"method": "rrf", "rrf_k": 60,
                                          "rankers": ["bm25", "dense"]})
        self.assertEqual(info["embedding"]["model"], "stub")

    def test_hybrid_needs_the_dense_index(self):
        from resume_intelligence.errors import ConfigurationError

        with self.assertRaises(ConfigurationError):
            Retriever(payload(), mode="hybrid")

    def test_hybrid_load_requires_a_dense_file(self):
        from resume_intelligence.config import RAGSettings, Settings
        from resume_intelligence.errors import ConfigurationError
        from resume_intelligence.rag.indexer import INDEX_FILE
        from resume_intelligence.utils import write_json

        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / INDEX_FILE
            write_json(path, payload())
            settings = Settings(rag=RAGSettings(retrieval="hybrid"))
            with self.assertRaises(ConfigurationError) as caught:
                Retriever.load(path, settings)
        self.assertIn("dense index not found", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
