"""Dense index tests: cosine ranking, persistence, and staleness detection.

Vectors come from a stub embedder, so the arithmetic is exact and nothing is
downloaded. The stub deliberately returns un-normalised rows to prove that
`DenseIndex.build` enforces the unit-norm contract the cosine score relies on.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from resume_intelligence.config import EmbeddingSettings, RAGSettings
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.dense import DenseIndex


class StubEmbedder:
    def __init__(self, rows, model: str = "stub-model", revision: str = "rev1"):
        self.settings = SimpleNamespace(model=model, revision=revision)
        self.dim = len(rows[0]) if rows else 0
        self._rows = np.asarray(rows, dtype=np.float32)

    def encode_chunks(self, chunks):
        return self._rows


def chunk(resume_id: str, text: str, page: int = 1) -> Chunk:
    return Chunk(chunk_id=f"{resume_id}-p{page:02d}-b000-005", resume_id=resume_id,
                 page=page, text=text, first_block=0, last_block=5)


CHUNKS = [chunk("cv_a", "python sql"), chunk("cv_a", "nursing", page=2),
          chunk("cv_b", "snowflake pipelines")]


class DenseIndexTest(unittest.TestCase):
    def index(self, rows=None) -> DenseIndex:
        return DenseIndex.build(CHUNKS, StubEmbedder(rows or [[1.0, 0.0], [0.0, 1.0],
                                                              [3.0, 4.0]]))

    def test_build_keeps_chunk_order_and_enforces_unit_length(self):
        index = self.index()
        self.assertEqual(list(index.chunk_ids), [item.chunk_id for item in CHUNKS])
        np.testing.assert_allclose(np.linalg.norm(index.vectors, axis=1), [1.0, 1.0, 1.0],
                                   atol=1e-6)
        self.assertEqual(index.model, "stub-model")
        self.assertEqual(index.revision, "rev1")

    def test_cosine_scores_rank_similar_directions_first(self):
        index = self.index()
        scores = index.scores(np.array([1.0, 0.0], dtype=np.float32))
        self.assertAlmostEqual(scores[0], 1.0, places=6)
        self.assertAlmostEqual(scores[1], 0.0, places=6)
        self.assertAlmostEqual(scores[2], 0.6, places=6)      # 3/5 for (3,4)

    def test_query_width_must_match_the_index(self):
        with self.assertRaises(ValueError):
            self.index().scores(np.array([1.0, 0.0, 0.0], dtype=np.float32))

    def test_empty_index_scores_nothing(self):
        index = DenseIndex.build([], StubEmbedder([]))
        self.assertEqual(index.scores(np.zeros(384, dtype=np.float32)), {})

    def test_persists_and_reloads_exactly(self):
        index = self.index()
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "dense.json"
            path.write_text(json.dumps(index.to_dict()), encoding="utf-8")
            reloaded = DenseIndex.from_dict(json.loads(path.read_text()))
        np.testing.assert_array_equal(reloaded.vectors, index.vectors)
        self.assertEqual(reloaded.chunk_ids, index.chunk_ids)
        self.assertEqual(reloaded.dim, index.dim)

    def test_version_and_shape_mismatches_are_rejected(self):
        payload = self.index().to_dict()
        payload["version"] = 99
        with self.assertRaises(ValueError):
            DenseIndex.from_dict(payload)

        payload = self.index().to_dict()
        payload["chunk_ids"] = payload["chunk_ids"][:1]
        with self.assertRaises(ValueError):
            DenseIndex.from_dict(payload)

    def test_match_reports_why_an_index_is_stale(self):
        settings = EmbeddingSettings(model="stub-model", revision="rev1", dim=2)
        index = self.index()
        self.assertEqual(index.matches(CHUNKS, settings), "")

        self.assertIn("chunk list changed",
                      index.matches(CHUNKS[:2], settings))
        self.assertIn("config pins", index.matches(
            CHUNKS, EmbeddingSettings(model="other-model", revision="rev1", dim=2)))
        self.assertIn("config pins", index.matches(
            CHUNKS, EmbeddingSettings(model="stub-model", revision="rev2", dim=2)))
        self.assertIn("wide", index.matches(
            CHUNKS, EmbeddingSettings(model="stub-model", revision="rev1", dim=3)))


class RetrieverDenseTest(unittest.TestCase):
    def setUp(self):
        from resume_intelligence.rag.bm25 import BM25Index
        from resume_intelligence.rag.indexer import INDEX_VERSION

        self.payload = {
            "version": INDEX_VERSION,
            "fingerprint": "abc123",
            "built_at": "2026-12-31T00:00:00",
            "chunks": [item.to_dict() for item in CHUNKS],
            "roster": [],
            "bm25": BM25Index.build(CHUNKS).to_dict(),
        }

    def retriever(self, mode: str = "dense"):
        from resume_intelligence.rag.retriever import Retriever

        embedder = StubEmbedder([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
        embedder.encode_query = lambda query: np.array([1.0, 0.0], dtype=np.float32)
        dense = DenseIndex.build(CHUNKS, embedder)
        return Retriever(self.payload, dense=dense, mode=mode, embedder=embedder)

    def test_dense_mode_ranks_pages_by_cosine(self):
        groups = self.retriever().search_pages("anything", pages=2)
        self.assertEqual([(group.resume_id, group.page) for group in groups],
                         [("cv_a", 1), ("cv_b", 1)])

    def test_dense_pages_drop_non_positive_similarity(self):
        groups = self.retriever().search_pages("anything", pages=5)
        self.assertNotIn(("cv_a", 2), [(group.resume_id, group.page) for group in groups])

    def test_dense_mode_needs_a_dense_index(self):
        from resume_intelligence.errors import ConfigurationError
        from resume_intelligence.rag.retriever import Retriever

        with self.assertRaises(ConfigurationError):
            Retriever(self.payload, mode="dense")

    def test_describe_names_the_ranker(self):
        self.assertEqual(self.retriever().describe()["mode"], "dense")
        self.assertEqual(self.retriever().describe()["embedding"]["dim"], 2)
        self.assertEqual(self.retriever("bm25").describe(), {
            "mode": "bm25", "index_fingerprint": "abc123", "indexed_chunks": 3})

    def test_missing_dense_file_is_a_configuration_error(self):
        from resume_intelligence.config import Settings
        from resume_intelligence.errors import ConfigurationError
        from resume_intelligence.rag.retriever import Retriever
        from resume_intelligence.rag.indexer import INDEX_FILE

        settings = Settings(rag=RAGSettings(retrieval="dense"))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / INDEX_FILE
            path.write_text(json.dumps(self.payload), encoding="utf-8")
            with self.assertRaises(ConfigurationError) as caught:
                Retriever.load(path, settings)
        self.assertIn("dense index not found", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
