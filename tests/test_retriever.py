"""Retriever tests: page ranking, chunk provenance and index guards."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from resume_intelligence.config import RAGSettings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.rag.bm25 import BM25Index
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.indexer import INDEX_FILE, INDEX_VERSION
from resume_intelligence.rag.retriever import Retriever


def chunk(resume_id: str, text: str, page: int = 1, first: int = 0) -> Chunk:
    return Chunk(chunk_id=f"{resume_id}-p{page:02d}-b{first:03d}-{first + 5:03d}",
                 resume_id=resume_id, page=page, text=text, first_block=first,
                 last_block=first + 5, header=f"{resume_id} header")


def payload(chunks: list[Chunk]) -> dict:
    return {
        "version": INDEX_VERSION,
        "fingerprint": "abc123",
        "built_at": "2026-12-31T00:00:00",
        "chunks": [item.to_dict() for item in chunks],
        "roster": [{"resume_id": "cv_a", "name": "Ann Lee", "email": None}],
        "bm25": BM25Index.build(chunks).to_dict(),
    }


class RetrieverTest(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            chunk("cv_a", "Python SQL snowflake", page=1, first=0),
            chunk("cv_a", "triage care coordination", page=2, first=0),
            chunk("cv_b", "snowflake pipelines airflow", page=1, first=0),
        ]

    def retriever(self) -> Retriever:
        return Retriever(payload(self.chunks))

    def test_pages_are_ranked_by_their_best_chunks(self):
        groups = self.retriever().search_pages("snowflake", pages=2)
        self.assertEqual([(group.resume_id, group.page) for group in groups],
                         [("cv_a", 1), ("cv_b", 1)])
        self.assertGreater(groups[0].score, 0.0)

    def test_a_page_is_returned_whole_in_reading_order(self):
        chunks = [chunk("cv_a", "snowflake data", page=1, first=0),
                  chunk("cv_a", "engineer education", page=1, first=6),
                  chunk("cv_b", "unrelated", page=1, first=0)]
        groups = Retriever(payload(chunks)).search_pages("snowflake", pages=1)
        self.assertEqual(len(groups), 1)
        self.assertEqual([item.text for item in groups[0].chunks],
                         ["snowflake data", "engineer education"])
        self.assertEqual(groups[0].chunk_ids, [chunks[0].chunk_id, chunks[1].chunk_id])

    def test_unmatched_query_returns_no_page(self):
        self.assertEqual(self.retriever().search_pages("kubernetes", pages=5), [])

    def test_settings_supply_the_page_budget(self):
        groups = self.retriever().search_pages("snowflake", settings=RAGSettings(top_pages=1))
        self.assertEqual(len(groups), 1)

    def test_page_chunks_and_chunk_lookup(self):
        retriever = self.retriever()
        self.assertEqual([item.text for item in retriever.page_chunks("cv_a", 2)],
                         ["triage care coordination"])
        self.assertEqual(retriever.chunk(self.chunks[2].chunk_id).resume_id, "cv_b")
        self.assertIsNone(retriever.chunk("does-not-exist"))
        self.assertEqual(retriever.size, 3)
        self.assertEqual(retriever.roster[0]["name"], "Ann Lee")
        self.assertEqual(retriever.fingerprint, "abc123")

    def test_group_serialises_its_provenance(self):
        group = self.retriever().search_pages("snowflake", pages=1)[0]
        self.assertEqual(group.to_dict(), {
            "resume_id": "cv_a", "page": 1, "score": round(group.score, 4),
            "chunk_ids": [self.chunks[0].chunk_id],
        })

    def test_missing_index_raises_a_configuration_error(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(ConfigurationError):
                Retriever.load(Path(name) / "index.json")

    def test_wrong_index_version_is_rejected(self):
        data = payload(self.chunks)
        data["version"] = INDEX_VERSION + 1
        with self.assertRaises(ConfigurationError):
            Retriever(data)

    def test_loads_a_written_index_file(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / INDEX_FILE
            path.write_text(json.dumps(payload(self.chunks)), encoding="utf-8")
            self.assertEqual(Retriever.load(path).size, 3)


if __name__ == "__main__":
    unittest.main()
