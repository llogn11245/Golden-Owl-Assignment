"""BM25 tests: ranking, unseen terms, persistence and version guard."""
from __future__ import annotations

import unittest

from resume_intelligence.rag.bm25 import BM25Index, tokenize
from resume_intelligence.rag.chunker import Chunk


def chunk(resume_id: str, text: str, page: int = 1, first: int = 0) -> Chunk:
    return Chunk(chunk_id=f"{resume_id}-p{page:02d}-b{first:03d}-{first + 1:03d}",
                 resume_id=resume_id, page=page, text=text,
                 first_block=first, last_block=first + 1)


class TokenizerTest(unittest.TestCase):
    def test_technical_tokens_stay_whole(self):
        self.assertEqual(tokenize("C#, C++ and M.Tech. in 2022-06 HL7 FHIR"),
                         ["c#", "c++", "and", "m.tech", "in", "2022-06", "hl7", "fhir"])

    def test_trailing_stops_are_not_part_of_the_token(self):
        self.assertEqual(tokenize("Python. Snowflake.- end."), ["python", "snowflake", "end"])

    def test_single_character_tokens_are_dropped(self):
        # `Miles's` splits into "miles" + "s"; the stray "s" matched OCR noise pages.
        self.assertEqual(tokenize("Miles's 8 s x 9"), ["miles"])

    def test_punctuation_only_text_is_empty(self):
        self.assertEqual(tokenize("--- ... ###"), [])


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            chunk("cv_a", "Python SQL Snowflake data scientist"),
            chunk("cv_b", "physical therapist triage care coordination"),
            chunk("cv_c", "Python prompt engineering vector search pinecone"),
        ]
        self.index = BM25Index.build(self.chunks)

    def test_exact_term_ranks_first(self):
        hits = self.index.search("pinecone", 3)
        self.assertEqual(hits[0][0].resume_id, "cv_c")
        self.assertGreater(hits[0][1], 0.0)

    def test_shared_term_returns_several_chunks(self):
        hits = self.index.search("python", 5)
        self.assertEqual({hit[0].resume_id for hit in hits}, {"cv_a", "cv_c"})

    def test_unknown_term_returns_nothing(self):
        self.assertEqual(self.index.search("kubernetes", 5), [])

    def test_rarer_term_scores_higher_than_common_one(self):
        # Same document, same term frequency: only document frequency differs.
        rare = self.index.scores("pinecone")[2]
        common = self.index.scores("python")[2]
        self.assertGreater(rare, common)

    def test_k_limits_results(self):
        self.assertEqual(len(self.index.search("python pinecone", 1)), 1)

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.index.search("", 5), [])


class PersistenceTest(unittest.TestCase):
    def test_round_trip_keeps_scores(self):
        chunks = [chunk("cv_a", "alpha beta"), chunk("cv_b", "gamma delta")]
        original = BM25Index.build(chunks)
        restored = BM25Index.from_dict(original.to_dict(), chunks)
        self.assertEqual(restored.search("alpha", 1)[0][0].resume_id, "cv_a")
        self.assertEqual(restored.scores("beta"), original.scores("beta"))

    def test_version_mismatch_is_rejected(self):
        payload = BM25Index.build([chunk("cv_a", "alpha")]).to_dict()
        payload["version"] = 999
        with self.assertRaises(ValueError):
            BM25Index.from_dict(payload, [chunk("cv_a", "alpha")])

    def test_length_table_must_match_chunks(self):
        payload = BM25Index.build([chunk("cv_a", "alpha")]).to_dict()
        with self.assertRaises(ValueError):
            BM25Index.from_dict(payload, [chunk("cv_a", "alpha"), chunk("cv_b", "beta")])


if __name__ == "__main__":
    unittest.main()
