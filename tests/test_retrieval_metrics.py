"""Retrieval metric tests: page-level recall, MRR, evidence coverage, exclusions."""
from __future__ import annotations

import unittest

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.evaluation.retrieval_metrics import (
    gold_evidence,
    quote_coverage,
    score_retrieval,
)

QUESTION = {
    "id": "qa_001",
    "answerable": True,
    "citations": [{"resume_id": "cv_a", "page": 1, "quote": "Design Lead at Anthropic"}],
}


def row(pages: list[tuple[str, int]], chunks: list[str] | None = None,
        question_id: str = "qa_001") -> dict:
    return {
        "id": question_id,
        "query": "q",
        "pages": [{"resume_id": resume_id, "page": page, "score": 1.0,
                   "chunk_ids": [f"{resume_id}-p{page:02d}-b000-005"]}
                  for resume_id, page in pages],
        "chunks": chunks if chunks is not None else
        [f"{resume_id}-p{page:02d}-b000-005" for resume_id, page in pages],
    }


class QuoteCoverageTest(unittest.TestCase):
    def test_full_overlap_and_partial_overlap(self):
        self.assertEqual(quote_coverage("Design Lead", "Design Lead at Anthropic"), 1.0)
        self.assertEqual(quote_coverage("Design Lead at Anthropic", "Design Lead"), 0.5)
        self.assertEqual(quote_coverage("", "anything"), 1.0)
        self.assertEqual(quote_coverage("Kubernetes", "Design Lead at Anthropic"), 0.0)


class GoldEvidenceTest(unittest.TestCase):
    def test_null_quotes_are_not_evidence(self):
        question = {"citations": [
            {"resume_id": "cv_a", "page": 1, "quote": "Real"},
            {"resume_id": "cv_b", "page": 1, "quote": None},
        ]}
        self.assertEqual([item["resume_id"] for item in gold_evidence(question)], ["cv_a"])


class RecallTest(unittest.TestCase):
    def test_rank_of_the_gold_page_drives_recall_and_mrr(self):
        metrics = score_retrieval(
            [QUESTION],
            [row([("cv_x", 1), ("cv_a", 1), ("cv_y", 1)])],
            EvaluationSettings(),
        )
        self.assertEqual(metrics["status"], "computed")
        self.assertEqual(metrics["recall_at_k"]["1"], 0.0)
        self.assertEqual(metrics["recall_at_k"]["3"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)
        self.assertEqual(metrics["per_question"][0]["first_gold_rank"], 2)

    def test_no_gold_page_gives_zero_not_null(self):
        metrics = score_retrieval([QUESTION], [row([("cv_x", 1)])], EvaluationSettings())
        self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(metrics["per_question"][0]["first_gold_rank"], None)

    def test_multiple_gold_pages_are_averaged(self):
        question = {"id": "qa_002", "citations": [
            {"resume_id": "cv_a", "page": 1, "quote": "one"},
            {"resume_id": "cv_b", "page": 1, "quote": "two"},
        ]}
        metrics = score_retrieval([question], [row([("cv_a", 1)], question_id="qa_002")],
                                  EvaluationSettings())
        self.assertEqual(metrics["recall_at_k"]["1"], 0.5)
        self.assertEqual(metrics["recall_at_k"]["5"], 0.5)

    def test_questions_without_a_quote_are_excluded(self):
        question = {"id": "qa_030", "answerable": False,
                    "citations": [{"resume_id": "cv_a", "page": 1, "quote": None}]}
        metrics = score_retrieval([question, QUESTION], [row([("cv_a", 1)])],
                                  EvaluationSettings())
        self.assertEqual(metrics["excluded_questions"], ["qa_030"])
        self.assertEqual(metrics["scored_questions"], 1)

    def test_unanswered_question_is_reported_as_missing(self):
        metrics = score_retrieval([QUESTION], [{"id": "qa_999", "pages": []}],
                                  EvaluationSettings())
        self.assertEqual(metrics["missing_questions"], ["qa_001"])
        self.assertEqual(metrics["status"], "not_run")

    def test_evidence_coverage_uses_delivered_chunk_text(self):
        question = {"id": "qa_003", "citations": [
            {"resume_id": "cv_a", "page": 1, "quote": "Design Lead at Anthropic"}]}
        chunk_texts = {"cv_a-p01-b000-005": "Design Lead at Anthropic"}
        metrics = score_retrieval([question], [row([("cv_a", 1)], question_id="qa_003")],
                                  EvaluationSettings(), chunk_texts)
        self.assertEqual(metrics["evidence_coverage"], 1.0)

        metrics = score_retrieval([question], [row([("cv_a", 1)], question_id="qa_003")],
                                  EvaluationSettings(),
                                  {"cv_a-p01-b000-005": "Something else entirely"})
        self.assertEqual(metrics["evidence_coverage"], 0.0)

    def test_no_sidecar_is_not_run(self):
        metrics = score_retrieval([QUESTION], [], EvaluationSettings())
        self.assertEqual(metrics["status"], "not_run")
        self.assertIsNone(metrics["mrr"])
        self.assertIsNone(metrics["recall_at_k"]["1"])


class MultiCandidateTest(unittest.TestCase):
    def test_only_questions_spanning_resumes_are_averaged(self):
        cross = {"id": "qa_010", "citations": [
            {"resume_id": "cv_a", "page": 1, "quote": "one"},
            {"resume_id": "cv_b", "page": 1, "quote": "two"},
        ]}
        rows = [row([("cv_a", 1)], question_id="qa_001"),
                row([("cv_a", 1), ("cv_x", 1)], question_id="qa_010")]
        metrics = score_retrieval([QUESTION, cross], rows, EvaluationSettings())
        multi = metrics["multi_candidate"]
        self.assertEqual(multi["questions"], ["qa_010"])
        self.assertEqual(multi["count"], 1)
        self.assertEqual(multi["recall_at_k"]["5"], 0.5)
        self.assertEqual(metrics["recall_at_k"]["5"], 0.75)

    def test_no_cross_candidate_question_reports_an_empty_subset(self):
        metrics = score_retrieval([QUESTION], [row([("cv_a", 1)])], EvaluationSettings())
        self.assertEqual(metrics["multi_candidate"]["count"], 0)
        self.assertIsNone(metrics["multi_candidate"]["evidence_coverage"])


if __name__ == "__main__":
    unittest.main()
