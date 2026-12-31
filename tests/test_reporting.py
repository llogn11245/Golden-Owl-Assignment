"""Reporting tests: one result object, two consistent files."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.evaluation import evaluator, reporting
from resume_intelligence.evaluation.performance_metrics import score_performance


def sample_metrics() -> dict:
    base = evaluator.evaluate(
        {"cv_a": {"name": "Ann Lee", "education": [], "experience": [], "skills": [],
                  "projects": [], "certifications": [], "email": None, "phone": None,
                  "location": None}},
        {"cv_a": {"name": "Ann Lee", "education": [], "experience": [], "skills": [],
                  "projects": [], "certifications": [], "email": None, "phone": None,
                  "location": None}},
        settings=EvaluationSettings(),
    )
    base["dataset"] = {
        "resumes": {"labelled": 1, "predicted": 1, "pages": 1, "chunks": 2,
                    "by_input_type": {"text_pdf": 1}},
        "questions": {"total": 1, "answerable": 1, "unanswerable": 0,
                      "multi_candidate": 0, "with_quote": 1},
        "questions_source": "labels/qa_gold.jsonl",
    }
    base["retrieval"] = {
        "status": "computed", "scored_questions": 1, "excluded_questions": [],
        "missing_questions": [], "recall_at_k": {"1": 1.0, "5": 1.0}, "mrr": 1.0,
        "evidence_coverage": 1.0,
        "per_question": [{"id": "qa_001", "first_gold_rank": 1, "gold_pages": ["cv_a:p1"],
                          "delivered_pages": ["cv_a:p1"], "recall": {"1": 1.0},
                          "evidence_coverage": 1.0}],
    }
    base["qa"] = {
        "status": "computed", "scored_questions": 1, "answer_f1": 1.0,
        "answer_correct_rate": 1.0,
        "citation": {"page_precision": 1.0, "page_recall": 1.0, "page_f1": 1.0,
                     "exact_page_match_rate": 1.0, "quote_verbatim_rate": 1.0,
                     "quote_evidence_rate": 1.0},
        "refusal": {"correct_refusal_rate": None, "false_refusal_rate": 0.0},
        "counts": {"questions": 1, "answered": 1},
        "per_question": [],
        "answers_path": "out/answers/answers.jsonl",
    }
    base["performance"] = score_performance(
        index_manifest={"run": {"seconds": 0.1, "cost_usd": 0.0, "cached": False,
                                "chunker_version": 2},
                        "counts": {"resumes": 1, "pages": 1, "chunks": 2}},
        ask_manifest={"run": {"seconds": 2.0, "cost_usd": 0.0004, "model": "m"},
                      "usage": {"prompt_tokens": 10, "output_tokens": 5,
                                "total_tokens": 15, "cached_answers": 0},
                      "counts": {"questions": 1, "answered": 1, "failed": 0},
                      "per_question": [{"id": "qa_001", "seconds": 2.0, "status": "ok",
                                        "cached": False}]},
    )
    return base


class ReportingTest(unittest.TestCase):
    def test_markdown_reports_the_same_numbers_as_the_json(self):
        metrics = sample_metrics()
        markdown = reporting.to_markdown(metrics)
        self.assertIn("## Dataset", markdown)
        self.assertIn("## Kết quả tổng quan", markdown)
        self.assertIn("## Retrieval", markdown)
        self.assertIn("## Hỏi đáp (QA)", markdown)
        self.assertIn("## Hiệu năng hệ thống", markdown)
        self.assertIn("text-based PDF", markdown)
        self.assertIn("| metric | value |", markdown)
        self.assertNotIn("by_tier", markdown)
        self.assertIn("1.000", markdown)
        self.assertIn("Cách đọc các metric", markdown)

    def test_missing_sections_are_reported_as_not_run(self):
        metrics = sample_metrics()
        metrics["retrieval"] = {"status": "not_run", "reason": "no retrieval sidecar"}
        metrics["qa"] = {"status": "not_run", "reason": "no answers"}
        markdown = reporting.to_markdown(metrics)
        self.assertIn("Chưa chạy: no retrieval sidecar", markdown)
        self.assertIn("Chưa chạy: no answers", markdown)

    def test_error_list_prints_the_expected_value(self):
        metrics = sample_metrics()
        metrics["errors"] = {
            "total": 1, "by_kind": {"missing": 1}, "by_section": {"skills": 1},
            "items": [{"resume_id": "cv_x", "field": "skills", "kind": "missing",
                       "expected": "MLOps", "predicted": None, "similarity": None}],
        }
        markdown = reporting.to_markdown(metrics)
        self.assertIn("expected 'MLOps'", markdown)
        self.assertNotIn("gold None", markdown)

    def test_write_reports_creates_both_files(self):
        metrics = sample_metrics()
        with tempfile.TemporaryDirectory() as name:
            json_path = Path(name) / "metrics.json"
            markdown_path = Path(name) / "metrics.md"
            reporting.write_reports(metrics, json_path, markdown_path)
            stored = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertEqual(stored["retrieval"]["mrr"], metrics["retrieval"]["mrr"])
            self.assertIn(f"{stored['retrieval']['mrr']:.3f}", markdown)

    def test_cached_answers_do_not_define_latency(self):
        performance = score_performance(None, {
            "run": {"seconds": 0.1, "cost_usd": 0.0},
            "counts": {"questions": 1, "answered": 1},
            "per_question": [{"id": "qa_001", "seconds": 0.001, "status": "ok",
                              "cached": True}],
        }, None)
        self.assertIsNone(performance["answering"]["p50_seconds"])
        self.assertEqual(performance["answering"]["billed_answers"], 0)

    def test_performance_is_null_without_manifests(self):
        performance = score_performance(None, None, None)
        self.assertEqual(performance["status"], "not_run")
        self.assertIsNone(performance["indexing"])
        self.assertIsNone(performance["answering"])


if __name__ == "__main__":
    unittest.main()
