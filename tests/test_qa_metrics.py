"""QA metric tests: token-F1 correctness, citation accuracy, refusal rates."""
from __future__ import annotations

import unittest

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.evaluation.qa_metrics import score_qa, token_f1, token_recall

SETTINGS = EvaluationSettings()

ANSWERABLE = {
    "id": "qa_001",
    "question": "What is Ann Lee's job?",
    "answer": "Ann Lee is a Design Lead at Anthropic.",
    "answerable": True,
    "citations": [{"resume_id": "cv_a", "page": 1, "quote": "Design Lead at Anthropic"}],
}

UNANSWERABLE = {
    "id": "qa_030",
    "question": "What was the salary?",
    "answer": "The resume does not state a salary.",
    "answerable": False,
    "citations": [{"resume_id": "cv_a", "page": 1, "quote": None}],
}


def answer(question_id: str, text: str, answerable: bool,
           pages: list[tuple[str, int]], quote: str = "Design Lead at Anthropic",
           with_quote: bool = True) -> dict:
    citations = []
    for resume_id, page in pages:
        citations.append({"resume_id": resume_id, "page": page,
                          "quote": quote if with_quote else None})
    return {"id": question_id, "answer": text, "answerable": answerable,
            "citations": citations}


class TokenF1Test(unittest.TestCase):
    def test_identical_text_scores_one(self):
        self.assertAlmostEqual(token_f1("Design Lead at Anthropic",
                                        "Design Lead at Anthropic"), 1.0)

    def test_partial_overlap_is_between_zero_and_one(self):
        score = token_f1("Design Lead", "Ann Lee is a Design Lead at Anthropic.")
        self.assertTrue(0.0 < score < 1.0)

    def test_token_recall_ignores_extra_words(self):
        self.assertEqual(token_recall("Yes, JavaScript is a listed skill of hers.",
                                      "Yes. JavaScript is listed among her skills."), 4 / 7)

    def test_unrelated_or_empty_text_scores_zero(self):
        self.assertEqual(token_f1("physical therapist", "Design Lead at Anthropic"), 0.0)
        self.assertEqual(token_f1("", "Design Lead at Anthropic"), 0.0)


class QAScoringTest(unittest.TestCase):
    def setUp(self):
        self.page_text = {("cv_a", 1): "Ann Lee\n2019-2024\nDesign Lead at Anthropic"}

    def test_correct_answer_and_citation(self):
        metrics = score_qa(
            [ANSWERABLE],
            [answer("qa_001", "Ann Lee is a Design Lead at Anthropic.", True, [("cv_a", 1)])],
            SETTINGS, self.page_text,
        )
        self.assertEqual(metrics["status"], "computed")
        self.assertEqual(metrics["answer_f1"], 1.0)
        self.assertEqual(metrics["answer_token_recall"], 1.0)
        self.assertEqual(metrics["answer_correct_rate"], 1.0)
        self.assertEqual(metrics["citation"]["page_f1"], 1.0)
        self.assertEqual(metrics["citation"]["quote_verbatim_rate"], 1.0)
        self.assertEqual(metrics["citation"]["quote_evidence_rate"], 1.0)
        self.assertEqual(metrics["refusal"]["false_refusal_rate"], 0.0)

    def test_wrong_page_and_wrong_answer_are_counted(self):
        metrics = score_qa(
            [ANSWERABLE],
            [answer("qa_001", "Ann Lee is a nurse.", True, [("cv_b", 2)])],
            EvaluationSettings(answer_f1_threshold=0.9), self.page_text,
        )
        self.assertEqual(metrics["citation"]["page_precision"], 0.0)
        self.assertEqual(metrics["citation"]["page_recall"], 0.0)
        self.assertEqual(metrics["citation"]["exact_page_match_rate"], 0.0)
        self.assertLess(metrics["answer_f1"], 0.9)
        self.assertFalse(metrics["per_question"][0]["answer_correct"])

    def test_false_refusal_is_measured_on_answerable_questions(self):
        metrics = score_qa([ANSWERABLE],
                           [answer("qa_001", "The resumes do not say.", False, [])],
                           SETTINGS, self.page_text)
        self.assertEqual(metrics["refusal"]["false_refusal_rate"], 1.0)
        self.assertEqual(metrics["refusal"]["correct_refusal_rate"], None)

    def test_correct_refusal_is_measured_on_unanswerable_questions(self):
        metrics = score_qa([UNANSWERABLE],
                           [answer("qa_030", "The resume does not state a salary.", False, [])],
                           SETTINGS, self.page_text)
        self.assertEqual(metrics["refusal"]["correct_refusal_rate"], 1.0)
        self.assertEqual(metrics["refusal"]["false_refusal_rate"], None)

    def test_answering_an_unanswerable_question_is_a_failure(self):
        metrics = score_qa([UNANSWERABLE],
                           [answer("qa_030", "150000 USD.", True, [("cv_a", 1)])],
                           SETTINGS, self.page_text)
        self.assertEqual(metrics["refusal"]["correct_refusal_rate"], 0.0)
        self.assertEqual(metrics["per_question"][0]["answer_correct"], False)

    def test_fabricated_quote_is_not_verbatim(self):
        metrics = score_qa(
            [ANSWERABLE],
            [answer("qa_001", "Ann Lee is a Design Lead at Anthropic.", True, [("cv_a", 1)],
                    quote="Design Lead at Google")],
            SETTINGS, self.page_text,
        )
        self.assertEqual(metrics["citation"]["quote_verbatim_rate"], 0.0)

    def test_missing_answer_counts_as_a_false_refusal(self):
        metrics = score_qa([ANSWERABLE], [], SETTINGS, self.page_text)
        self.assertEqual(metrics["status"], "not_run")

    def test_missing_question_within_a_run_counts_as_refused(self):
        metrics = score_qa([ANSWERABLE, UNANSWERABLE],
                           [answer("qa_030", "Not stated.", False, [])],
                           SETTINGS, self.page_text)
        self.assertEqual(metrics["counts"]["missing_answers"], 1)
        self.assertEqual(metrics["refusal"]["false_refusal_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
