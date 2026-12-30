"""Metric tests: comparisons, Hungarian matching and tp/fp/fn accounting."""
from __future__ import annotations

import unittest

from tests.support import SYNTHETIC_RESUME

from resume_intelligence.evaluation.ie_metrics import (
    aggregate,
    date_similarity,
    field_similarity,
    score_resume,
)
from resume_intelligence.evaluation.object_matching import (
    best_assignment,
    hungarian,
    normalize_text,
    similarity,
)


class StringTest(unittest.TestCase):
    def test_normalisation_is_accent_and_case_insensitive(self):
        self.assertEqual(normalize_text("  José  Núñez "), "jose nunez")

    def test_identical_strings_score_one(self):
        self.assertEqual(similarity("Monica Herrera", "monica herrera"), 1.0)

    def test_reordered_tokens_score_one(self):
        self.assertEqual(similarity("Herrera, Monica", "Monica Herrera"), 1.0)

    def test_different_strings_score_low(self):
        self.assertLess(similarity("Python", "Figma"), 0.4)

    def test_none_scores_zero(self):
        self.assertEqual(similarity(None, "Python"), 0.0)


class FieldTest(unittest.TestCase):
    def test_email_needs_an_exact_match(self):
        self.assertEqual(field_similarity("email", "a@b.com", "a@b.com"), 1.0)
        self.assertEqual(field_similarity("email", "a@b.com", "a@b.co"), 0.0)

    def test_phone_ignores_formatting_and_extension(self):
        self.assertEqual(
            field_similarity("phone", "(337)894-0265x42351", "(337) 894-0265"), 1.0)

    def test_date_year_only_matches_a_full_date(self):
        self.assertEqual(date_similarity("2024", "Mar 2024"), 1.0)
        self.assertEqual(date_similarity("2026-03", "03/2026"), 1.0)

    def test_different_months_do_not_match(self):
        self.assertEqual(date_similarity("2024-03", "2024-05"), 0.0)
        self.assertEqual(date_similarity("2023-03", "2024-03"), 0.0)

    def test_present_is_a_value(self):
        self.assertEqual(date_similarity("Present", "current"), 1.0)
        self.assertEqual(date_similarity("Present", "2024-03"), 0.0)

    def test_degree_prefix_is_lenient_only_outside_strict(self):
        label = "M.S.N., Nursing Leadership"
        prediction = "M.S.N."
        self.assertEqual(field_similarity("degree", label, prediction), 1.0)
        self.assertLess(field_similarity("degree", label, prediction, strict=True), 1.0)

    def test_unrelated_degrees_do_not_match(self):
        self.assertLess(field_similarity("degree", "B.Sc. Physics", "MBA"), 0.9)


class AssignmentTest(unittest.TestCase):
    def test_hungarian_finds_the_minimum_cost_assignment(self):
        cost = [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]]
        assignment = hungarian(cost)
        self.assertEqual(len(assignment), 3)
        self.assertEqual(len(set(assignment)), 3)
        total = sum(cost[row][column] for row, column in enumerate(assignment))
        self.assertAlmostEqual(total, 5.0)

    def test_assignment_maximises_similarity_and_drops_weak_pairs(self):
        scores = [[0.95, 0.10], [0.20, 0.90]]
        pairs = best_assignment(scores, threshold=0.5)
        self.assertEqual({(row, column) for row, column, _ in pairs}, {(0, 0), (1, 1)})

    def test_weak_pairs_are_not_forced(self):
        scores = [[0.30, 0.20]]
        self.assertEqual(best_assignment(scores, threshold=0.5), [])

    def test_more_predictions_than_labels(self):
        scores = [[0.9], [0.1], [0.8]]
        pairs = best_assignment(scores, threshold=0.5)
        self.assertEqual([(row, column) for row, column, _ in pairs], [(0, 0)])


class ScoreTest(unittest.TestCase):
    def test_identical_resume_has_no_errors(self):
        score = score_resume(SYNTHETIC_RESUME, SYNTHETIC_RESUME)
        for name, counter in score.fields.items():
            self.assertEqual((counter.fp, counter.fn), (0, 0), name)
        self.assertGreater(sum(counter.tp for counter in score.fields.values()), 0)

    def test_order_of_records_does_not_matter(self):
        gold = dict(SYNTHETIC_RESUME)
        gold["skills"] = list(reversed(gold["skills"]))
        gold["experience"] = list(reversed(gold["experience"]))
        score = score_resume(gold, SYNTHETIC_RESUME)
        micro = aggregate([score])["micro"]
        self.assertEqual((micro["fp"], micro["fn"]), (0, 0))

    def test_missing_skills_are_false_negatives(self):
        prediction = dict(SYNTHETIC_RESUME, skills=["Python"])
        score = score_resume(prediction, SYNTHETIC_RESUME)
        skills = score.fields["skills"]
        self.assertEqual(skills.tp, 1)
        self.assertEqual(skills.fn, 2)
        self.assertEqual(skills.fp, 0)

    def test_extra_skill_is_a_false_positive_and_ground_truth_null_is_not_a_positive(self):
        prediction = dict(SYNTHETIC_RESUME, skills=SYNTHETIC_RESUME["skills"] + ["Rust"])
        score = score_resume(prediction, SYNTHETIC_RESUME)
        self.assertEqual(score.fields["skills"].fp, 1)

        gold = dict(SYNTHETIC_RESUME, projects=[])
        prediction = dict(SYNTHETIC_RESUME)
        score = score_resume(prediction, gold)
        self.assertEqual(score.fields["projects.name"].fp, 1)
        self.assertEqual(score.fields["projects.description"].fp, 1)
        self.assertEqual(score.fields["projects.name"].support, 0)

    def test_missing_scalar_is_a_false_negative(self):
        prediction = dict(SYNTHETIC_RESUME, email=None)
        score = score_resume(prediction, SYNTHETIC_RESUME)
        self.assertEqual(score.fields["email"].fn, 1)
        self.assertEqual(score.fields["email"].tp, 0)

    def test_wrong_scalar_counts_once_as_fp_and_once_as_fn(self):
        prediction = dict(SYNTHETIC_RESUME, location="Paris, France")
        score = score_resume(prediction, SYNTHETIC_RESUME)
        self.assertEqual((score.fields["location"].fp, score.fields["location"].fn), (1, 1))

    def test_unmatched_ground_truth_records_are_false_negatives_per_field(self):
        gold = dict(SYNTHETIC_RESUME)
        gold["experience"] = SYNTHETIC_RESUME["experience"] + [
            {"company": "Other Corp", "job_title": "Data Engineer",
             "start_date": "2018-01", "end_date": "2020-12"},
        ]
        score = score_resume(SYNTHETIC_RESUME, gold)
        experience = score.fields["experience.company"]
        self.assertEqual(experience.tp, 1)
        self.assertEqual(experience.fn, 1)
        self.assertEqual(score.objects["experience[]"].fn, 1)

    def test_empty_prediction_scores_zero_recall(self):
        nothing = {"name": None, "email": None, "phone": None, "location": None,
                   "education": [], "experience": [], "skills": [], "projects": [],
                   "certifications": []}
        micro = aggregate([score_resume(nothing, SYNTHETIC_RESUME)])["micro"]
        self.assertEqual(micro["tp"], 0)
        self.assertEqual(micro["recall"], 0.0)
        self.assertGreater(micro["fn"], 0)


class AggregateTest(unittest.TestCase):
    def test_micro_and_macro_aggregate_two_resumes(self):
        perfect = score_resume(SYNTHETIC_RESUME, SYNTHETIC_RESUME)
        broken = score_resume(dict(SYNTHETIC_RESUME, name=None, skills=[]),
                              SYNTHETIC_RESUME)
        result = aggregate([perfect, broken])
        self.assertEqual(result["resumes"], 2)
        self.assertLess(result["micro"]["f1"], 1.0)
        self.assertLess(result["macro_f1"], 1.0)
        self.assertIn("education.university", result["fields"])
        self.assertIn("experience[]", result["objects"])

    def test_precision_is_not_inflated_by_true_negatives(self):
        perfect = score_resume(SYNTHETIC_RESUME, SYNTHETIC_RESUME)
        empty_gold = {key: ([] if isinstance(value, list) else None)
                      for key, value in SYNTHETIC_RESUME.items()}
        silent = score_resume(empty_gold, empty_gold)
        result = aggregate([perfect, silent])
        self.assertEqual(result["micro"]["fp"], 0)
        self.assertEqual(result["micro"]["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
