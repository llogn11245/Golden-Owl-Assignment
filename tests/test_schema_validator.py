"""Schema validator tests: normalization to the shape and real JSON Schema errors."""
from __future__ import annotations

import unittest

from tests.support import REPO_ROOT, SYNTHETIC_RESUME

from resume_intelligence.extraction.schema_validator import (
    load_schema,
    normalize,
    validate,
    validate_and_normalize,
)

SCHEMA_PATH = REPO_ROOT / "resume.schema.json"


class NormalizeTest(unittest.TestCase):
    def setUp(self):
        self.schema = load_schema(str(SCHEMA_PATH))

    def test_empty_payload_becomes_null_scalars_and_empty_lists(self):
        normalized = normalize({}, self.schema)
        self.assertEqual(normalized["name"], None)
        self.assertEqual(normalized["education"], [])
        self.assertEqual(normalized["skills"], [])
        self.assertEqual(set(normalized), set(self.schema["properties"]))

    def test_unknown_keys_are_dropped(self):
        normalized = normalize({"name": "Jane", "salary": "100k"}, self.schema)
        self.assertNotIn("salary", normalized)

    def test_whitespace_is_collapsed(self):
        normalized = normalize({"name": "  Jane \n  Doe "}, self.schema)
        self.assertEqual(normalized["name"], "Jane Doe")

    def test_empty_strings_become_null(self):
        normalized = normalize({"name": "   ", "location": ""}, self.schema)
        self.assertIsNone(normalized["name"])
        self.assertIsNone(normalized["location"])

    def test_skills_accept_a_comma_separated_string(self):
        normalized = normalize({"skills": "Python, SQL;  Go"}, self.schema)
        self.assertEqual(normalized["skills"], ["Python", "SQL", "Go"])

    def test_skills_are_deduplicated_case_insensitively(self):
        normalized = normalize({"skills": ["Python", "python", "Go"]}, self.schema)
        self.assertEqual(normalized["skills"], ["Python", "Go"])

    def test_object_list_accepts_a_single_object(self):
        normalized = normalize({"experience": {"company": "Acme"}}, self.schema)
        self.assertEqual(len(normalized["experience"]), 1)
        self.assertEqual(normalized["experience"][0]["company"], "Acme")
        self.assertIsNone(normalized["experience"][0]["job_title"])

    def test_all_null_records_are_dropped(self):
        normalized = normalize({"projects": [{}, {"name": "Chat"}]}, self.schema)
        self.assertEqual(len(normalized["projects"]), 1)
        self.assertEqual(normalized["projects"][0]["name"], "Chat")

    def test_numbers_become_strings(self):
        payload = {"education": [{"university": "MIT", "gpa": 3.8}]}
        normalized = normalize(payload, self.schema)
        self.assertEqual(normalized["education"][0]["gpa"], "3.8")


class ValidateTest(unittest.TestCase):
    def test_valid_resume_has_no_errors(self):
        self.assertEqual(validate(SYNTHETIC_RESUME, SCHEMA_PATH), [])

    def test_empty_normalized_resume_is_valid(self):
        normalized = normalize({}, load_schema(str(SCHEMA_PATH)))
        self.assertEqual(validate(normalized, SCHEMA_PATH), [])

    def test_missing_key_is_reported_with_its_path(self):
        broken = {key: value for key, value in SYNTHETIC_RESUME.items() if key != "name"}
        errors = validate(broken, SCHEMA_PATH)
        self.assertTrue(errors)
        self.assertIn("name", " ".join(errors))

    def test_wrong_type_is_reported(self):
        broken = dict(SYNTHETIC_RESUME, name=42)
        errors = validate(broken, SCHEMA_PATH)
        self.assertTrue(errors)
        self.assertIn("name", errors[0])

    def test_extra_key_is_reported(self):
        broken = dict(SYNTHETIC_RESUME, salary="100k")
        errors = validate(broken, SCHEMA_PATH)
        self.assertTrue(any("salary" in error or "additional" in error for error in errors))

    def test_nested_error_points_at_the_record(self):
        broken = dict(SYNTHETIC_RESUME)
        broken["experience"] = [{"company": "Acme", "job_title": "Dev",
                                 "start_date": "2021", "end_date": "Present",
                                 "salary": "100k"}]
        errors = validate(broken, SCHEMA_PATH)
        self.assertTrue(errors)
        self.assertIn("experience", errors[0])

    def test_validate_and_normalize_returns_both(self):
        normalized, errors = validate_and_normalize({"name": " Jane "}, SCHEMA_PATH)
        self.assertEqual(normalized["name"], "Jane")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
