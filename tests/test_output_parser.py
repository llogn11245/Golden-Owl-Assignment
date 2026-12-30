"""Output parser tests: every realistic shape of a model answer."""
from __future__ import annotations

import unittest

from resume_intelligence.errors import ExtractionError
from resume_intelligence.extraction.output_parser import parse_json_object, parse_or_raise


class ParserTest(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(parse_json_object('{"name": "Jane"}'), {"name": "Jane"})

    def test_fenced_json(self):
        text = '```json\n{"name": "Jane", "skills": ["Go"]}\n```'
        self.assertEqual(parse_json_object(text), {"name": "Jane", "skills": ["Go"]})

    def test_fence_without_language(self):
        self.assertEqual(parse_json_object('```\n{"name": "Jane"}\n```'), {"name": "Jane"})

    def test_prose_around_the_object(self):
        text = 'Here is the extraction:\n{"name": "Jane"}\nLet me know if you need more.'
        self.assertEqual(parse_json_object(text), {"name": "Jane"})

    def test_trailing_comma_is_repaired(self):
        self.assertEqual(parse_json_object('{"name": "Jane", "skills": ["Go",],}'),
                         {"name": "Jane", "skills": ["Go"]})

    def test_non_object_json_is_rejected(self):
        self.assertIsNone(parse_json_object('["Jane", "Doe"]'))

    def test_empty_answer_is_rejected(self):
        self.assertIsNone(parse_json_object(""))
        self.assertIsNone(parse_json_object("   \n "))

    def test_plain_text_answer_is_rejected(self):
        self.assertIsNone(parse_json_object("I could not read this resume."))

    def test_parse_or_raise_raises_extraction_error(self):
        with self.assertRaises(ExtractionError):
            parse_or_raise("no json here")

    def test_parse_or_raise_returns_the_object(self):
        self.assertEqual(parse_or_raise('{"name": "Jane"}'), {"name": "Jane"})


if __name__ == "__main__":
    unittest.main()
