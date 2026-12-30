"""Extraction tests with a fake model: parsing, repair, cache, usage accounting."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.support import SYNTHETIC_RESUME, FakeLLM, make_settings

from resume_intelligence.extraction.information_extractor import (
    InformationExtractor,
    empty_resume,
)
from resume_intelligence.extraction.schema_validator import validate
from resume_intelligence.ingestion.layout_reconstructor import build_document, build_page

PAGE_W, PAGE_H = 595.0, 842.0


def _document(settings, text: str = "Jane Doe\njane.doe@example.com"):
    page = build_page(1, PAGE_W, PAGE_H, "pdfium",
                      [(text, (40, 40, 400, 700), None)], settings.layout)
    return build_document("cv_test", "text_pdf", [page])


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.settings = make_settings(Path(self.directory.name))

    def test_valid_answer_is_returned_unchanged(self):
        client = FakeLLM([SYNTHETIC_RESUME])
        extractor = InformationExtractor(self.settings, client=client, refresh=True)
        result = extractor.extract(_document(self.settings))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.resume["name"], "Jane Doe")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.prompt_tokens, 100)
        self.assertEqual(result.output_tokens, 50)
        self.assertEqual(validate(result.resume, self.settings.paths.schema), [])

    def test_non_json_answer_triggers_one_repair(self):
        client = FakeLLM(["I cannot read this document.", SYNTHETIC_RESUME])
        extractor = InformationExtractor(self.settings, client=client, refresh=True)
        result = extractor.extract(_document(self.settings))

        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.status, "repaired")
        self.assertEqual(result.resume["name"], "Jane Doe")
        self.assertEqual(client.calls, 2)

    def test_two_non_json_answers_fail_without_writing_an_invalid_resume(self):
        client = FakeLLM(["nope", "still nope"])
        extractor = InformationExtractor(self.settings, client=client, refresh=True)
        result = extractor.extract(_document(self.settings))

        self.assertEqual(result.status, "failed")
        self.assertTrue(result.errors)
        self.assertEqual(validate(result.resume, self.settings.paths.schema), [],
                         "a failed extraction must still produce a schema-valid object")

    def test_partial_answer_is_normalized(self):
        client = FakeLLM([{"name": "Jane Doe", "skills": "Python, SQL"}])
        extractor = InformationExtractor(self.settings, client=client, refresh=True)
        result = extractor.extract(_document(self.settings))

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.resume["skills"], ["Python", "SQL"])
        self.assertIsNone(result.resume["email"])

    def test_answer_cache_avoids_a_second_call(self):
        first = InformationExtractor(self.settings, client=FakeLLM([SYNTHETIC_RESUME]))
        first.extract(_document(self.settings))

        no_answers = FakeLLM([])          # raises if the model is called
        second = InformationExtractor(self.settings, client=no_answers)
        result = second.extract(_document(self.settings))

        self.assertEqual(no_answers.calls, 0)
        self.assertTrue(result.cached)
        self.assertEqual(result.resume["name"], "Jane Doe")

    def test_cache_is_keyed_by_prompt_version(self):
        first = InformationExtractor(self.settings, client=FakeLLM([SYNTHETIC_RESUME]))
        first.extract(_document(self.settings))

        other = InformationExtractor(self.settings, client=FakeLLM([SYNTHETIC_RESUME]))
        other.builder.version = "other-version"
        other.cache.prompt_version = "other-version"
        result = other.extract(_document(self.settings))

        self.assertFalse(result.cached)
        self.assertEqual(other.client.calls, 1)

    def test_cache_is_keyed_by_the_document_text(self):
        first = InformationExtractor(self.settings, client=FakeLLM([SYNTHETIC_RESUME]))
        first.extract(_document(self.settings, "Jane Doe\njane.doe@example.com"))

        # Same resume id, new OCR text: the old answer must not be reused.
        other = InformationExtractor(self.settings, client=FakeLLM([SYNTHETIC_RESUME]))
        result = other.extract(_document(self.settings, "Jane Doe\njane.doe@example.org"))

        self.assertFalse(result.cached)
        self.assertEqual(other.client.calls, 1)

    def test_empty_resume_is_schema_valid(self):
        resume = empty_resume(self.settings)
        self.assertEqual(validate(resume, self.settings.paths.schema), [])
        self.assertEqual(resume["skills"], [])
        self.assertIsNone(resume["name"])


if __name__ == "__main__":
    unittest.main()
