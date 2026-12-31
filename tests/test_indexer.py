"""Index build tests: files written, roster from extracted JSON, cache and fingerprint."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests.support import copy_text_pdf, find_source, make_settings

from resume_intelligence.rag.indexer import INDEX_FILE, run_index


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        if find_source("text_pdf") is None:
            self.skipTest("dataset/resumes with a text PDF is required")
        self.input = self.root / "input"
        copy_text_pdf(self.input, "cv_test")
        self.settings = make_settings(self.root / "out")

    def _write_extraction(self, resume_id: str = "cv_test", name: str = "Jane Doe") -> None:
        self.settings.paths.extracted.mkdir(parents=True, exist_ok=True)
        (self.settings.paths.extracted / f"{resume_id}.json").write_text(
            json.dumps({"name": name, "email": "jane@example.com"}), encoding="utf-8")

    def test_index_is_written_with_chunks_and_manifest(self):
        report = run_index(self.input, self.settings)

        index_path = self.settings.paths.index / INDEX_FILE
        self.assertTrue(index_path.is_file())
        self.assertTrue((self.settings.paths.index / "_manifest.json").is_file())
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["version"], 2)
        self.assertEqual(len(payload["chunks"]), report.chunks)
        self.assertGreater(report.chunks, 0)
        self.assertEqual(report.resumes, 1)
        self.assertEqual(report.pages, 1)
        self.assertEqual(report.failures, [])
        self.assertTrue(all(chunk["kind"] == "page_text" for chunk in payload["chunks"]))
        manifest = json.loads(
            (self.settings.paths.index / "_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["chunks"], report.chunks)
        self.assertEqual(manifest["run"]["cost_usd"], 0.0)

    def test_roster_comes_from_extracted_json(self):
        self._write_extraction()
        report = run_index(self.input, self.settings)
        self.assertEqual(report.roster_entries, 1)
        payload = json.loads(
            (self.settings.paths.index / INDEX_FILE).read_text(encoding="utf-8"))
        self.assertEqual(payload["roster"],
                         [{"resume_id": "cv_test", "name": "Jane Doe",
                           "email": "jane@example.com"}])

    def test_raw_cv_is_indexed_even_without_extracted_json(self):
        self.assertFalse(self.settings.paths.extracted.is_dir())
        report = run_index(self.input, self.settings)
        self.assertEqual(report.roster_entries, 0)
        self.assertGreater(report.chunks, 0)

    def test_second_run_reuses_the_index_until_the_corpus_changes(self):
        first = run_index(self.input, self.settings)
        second = run_index(self.input, self.settings)
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)
        self.assertEqual(first.fingerprint, second.fingerprint)

        pdf = next(self.input.glob("*/*.pdf"))
        os.utime(pdf, (pdf.stat().st_atime + 10, pdf.stat().st_mtime + 10))
        third = run_index(self.input, self.settings)
        self.assertFalse(third.cached)

    def test_refresh_forces_a_rebuild(self):
        run_index(self.input, self.settings)
        refreshed = run_index(self.input, self.settings, refresh=True)
        self.assertFalse(refreshed.cached)

    def test_unreadable_document_is_skipped_without_aborting(self):
        broken = self.input / "cv_broken"
        broken.mkdir()
        (broken / "resume.pdf").write_bytes(b"not a pdf")
        report = run_index(self.input, self.settings)
        self.assertEqual(len(report.failures), 1)
        self.assertIn("cv_broken", report.failures[0])
        self.assertGreater(report.chunks, 0)


if __name__ == "__main__":
    unittest.main()
