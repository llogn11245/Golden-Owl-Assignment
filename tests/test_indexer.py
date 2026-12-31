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


class DenseIndexBuildTest(unittest.TestCase):
    """Dense index: built beside the BM25 one, reused, and rebuilt when stale."""

    def setUp(self):
        from dataclasses import replace

        from tests.support import find_source

        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        if find_source("text_pdf") is None:
            self.skipTest("dataset/resumes with a text PDF is required")
        self.input = self.root / "input"
        copy_text_pdf(self.input, "cv_test")
        base = make_settings(self.root / "out")
        embedding = replace(base.rag.embedding, model="stub-model", revision="rev1", dim=8)
        self.settings = replace(base, rag=replace(base.rag, retrieval="dense",
                                                  embedding=embedding))

    def embedder(self, model: str = "stub-model", revision: str = "rev1", dim: int = 8):
        """Duck-typed stand-in for `EmbeddingModel`: no download, exact rows."""
        import numpy as np

        class Stub:
            def __init__(self):
                self.settings = type("S", (), {"model": model, "revision": revision})()
                self.dim = dim
                self.calls = 0

            def encode_chunks(self, chunks):
                self.calls += 1
                rows = []
                for index, _ in enumerate(chunks):
                    row = np.zeros(dim, dtype=np.float32)
                    row[index % dim] = 1.0
                    rows.append(row)
                return np.asarray(rows, dtype=np.float32)

            def describe(self):
                return {"model": model, "revision": revision, "dim": dim,
                        "pooling": "cls", "normalized": True, "max_tokens": 512}

        return Stub()

    def test_dense_index_is_written_and_reused(self):
        from resume_intelligence.rag.dense import DENSE_FILE, DenseIndex

        stub = self.embedder()
        first = run_index(self.input, self.settings, embedder=stub)
        path = self.settings.paths.index / DENSE_FILE
        self.assertTrue(path.is_file())
        self.assertFalse(first.embedding["reused"])
        self.assertEqual(first.embedding["model"], "stub-model")
        self.assertEqual(stub.calls, 1)

        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["chunk_ids"]), first.chunks)
        self.assertEqual(payload["dim"], 8)

        second = run_index(self.input, self.settings, embedder=stub)
        self.assertTrue(second.embedding["reused"])
        self.assertEqual(stub.calls, 1)

        manifest = json.loads(
            (self.settings.paths.index / "_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["run"]["retrieval"], "dense")
        self.assertEqual(manifest["run"]["embedding"]["model"], "stub-model")

        reloaded = DenseIndex.from_dict(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(len(reloaded.chunk_ids), first.chunks)

    def test_changed_model_identity_rebuilds_the_vectors(self):
        from dataclasses import replace

        run_index(self.input, self.settings, embedder=self.embedder())
        other = self.embedder(model="other-model", revision="rev9")
        embedding = replace(self.settings.rag.embedding, model="other-model", revision="rev9")
        settings = replace(self.settings, rag=replace(self.settings.rag, embedding=embedding))
        report = run_index(self.input, settings, embedder=other)
        self.assertFalse(report.embedding["reused"])
        self.assertEqual(report.embedding["model"], "other-model")
        self.assertEqual(other.calls, 1)

    def test_refresh_rebuilds_even_when_the_model_is_unchanged(self):
        run_index(self.input, self.settings, embedder=self.embedder())
        stub = self.embedder()
        report = run_index(self.input, self.settings, embedder=stub, refresh=True)
        self.assertFalse(report.embedding["reused"])
        self.assertEqual(stub.calls, 1)


if __name__ == "__main__":
    unittest.main()
