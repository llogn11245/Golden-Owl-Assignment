"""End-to-end tests through the pipeline: input folder -> JSON -> metrics.

The model is faked, so these tests never touch the network and never cost money;
they check the wiring around it (files, manifest, schema validity, evaluation).
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.support import (
    SYNTHETIC_RESUME,
    FakeLLM,
    copy_text_pdf,
    find_source,
    make_settings,
)

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.evaluation import evaluator
from resume_intelligence.extraction.schema_validator import validate
from resume_intelligence.pipeline import run_extract


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        if find_source("text_pdf") is None:
            self.skipTest("dataset/resumes with a text PDF is required")
        copy_text_pdf(self.root / "input", "cv_test")
        self.settings = make_settings(self.root / "out")

    def test_extract_writes_json_intermediate_and_manifest(self):
        report = run_extract(self.root / "input", self.settings,
                             client=FakeLLM([SYNTHETIC_RESUME], cost_per_call=0.0025),
                             refresh=True)

        self.assertEqual(report.counts, {"ok": 1, "repaired": 0, "failed": 0})
        self.assertEqual(report.model, "fake-model")
        self.assertGreater(report.tokens["prompt"], 0)
        self.assertGreater(report.wall_seconds, 0)

        extracted = self.settings.paths.extracted / "cv_test.json"
        self.assertTrue(extracted.is_file())
        payload = json.loads(extracted.read_text())
        self.assertEqual(payload["name"], "Jane Doe")
        self.assertEqual(validate(payload, self.settings.paths.schema), [])

        manifest = self.settings.paths.extracted / "_manifest.json"
        self.assertTrue(manifest.is_file())
        run_info = json.loads(manifest.read_text())["run"]
        self.assertAlmostEqual(run_info["cost_usd"], 0.0025, places=6)
        self.assertIn("per 1M tokens", run_info["cost_basis"])
        self.assertEqual(run_info["responses"]["ok"], 1)
        self.assertEqual(run_info["model"], "fake-model")
        self.assertEqual(run_info["tokens"]["prompt"], 100)
        self.assertEqual(run_info["tokens"]["cache_hit"], 10)

        self.assertTrue((self.settings.paths.intermediate / "cv_test.pages.json").is_file())
        self.assertTrue((self.settings.paths.intermediate / "cv_test.txt").is_file())

    def test_pages_are_cached_between_runs(self):
        run_extract(self.root / "input", self.settings,
                    client=FakeLLM([SYNTHETIC_RESUME]), refresh=False)
        report = run_extract(self.root / "input", self.settings,
                             client=FakeLLM([SYNTHETIC_RESUME]), refresh=False)
        self.assertTrue(report.resumes["cv_test"].cached_answer)
        self.assertEqual(report.resumes["cv_test"].attempts, 1)

    def test_failed_extraction_still_writes_a_valid_file(self):
        report = run_extract(self.root / "input", self.settings,
                             client=FakeLLM(["not json", "still not json"]), refresh=True)

        self.assertEqual(report.counts["failed"], 1)
        payload = json.loads((self.settings.paths.extracted / "cv_test.json").read_text())
        self.assertEqual(validate(payload, self.settings.paths.schema), [])
        self.assertIsNone(payload["name"])

    def test_only_and_limit_select_resumes(self):
        copy_text_pdf(self.root / "input", "cv_other")
        report = run_extract(self.root / "input", self.settings,
                             client=FakeLLM([SYNTHETIC_RESUME]), refresh=True,
                             only={"cv_test"})
        self.assertEqual(list(report.resumes), ["cv_test"])

        report = run_extract(self.root / "input", self.settings,
                             client=FakeLLM([SYNTHETIC_RESUME]), refresh=True,
                             limit=1)
        self.assertEqual(len(report.resumes), 1)

    def test_predictions_are_scored_against_labels(self):
        run_extract(self.root / "input", self.settings,
                    client=FakeLLM([SYNTHETIC_RESUME]), refresh=True)
        gold = {"cv_test": SYNTHETIC_RESUME}
        predictions = evaluator.load_predictions(self.settings.paths.extracted)
        metrics = evaluator.evaluate(
            gold, predictions,
            input_types=evaluator.load_input_types(self.settings.paths.extracted),
            settings=self.settings.evaluation,
        )
        self.assertEqual(metrics["meta"]["scored_resumes"], 1)
        self.assertEqual(metrics["overall"]["micro"]["f1"], 1.0)
        self.assertEqual(metrics["by_input_type"]["text_pdf"]["resumes"], 1)

    def test_missing_prediction_counts_as_an_empty_resume(self):
        gold = {"cv_test": SYNTHETIC_RESUME}
        metrics = evaluator.evaluate(gold, {}, settings=self.settings.evaluation)
        self.assertEqual(metrics["meta"]["missing_predictions"], ["cv_test"])
        self.assertEqual(metrics["overall"]["micro"]["tp"], 0)
        self.assertEqual(metrics["overall"]["micro"]["recall"], 0.0)


class SummaryTest(unittest.TestCase):
    def test_missing_predictions_lower_recall(self):
        gold = {"a": SYNTHETIC_RESUME, "b": SYNTHETIC_RESUME}
        metrics = evaluator.evaluate(gold, {"a": SYNTHETIC_RESUME},
                                     settings=EvaluationSettings())
        micro = metrics["overall"]["micro"]
        self.assertEqual(micro["precision"], 1.0)
        self.assertAlmostEqual(micro["recall"], 0.5, places=4)
        self.assertEqual(metrics["meta"]["missing_predictions"], ["b"])

        table = evaluator.summary_table(metrics)
        self.assertIn("micro P/R/F1", table)
        self.assertIn("0.5000", table)

    def test_metrics_are_written_as_json(self):
        metrics = evaluator.evaluate({"a": SYNTHETIC_RESUME}, {"a": SYNTHETIC_RESUME},
                                     settings=EvaluationSettings())
        with tempfile.TemporaryDirectory() as directory:
            path = evaluator.write_metrics(metrics, Path(directory) / "metrics.json")
            payload = json.loads(path.read_text())
        self.assertEqual(payload["overall"]["micro"]["f1"], 1.0)
        self.assertIn("per_resume", payload)


class ImportGraphTest(unittest.TestCase):
    def test_rag_never_imports_the_evaluation_package(self):
        """The answer path must not be able to see the labels, even transitively."""
        import os
        import subprocess
        import sys

        repo = Path(__file__).resolve().parents[1]
        program = (
            "import sys\n"
            "import resume_intelligence.rag.answerer\n"
            "import resume_intelligence.rag.indexer\n"
            "import resume_intelligence.rag.pipeline\n"
            "loaded = sorted(name for name in sys.modules\n"
            "                if name.startswith('resume_intelligence.evaluation'))\n"
            "print('|'.join(loaded))\n"
            "raise SystemExit(1 if loaded else 0)\n"
        )
        environment = {**os.environ, "PYTHONPATH": str(repo / "src")}
        result = subprocess.run([sys.executable, "-c", program], cwd=repo,
                                capture_output=True, text=True, env=environment)
        self.assertEqual(result.returncode, 0,
                         f"rag imported evaluation: {result.stdout}{result.stderr}")


if __name__ == "__main__":
    unittest.main()
