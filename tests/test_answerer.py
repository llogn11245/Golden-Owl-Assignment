"""Answerer and `ask` tests: citation provenance, refusals, cache, answer lines."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.support import FakeLLM, make_settings

from resume_intelligence.rag.answerer import Answerer, verify_citations
from resume_intelligence.rag.bm25 import BM25Index
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.indexer import INDEX_FILE, INDEX_VERSION
from resume_intelligence.rag.pipeline import load_questions, run_ask
from resume_intelligence.rag.retriever import Retriever
from resume_intelligence.utils import write_json

CHUNKS = [
    Chunk(chunk_id="cv_a-p01-b000-003", resume_id="cv_a", page=1,
          text="Ann Lee\nDesign Lead at Anthropic\n2019-2024", first_block=0, last_block=3),
    Chunk(chunk_id="cv_b-p01-b000-002", resume_id="cv_b", page=1,
          text="Bo Tran\nPython, SQL, Snowflake", first_block=0, last_block=2),
]


def index_payload(chunks: list[Chunk]) -> dict:
    return {
        "version": INDEX_VERSION,
        "fingerprint": "cafebabe",
        "built_at": "2026-12-31T00:00:00",
        "chunks": [chunk.to_dict() for chunk in chunks],
        "roster": [{"resume_id": "cv_a", "name": "Ann Lee", "email": None},
                   {"resume_id": "cv_b", "name": "Bo Tran", "email": None}],
        "bm25": BM25Index.build(chunks).to_dict(),
    }


class AnswererTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.settings = make_settings(self.root / "out")
        write_json(self.settings.paths.index / INDEX_FILE, index_payload(CHUNKS))

    def answerer(self, answers) -> tuple[Answerer, FakeLLM]:
        client = FakeLLM(answers)
        return Answerer(self.settings, client=client), client

    def test_citation_metadata_comes_from_the_chunk(self):
        answerer, _ = self.answerer([{
            "answerable": True,
            "answer": "Ann Lee is a Design Lead at Anthropic.",
            "citations": ["cv_a-p01-b000-003"],
        }])
        result = answerer.answer("qa_001", "What is Ann Lee's job?")
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.answerable)
        self.assertEqual(result.citations, [{
            "chunk_id": "cv_a-p01-b000-003",
            "resume_id": "cv_a",
            "page": 1,
            "quote": CHUNKS[0].text,
        }])
        self.assertEqual(set(result.to_row()), {"id", "answer", "citations", "answerable"})

    def test_context_budget_records_the_pages_it_dropped(self):
        from dataclasses import replace

        settings = replace(self.settings, rag=replace(
            self.settings.rag, top_pages=2, max_context_chars=40))
        client = FakeLLM([{"answerable": True, "answer": "Ann Lee.",
                           "citations": ["cv_a-p01-b000-003"]}])
        result = Answerer(settings, client=client).answer("qa_001", "Ann Lee Snowflake")
        self.assertEqual(result.retrieved_page_count, 2)
        self.assertEqual(len(result.retrieved_pages), 1)
        self.assertEqual(result.dropped_pages, ["cv_b:p1"])
        self.assertGreater(result.dropped_context, 0)

    def test_invented_chunk_id_is_dropped(self):
        answerer, _ = self.answerer([{
            "answerable": True,
            "answer": "Bo Tran knows Snowflake.",
            "citations": ["cv_b-p09-b999-999", "cv_b-p01-b000-002"],
        }])
        result = answerer.answer("qa_002", "Who knows Snowflake?")
        self.assertEqual(result.dropped_citations, ["cv_b-p09-b999-999"])
        self.assertEqual([citation["resume_id"] for citation in result.citations], ["cv_b"])

    def test_answer_without_a_resolvable_citation_is_flagged(self):
        answerer, _ = self.answerer([{
            "answerable": True,
            "answer": "Someone knows Rust.",
            "citations": ["cv_b-p01-b000-002"],
        }])
        result = answerer.answer("qa_003", "Who knows Rust?")
        self.assertEqual(result.status, "uncited")
        self.assertEqual(result.citations, [])
        self.assertTrue(result.errors)

    def test_refusal_never_carries_a_citation(self):
        answerer, _ = self.answerer([{
            "answerable": False,
            "answer": "The resumes do not state any salary.",
            "citations": ["cv_a-p01-b000-003"],
        }])
        result = answerer.answer("qa_004", "What salary did Ann Lee earn?")
        self.assertFalse(result.answerable)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.to_row()["citations"], [])

    def test_malformed_json_is_retried_with_a_repair_note(self):
        answerer, client = self.answerer([
            "I could not answer that.",
            {"answerable": False, "answer": "Not in the resumes.", "citations": []},
        ])
        result = answerer.answer("qa_005", "Anything?")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(client.calls, 2)
        self.assertIn("not valid JSON", client.prompts[-1])
        self.assertEqual(result.status, "ok")

    def test_unparsable_twice_is_a_failed_question_not_a_crash(self):
        answerer, _ = self.answerer(["nope", "still nope"])
        result = answerer.answer("qa_006", "Anything?")
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.answer, "")

    def test_prompt_carries_roster_and_citable_chunk_ids(self):
        answerer, client = self.answerer([{
            "answerable": False, "answer": "Not in the resumes.", "citations": []}])
        answerer.answer("qa_007", "Who knows Snowflake?")
        prompt = client.prompts[0]
        self.assertIn("cv_a: Ann Lee", prompt)
        self.assertIn("[cv_b-p01-b000-002] resume=cv_b page=1", prompt)
        self.assertIn("Who knows Snowflake?", prompt)

    def test_second_identical_question_is_served_from_the_cache(self):
        answerer, client = self.answerer([{
            "answerable": False, "answer": "Not in the resumes.", "citations": []}])
        first = answerer.answer("qa_008", "Anything?")
        second = answerer.answer("qa_008", "Anything?")
        self.assertEqual(client.calls, 1)
        self.assertTrue(second.cached)
        self.assertEqual(first.to_row(), second.to_row())

    def test_verify_citations_rejects_unknown_ids(self):
        citations, dropped = verify_citations(["nope", "cv_b-p01-b000-002"], CHUNKS)
        self.assertEqual(dropped, ["nope"])
        self.assertEqual(citations[0]["page"], 1)


class AskPipelineTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.settings = make_settings(self.root / "out")
        write_json(self.settings.paths.index / INDEX_FILE, index_payload(CHUNKS))
        self.questions = self.root / "questions.jsonl"
        self.questions.write_text(
            json.dumps({"id": "qa_001", "question": "What is Ann Lee's job?"}) + "\n"
            + json.dumps({"id": "qa_002", "question": "Who knows Snowflake?"}) + "\n",
            encoding="utf-8")

    def test_answers_sidecar_and_manifest_are_written(self):
        client = FakeLLM([
            {"answerable": True, "answer": "Design Lead at Anthropic.",
             "citations": ["cv_a-p01-b000-003"]},
            {"answerable": True, "answer": "Bo Tran.", "citations": ["cv_b-p01-b000-002"]},
        ])
        output = self.root / "answers.jsonl"
        report = run_ask(self.questions, output, self.settings, client=client)

        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["id"] for row in rows], ["qa_001", "qa_002"])
        self.assertEqual(rows[0]["citations"][0]["resume_id"], "cv_a")
        self.assertEqual(report.answered, 2)
        self.assertEqual(report.answerable, 2)

        sidecar = self.root / "answers.retrieval.jsonl"
        self.assertTrue(sidecar.is_file())
        retrieval = [json.loads(line) for line in
                     sidecar.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(retrieval[0]["id"], "qa_001")
        self.assertTrue(retrieval[0]["pages"])
        self.assertEqual(set(retrieval[0]["pages"][0]),
                         {"resume_id", "page", "score", "chunk_ids"})
        self.assertTrue(retrieval[0]["chunks"])
        self.assertGreaterEqual(retrieval[0]["retrieved_pages"], len(retrieval[0]["pages"]))
        self.assertIsInstance(retrieval[0]["dropped_pages"], list)

        manifest = json.loads((self.root / "answers.manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"]["questions"], 2)
        self.assertEqual(manifest["run"]["model"], "fake-model")
        self.assertEqual(manifest["run"]["index_fingerprint"], "cafebabe")
        self.assertEqual(manifest["usage"]["total_tokens"], 300)
        self.assertEqual(manifest["retrieval"]["top_pages"], self.settings.rag.top_pages)
        self.assertEqual(manifest["retrieval"]["index_fingerprint"], "cafebabe")
        self.assertEqual(manifest["retrieval_stats"]["pages_delivered"], 2)

    def test_one_failing_question_keeps_the_others(self):
        class FlakyAnswerer:
            client = FakeLLM([])
            builder = type("Builder", (), {"version": "v1"})()
            retriever = Retriever(index_payload(CHUNKS))

            def answer(self, question_id, question):
                if question_id == "qa_001":
                    raise RuntimeError("boom")
                from resume_intelligence.rag.answerer import AnswerResult

                return AnswerResult(question_id=question_id, question=question,
                                    answer="Bo Tran.", answerable=True)

        output = self.root / "answers.jsonl"
        report = run_ask(self.questions, output, self.settings, answerer=FlakyAnswerer())
        self.assertEqual(report.failed, 1)
        self.assertEqual(report.answered, 1)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0], {"id": "qa_001", "answer": "", "citations": [],
                                   "answerable": False})
        self.assertEqual(rows[1]["answer"], "Bo Tran.")

    def test_bad_questions_file_is_a_configuration_error(self):
        from resume_intelligence.errors import InputError

        self.questions.write_text('{"question": "no id"}\n', encoding="utf-8")
        with self.assertRaises(InputError):
            load_questions(self.questions)
        with self.assertRaises(InputError):
            load_questions(self.root / "missing.jsonl")


if __name__ == "__main__":
    unittest.main()
