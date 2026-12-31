"""Chunker tests: window/overlap geometry, provenance ids, page boundaries."""
from __future__ import annotations

import unittest

from resume_intelligence.config import LayoutSettings, RAGSettings
from resume_intelligence.ingestion.layout_reconstructor import (
    build_document,
    build_page,
)
from resume_intelligence.rag.chunker import Chunk, chunk_document

WIDTH, HEIGHT = 600.0, 850.0
LAYOUT = LayoutSettings()


def page(number: int, texts: list[str]):
    lines = [(text, (40, 40 + 20 * index, 400, 55 + 20 * index), None)
             for index, text in enumerate(texts)]
    return build_page(number, WIDTH, HEIGHT, "pdfium", lines, LAYOUT)


def document(pages: list):
    return build_document("cv_test", "text_pdf", pages)


class ChunkerTest(unittest.TestCase):
    def test_single_page_fits_one_chunk(self):
        doc = document([page(1, ["Ann Lee", "ann@example.com", "SKILLS", "Python, Go"])])
        chunks = chunk_document(doc, RAGSettings(window_blocks=6, overlap_blocks=1))
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.resume_id, "cv_test")
        self.assertEqual(chunk.page, 1)
        self.assertTrue(chunk.citable)
        self.assertEqual(chunk.text, "Ann Lee\nann@example.com\nSKILLS\nPython, Go")
        self.assertEqual(chunk.chunk_id, "cv_test-p01-b000-003")

    def test_identity_line_is_searchable_but_never_quoted(self):
        doc = document([page(1, ["Ann Lee", "ann@example.com", "Design Lead", "Anthropic"])])
        chunk = chunk_document(doc, RAGSettings(window_blocks=2, overlap_blocks=0))[1]
        self.assertEqual(chunk.header, "Ann Lee")
        self.assertNotIn("Ann Lee", chunk.text)          # the quote stays contiguous
        self.assertTrue(chunk.search_text.startswith("Ann Lee\n"))

    def test_window_and_overlap(self):
        doc = document([page(1, [f"line {index}" for index in range(10)])])
        chunks = chunk_document(doc, RAGSettings(window_blocks=4, overlap_blocks=1))
        self.assertEqual([(chunk.first_block, chunk.last_block) for chunk in chunks],
                         [(0, 3), (3, 6), (6, 9)])
        self.assertTrue(chunks[0].text.endswith("line 3"))
        self.assertTrue(chunks[1].text.startswith("line 3"))

    def test_pages_are_not_mixed_and_page_numbers_survive(self):
        doc = document([page(1, ["one", "two"]), page(2, ["three", "four"])])
        chunks = chunk_document(doc, RAGSettings(window_blocks=6, overlap_blocks=1))
        self.assertEqual([chunk.page for chunk in chunks], [1, 2])
        self.assertEqual([chunk.text for chunk in chunks], ["one\ntwo", "three\nfour"])
        self.assertNotEqual(chunks[0].chunk_id, chunks[1].chunk_id)

    def test_empty_page_produces_no_chunk(self):
        doc = document([build_page(1, WIDTH, HEIGHT, "pdfium", [], LAYOUT),
                        page(2, ["text"])])
        self.assertEqual([chunk.page for chunk in chunk_document(doc, RAGSettings())], [2])

    def test_chunk_round_trips_through_dict(self):
        chunk = Chunk(chunk_id="cv_test-p01-b000-001", resume_id="cv_test", page=1,
                      text="a\nb", first_block=0, last_block=1)
        self.assertEqual(Chunk.from_dict(chunk.to_dict()), chunk)


if __name__ == "__main__":
    unittest.main()
