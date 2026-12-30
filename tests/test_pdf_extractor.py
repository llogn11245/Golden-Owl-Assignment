"""PDFium reader tests: text layer, geometry and rasterisation."""
from __future__ import annotations

import unittest

from tests.support import find_source

from resume_intelligence.config import load_settings
from resume_intelligence.ingestion import pdf_extractor
from resume_intelligence.ingestion.pdf_extractor import (
    SOURCE_PDFIUM,
    extract_lines,
    page_count,
    page_size,
    render_page,
    text_layer_chars,
)


class TextLayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings()
        cls.source = find_source("text_pdf")

    def setUp(self):
        if self.source is None:
            self.skipTest("dataset/resumes with a text PDF is required")
        self.path = self.source.primary

    def test_page_count_and_size(self):
        self.assertGreaterEqual(page_count(self.path), 1)
        width, height = page_size(self.path)
        self.assertGreater(width, 100)
        self.assertGreater(height, 100)

    def test_text_layer_is_detected(self):
        self.assertGreaterEqual(
            text_layer_chars(self.path), self.settings.ocr.min_text_chars,
            "a digital PDF must be classified as text, not sent to OCR",
        )

    def test_lines_have_text_and_boxes_inside_the_page(self):
        lines, width, height = extract_lines(self.path, 0)
        self.assertGreater(len(lines), 5)
        joined = " ".join(line.text for line in lines)
        self.assertGreater(len(joined), 100)

        for line in lines:
            x0, y0, x1, y1 = line.bbox
            self.assertLess(x0, x1, f"collapsed box: {line.bbox}")
            self.assertLess(y0, y1, f"collapsed box: {line.bbox}")
            self.assertGreaterEqual(x0, -1.0)
            self.assertGreaterEqual(y0, -1.0)
            self.assertLessEqual(x1, width + 1.0)
            self.assertLessEqual(y1, height + 1.0)

    def test_boxes_are_top_down(self):
        """PDFium's origin is bottom-left; the header must be near y=0."""
        lines, _, height = extract_lines(self.path, 0)
        first = min(lines, key=lambda line: line.bbox[1])
        self.assertLess(first.bbox[1], height * 0.35,
                        "the first line should be in the top third of the page")

    def test_render_matches_the_requested_dpi(self):
        width, _ = page_size(self.path)
        image = render_page(self.path, 0, 100)
        expected = width * 100 / 72.0
        self.assertLessEqual(abs(image.width - expected), 3,
                             "render(scale=dpi/72) should scale the page width")
        self.assertEqual(image.mode, "RGB")


class ScannedDocumentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings()
        cls.source = find_source("scanned_pdf")

    def setUp(self):
        if self.source is None:
            self.skipTest("dataset/resumes with a scanned PDF is required")

    def test_scanned_pdf_has_no_usable_text_layer(self):
        self.assertLess(
            text_layer_chars(self.source.primary), self.settings.ocr.min_text_chars,
            "a scanned PDF must be routed to OCR",
        )

    def test_scanned_pdf_renders_a_full_page(self):
        image = render_page(self.source.primary, 0, self.settings.ocr.dpi)
        self.assertGreater(image.width, 1000)
        self.assertGreater(image.height, 1000)


if __name__ == "__main__":
    unittest.main()
