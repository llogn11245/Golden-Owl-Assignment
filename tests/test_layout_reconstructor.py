"""Layout tests: reading order, column detection and the date-column guard."""
from __future__ import annotations

import unittest

from resume_intelligence.config import LayoutSettings
from resume_intelligence.ingestion.layout_reconstructor import (
    TextBlock,
    build_document,
    build_page,
)

PAGE_W, PAGE_H = 600.0, 850.0
SETTINGS = LayoutSettings()  # gutter 3% of width, 25% of lines per side


def line(text: str, x0: float, y0: float, x1: float, y1: float,
         confidence: float | None = None):
    return (text, (x0, y0, x1, y1), confidence)


def texts(page) -> list[str]:
    return [block.text for block in page.blocks]


class SingleColumnTest(unittest.TestCase):
    def test_lines_are_ordered_top_to_bottom(self):
        page = build_page(1, PAGE_W, PAGE_H, "pdfium", [
            line("Name", 40, 40, 200, 60),
            line("Second", 40, 120, 260, 140),
            line("Third", 40, 80, 260, 100),
        ], SETTINGS)
        self.assertEqual(page.columns, 1)
        self.assertEqual(texts(page), ["Name", "Third", "Second"])

    def test_blocks_keep_source_confidence_bbox_and_order(self):
        page = build_page(1, PAGE_W, PAGE_H, "ocr", [
            line("First", 40, 40, 200, 60, 0.91),
            line("Second", 40, 80, 200, 100, 0.77),
        ], SETTINGS)
        first, second = page.blocks
        self.assertEqual(first.source, "ocr")
        self.assertAlmostEqual(first.confidence, 0.91)
        self.assertEqual(first.order, 0)
        self.assertEqual(second.order, 1)
        self.assertEqual(first.bbox, (40.0, 40.0, 200.0, 60.0))
        self.assertEqual(first.page, 1)

    def test_blank_lines_are_dropped(self):
        page = build_page(1, PAGE_W, PAGE_H, "pdfium", [
            line("First", 40, 40, 200, 60),
            line("   ", 40, 70, 200, 85),
            line("Last", 40, 100, 200, 120),
        ], SETTINGS)
        self.assertEqual(texts(page), ["First", "Last"])
        self.assertEqual([block.order for block in page.blocks], [0, 1])

    def test_one_short_line_on_the_right_is_not_a_column(self):
        blocks = [line(f"Entry {index}", 40, 60 + 40 * index, 420, 75 + 40 * index)
                  for index in range(6)]
        blocks.append(line("2024", 560, 60, 590, 74))
        page = build_page(1, PAGE_W, PAGE_H, "pdfium", blocks, SETTINGS)
        self.assertEqual(page.columns, 1)
        self.assertEqual(page.blocks[0].text, "Entry 0")


class TwoColumnTest(unittest.TestCase):
    def _sidebar_page(self):
        return build_page(1, PAGE_W, PAGE_H, "ocr", [
            line("Gina Carter", 40, 20, 560, 40),
            line("CONTACT", 40, 70, 110, 85),
            line("gina@example.com", 40, 90, 210, 105),
            line("SKILLS", 40, 130, 100, 145),
            line("Python", 40, 150, 120, 165),
            line("Profile", 260, 70, 320, 85),
            line("Backend engineer with ten years of experience.", 260, 90, 560, 105),
            line("Experience", 260, 130, 350, 145),
            line("Led the platform team at Acme.", 260, 150, 560, 165),
        ], SETTINGS)

    def test_columns_are_detected_and_read_left_first(self):
        page = self._sidebar_page()
        self.assertEqual(page.columns, 2)
        self.assertEqual(texts(page)[0], "Gina Carter")
        self.assertEqual(texts(page)[1], "CONTACT")
        self.assertEqual(page.blocks[1].column, 1)
        last = page.blocks[-1]
        self.assertEqual(last.column, 2)
        self.assertEqual(last.text, "Led the platform team at Acme.")

    def test_prompt_text_marks_columns_and_never_invents_content(self):
        document = build_document("cv_test", "ocr", [self._sidebar_page()])
        prompt = document.prompt_text()
        self.assertIn("[[page 1 · full width]]", prompt)
        self.assertIn("[[page 1 · column 1 of 2]]", prompt)
        self.assertIn("[[page 1 · column 2 of 2]]", prompt)
        self.assertLess(prompt.index("CONTACT"), prompt.index("Profile"))

    def test_right_aligned_dates_stay_in_reading_order(self):
        blocks = [line(f"Entry {index} at a company", 40, 60 + 45 * index, 420, 75 + 45 * index)
                  for index in range(6)]
        for index in range(3):
            blocks.append(line(f"202{index} - 202{index + 1}", 520, 60 + 90 * index, 595, 74 + 90 * index))
        page = build_page(1, PAGE_W, PAGE_H, "pdfium", blocks, SETTINGS)
        self.assertEqual(page.columns, 1, "a date column is not a sidebar")
        self.assertEqual(page.blocks[0].text, "Entry 0 at a company")
        self.assertEqual(page.blocks[1].text, "2020 - 2021")


class DocumentTest(unittest.TestCase):
    def test_prompt_text_handles_multiple_pages(self):
        page_one = build_page(1, PAGE_W, PAGE_H, "pdfium",
                              [line("First page", 40, 40, 300, 60)], SETTINGS)
        page_two = build_page(2, PAGE_W, PAGE_H, "ocr",
                              [line("Second page", 40, 40, 300, 60, 0.9)], SETTINGS)
        document = build_document("cv_test", "image", [page_one, page_two])
        prompt = document.prompt_text()
        self.assertIn("[[page 1]]", prompt)
        self.assertIn("[[page 2]]", prompt)
        self.assertLess(prompt.index("First page"), prompt.index("Second page"))
        self.assertEqual(document.chars, len("First page") + len("Second page"))
        self.assertEqual(document.sources, ["ocr", "pdfium"])

    def test_to_dict_round_trips_the_metadata(self):
        page = build_page(1, PAGE_W, PAGE_H, "ocr",
                          [line("Name", 40, 40, 200, 60, 0.88)], SETTINGS)
        payload = build_document("cv_test", "image", [page]).to_dict()
        self.assertEqual(payload["resume_id"], "cv_test")
        self.assertEqual(payload["input_type"], "image")
        block = payload["pages"][0]["blocks"][0]
        self.assertEqual(block["text"], "Name")
        self.assertEqual(block["source"], "ocr")
        self.assertAlmostEqual(block["confidence"], 0.88)
        self.assertEqual(block["bbox"], [40.0, 40.0, 200.0, 60.0])

    def test_text_block_is_immutable(self):
        block = TextBlock(page=1, order=0, text="x", bbox=(0, 0, 1, 1), source="pdfium")
        with self.assertRaises(Exception):
            block.text = "y"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
