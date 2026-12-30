"""OCR engine tests: a synthetic page, geometry, confidence and model lookup."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from resume_intelligence.config import load_settings
from resume_intelligence.ingestion import image_preprocessor, ocr_engine


def _synthetic_page(text: str = "Resume 2026", size: tuple[int, int] = (960, 320)) -> Image.Image:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=56)
    draw.text((40, 110), text, fill="black", font=font)
    draw.text((40, 210), "jane@example.com", fill="black", font=font)
    return image


class OCREngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_settings().ocr

    def test_reads_a_printed_line(self):
        prepared = image_preprocessor.prepare(_synthetic_page(), self.settings)
        result = ocr_engine.read(prepared, self.settings)

        self.assertGreater(len(result.lines), 0, "OCR returned no lines")
        text = " ".join(line.text for line in result.lines).casefold()
        self.assertIn("resume", text)
        self.assertIn("2026", text)
        self.assertGreater(result.seconds, 0.0)

        height, width = prepared.shape[:2]
        for line in result.lines:
            x0, y0, x1, y1 = line.bbox
            self.assertLess(x0, x1)
            self.assertLess(y0, y1)
            self.assertGreaterEqual(x0, -1.0)
            self.assertGreaterEqual(y0, -1.0)
            self.assertLessEqual(x1, width + 1.0)
            self.assertLessEqual(y1, height + 1.0)

    def test_confidence_is_reported_per_line(self):
        prepared = image_preprocessor.prepare(_synthetic_page(), self.settings)
        result = ocr_engine.read(prepared, self.settings)
        for line in result.lines:
            self.assertGreaterEqual(line.confidence, self.settings.text_score)
            self.assertLessEqual(line.confidence, 1.0)

    def test_prepare_upscales_small_scans(self):
        small = Image.new("RGB", (320, 200), "white")
        prepared = image_preprocessor.prepare(small, self.settings)
        self.assertGreaterEqual(max(prepared.shape[:2]), self.settings.min_image_side)

    def test_prepare_returns_a_uint8_rgb_array(self):
        prepared = image_preprocessor.prepare(_synthetic_page(), self.settings)
        self.assertEqual(prepared.dtype, np.uint8)
        self.assertEqual(prepared.ndim, 3)
        self.assertEqual(prepared.shape[2], 3)


class LocalModelTest(unittest.TestCase):
    def test_missing_directory_falls_back_to_packaged_models(self):
        self.assertIsNone(ocr_engine.local_models(None))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(ocr_engine.local_models(Path(tmp)))

    def test_complete_model_set_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ocr_engine.EXPECTED_MODELS:
                (Path(tmp) / name).touch()
            self.assertEqual(ocr_engine.local_models(Path(tmp)), Path(tmp))

    def test_incomplete_model_set_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ocr_engine.EXPECTED_MODELS[0]).touch()
            self.assertIsNone(ocr_engine.local_models(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
