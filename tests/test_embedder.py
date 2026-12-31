"""Embedding tests: pooling, normalisation, truncation, persistence, failures.

No model is downloaded and no hub call is made: a fake tokenizer and a fake ONNX
session return hand-written vectors, so the arithmetic is checked exactly.
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from resume_intelligence.config import EmbeddingSettings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.rag.embedder import EmbeddingModel, decode_vectors, encode_vectors


class FakeEncoding:
    def __init__(self, ids: list[int]):
        self.ids = ids
        self.attention_mask = [1] * len(ids)


class FakeTokenizer:
    """Maps every word to token id 1; keeps the batch size visible."""

    def __init__(self):
        self.truncation: int | None = None
        self.padding: tuple[int, str] | None = None
        self.calls: list[int] = []

    def enable_truncation(self, max_length: int):
        self.truncation = max_length

    def enable_padding(self, pad_id: int = 0, pad_token: str = "[PAD]"):
        self.padding = (pad_id, pad_token)

    def encode_batch(self, batch: list[str]):
        self.calls.append(len(batch))
        rows = [[1] * max(1, len(text.split())) for text in batch]
        width = max(len(row) for row in rows)
        return [FakeEncoding(row + [0] * (width - len(row))) for row in rows]


class FakeInput:
    def __init__(self, name: str):
        self.name = name


class FakeOutput:
    def __init__(self, name: str, dim: int | None):
        self.name = name
        self.shape = [None, None, dim] if dim else ["batch", "sequence"]


class FakeSession:
    """CLS token equals the first token id; the rest of the row is noise."""

    def __init__(self, dim: int = 4, width: int | None = None):
        self.dim = dim
        self.width = width if width is not None else dim
        self.batches: list[np.ndarray] = []

    def get_inputs(self):
        return [FakeInput("input_ids"), FakeInput("attention_mask"),
                FakeInput("token_type_ids")]

    def get_outputs(self):
        return [FakeOutput("last_hidden_state", self.width)]

    def run(self, names, feed):
        ids = np.asarray(feed["input_ids"], dtype=np.float32)
        self.batches.append(ids)
        batch, sequence = ids.shape
        hidden = np.zeros((batch, sequence, self.width), dtype=np.float32)
        hidden[:, 0, :self.dim] = 1.0        # CLS
        hidden[:, 1:, :] = 99.0              # would ruin mean pooling
        if self.width > self.dim:
            hidden[:, 0, self.dim:] = 0.0
        return [hidden]


def model(dim: int = 4, batch_size: int = 2, width: int | None = None):
    settings = EmbeddingSettings(dim=dim, batch_size=batch_size, max_tokens=128)
    tokenizer = FakeTokenizer()
    session = FakeSession(dim=dim, width=width)
    with tempfile.TemporaryDirectory() as name:
        return EmbeddingModel(settings, Path(name), session=session,
                              tokenizer=tokenizer), tokenizer, session


class EmbeddingModelTest(unittest.TestCase):
    def test_cls_pooling_ignores_the_rest_of_the_row(self):
        embedder, _, _ = model()
        vectors = embedder.encode(["a b c", "d"])
        np.testing.assert_allclose(vectors, [[0.5, 0.5, 0.5, 0.5],
                                             [0.5, 0.5, 0.5, 0.5]], rtol=0, atol=1e-6)

    def test_vectors_are_unit_length(self):
        embedder, _, _ = model()
        vectors = embedder.encode(["a", "b", "c"])
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], atol=1e-6)

    def test_batches_follow_the_configured_size(self):
        embedder, tokenizer, session = model(batch_size=2)
        embedder.encode(["one", "two", "three"])
        self.assertEqual(tokenizer.calls, [2, 1])
        self.assertEqual(tokenizer.truncation, 128)
        self.assertEqual(len(session.batches), 2)

    def test_empty_input_returns_an_empty_matrix(self):
        embedder, _, _ = model()
        self.assertEqual(embedder.encode([]).shape, (0, 4))

    def test_model_width_mismatch_is_a_configuration_error(self):
        embedder, _, _ = model(dim=4, width=8)
        with self.assertRaises(ConfigurationError):
            embedder.encode(["a"])

    def test_missing_input_names_are_rejected(self):
        class NoMask(FakeSession):
            def get_inputs(self):
                return [FakeInput("input_ids")]

        settings = EmbeddingSettings()
        with tempfile.TemporaryDirectory() as name:
            embedder = EmbeddingModel(settings, Path(name), session=NoMask(),
                                      tokenizer=FakeTokenizer())
            with self.assertRaises(ConfigurationError):
                embedder.encode(["a"])

    def test_identity_pins_the_revision(self):
        embedder, _, _ = model()
        self.assertEqual(embedder.describe()["pooling"], "cls")
        self.assertTrue(embedder.describe()["normalized"])
        self.assertTrue(embedder.identity.endswith("@main"))


class VectorCodecTest(unittest.TestCase):
    def test_round_trip_keeps_every_value(self):
        matrix = np.array([[0.5, -0.25, 1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        decoded = decode_vectors(encode_vectors(matrix), 3)
        np.testing.assert_array_equal(decoded, matrix)

    def test_blob_length_must_match_the_dimension(self):
        with self.assertRaises(ValueError):
            decode_vectors(encode_vectors(np.ones((2, 3), dtype=np.float32)), 4)

    def test_zero_vector_stays_finite(self):
        from resume_intelligence.rag.embedder import _normalise

        matrix = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
        out = _normalise(matrix)
        self.assertEqual(float(out[0][0]), 0.0)
        self.assertAlmostEqual(float(math.hypot(*out[1])), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
