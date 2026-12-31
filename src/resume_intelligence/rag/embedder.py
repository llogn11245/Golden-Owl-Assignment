"""Local text embeddings for dense retrieval: ONNX runtime, no torch.

The corpus is English resumes and the questions are English, so a small
sentence-embedding model is enough: `BAAI/bge-small-en-v1.5` is 133 MB of ONNX
weights, runs on CPU in seconds for the whole corpus, and needs no GPU. The model
id *and* its hub revision are pinned in `config.yaml`, because swapping either
silently changes every vector and therefore every ranking.

Why ONNX and not `sentence-transformers`: this repository already ships
`onnxruntime` for OCR, and pulling torch only to encode 364 short chunks would
add gigabytes to the image for the same vectors. The trade-off is that the
tokenizer and the pooling have to be spelled out here, which is why they are
covered by tests against a fake session.

Everything the model sees is a *chunk*, i.e. verbatim page text; the identity line
that BM25 also indexes (`Chunk.search_text`) is included so both rankers see the
same input.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import requests

from resume_intelligence.config import EmbeddingSettings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.utils import ensure_dir, get_logger, slug

LOGGER = get_logger("rag.embed")

POOLING = "cls"          # bge-*-v1.5 is trained with CLS pooling (1_Pooling/config.json)
DOWNLOAD_TIMEOUT_S = 300
DOWNLOAD_CHUNK = 1 << 20


class EmbeddingModel:
    """Pinned sentence embedder: tokenise, run ONNX, CLS-pool, L2-normalise.

    `session` and `tokenizer` are injectable so the tests can exercise the maths
    (pooling, normalisation, truncation) without downloading 133 MB of weights.
    """

    def __init__(self, settings: EmbeddingSettings, cache_dir: Path, *,
                 session=None, tokenizer=None):
        self.settings = settings
        self.cache_dir = Path(cache_dir)
        self._session = session
        self._tokenizer = tokenizer
        self._input_names: list[str] = []
        self._output_name: str = ""
        self._configured = False

    # -- identity ---------------------------------------------------------- #
    @property
    def identity(self) -> str:
        return self.settings.identity

    @property
    def dim(self) -> int:
        return self.settings.dim

    def describe(self) -> dict:
        return {
            "model": self.settings.model,
            "revision": self.settings.revision or "main",
            "onnx_file": self.settings.onnx_file,
            "dim": self.settings.dim,
            "pooling": POOLING,
            "normalized": True,
            "max_tokens": self.settings.max_tokens,
        }

    # -- local files ------------------------------------------------------- #
    def _local_file(self, name: str) -> Path:
        """`local_dir` if configured, else the hub file cached under `cache_dir`."""
        if self.settings.local_dir:
            path = Path(self.settings.local_dir).expanduser() / name
            if not path.is_file():
                raise ConfigurationError(
                    f"rag.embedding.local_dir has no {name}: {path}")
            return path
        revision = self.settings.revision or "main"
        target = self.cache_dir / "models" / slug(self.settings.model) / revision / name
        if target.is_file():
            return target
        url = (f"https://huggingface.co/{self.settings.model}/resolve/{revision}/{name}")
        ensure_dir(target.parent)
        LOGGER.info("downloading %s -> %s", url, target)
        partial = target.with_suffix(target.suffix + ".part")
        try:
            with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for block in response.iter_content(chunk_size=DOWNLOAD_CHUNK):
                        if block:
                            handle.write(block)
        except requests.RequestException as exc:
            partial.unlink(missing_ok=True)
            raise ConfigurationError(
                f"could not download {url}: {exc}\n"
                "  pre-download the model and point rag.embedding.local_dir at it"
            ) from exc
        partial.replace(target)
        return target

    # -- lazy load --------------------------------------------------------- #
    def _ensure_loaded(self) -> None:
        if self._configured:
            return
        if self._session is None or self._tokenizer is None:
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise ConfigurationError(
                    "dense retrieval needs `onnxruntime` and `tokenizers`; "
                    "install them from requirements.txt"
                ) from exc
            model_path = self._local_file(self.settings.onnx_file)
            tokenizer_path = self._local_file(self.settings.tokenizer_file)
            self._session = ort.InferenceSession(str(model_path),
                                                 providers=["CPUExecutionProvider"])
            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=self.settings.max_tokens)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._configure_io()
        self._configured = True

    def _configure_io(self) -> None:
        """Pin the tensor names once and check the model really has this width."""
        names = [item.name for item in self._session.get_inputs()]
        missing = {"input_ids", "attention_mask"} - set(names)
        if missing:
            raise ConfigurationError(
                f"embedding model {self.identity} has no input(s) {sorted(missing)}")
        self._input_names = names
        outputs = [item for item in self._session.get_outputs()]
        self._output_name = outputs[0].name
        shape = outputs[0].shape
        width = shape[-1] if shape else None
        if isinstance(width, int) and width != self.settings.dim:
            raise ConfigurationError(
                f"rag.embedding.dim is {self.settings.dim} but {self.identity} "
                f"returns {width}-wide vectors")

    # -- encoding ---------------------------------------------------------- #
    def encode(self, texts: list[str]) -> np.ndarray:
        """(n, dim) float32 unit vectors, one row per input text."""
        self._ensure_loaded()
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), self.settings.batch_size):
            batch = texts[start:start + self.settings.batch_size]
            rows.append(self._encode_batch(batch))
        if not rows:
            return np.zeros((0, self.settings.dim), dtype=np.float32)
        return np.vstack(rows)

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch(list(batch))
        ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
        mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        tensors = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        feed = {name: tensors[name] for name in self._input_names if name in tensors}
        hidden = self._session.run([self._output_name], feed)[0]
        pooled = np.asarray(hidden, dtype=np.float32)[:, 0, :]     # CLS token
        return _normalise(pooled)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query])[0]

    def encode_chunks(self, chunks: list[Chunk]) -> np.ndarray:
        return self.encode([chunk.search_text for chunk in chunks])


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows so cosine similarity is a plain dot product."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


def encode_vectors(matrix: np.ndarray) -> str:
    """Base64 of little-endian float32: compact and exact on reload."""
    return base64.b64encode(np.ascontiguousarray(matrix, dtype="<f4").tobytes()).decode("ascii")


def decode_vectors(text: str, dim: int) -> np.ndarray:
    raw = base64.b64decode(text.encode("ascii"))
    values = np.frombuffer(raw, dtype="<f4")
    if dim <= 0 or values.size % dim:
        raise ValueError(f"vector blob of {values.size} floats is not a multiple of dim {dim}")
    return values.reshape(-1, dim).astype(np.float32)


__all__ = [
    "POOLING",
    "EmbeddingModel",
    "decode_vectors",
    "encode_vectors",
]
