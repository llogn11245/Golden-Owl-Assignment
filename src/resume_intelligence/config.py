"""Typed configuration for the whole system.

One source of truth: `config.yaml`, with secrets injected from `.env` and a few
environment overrides. Nothing here reaches the network.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from resume_intelligence.errors import ConfigurationError

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"
DEFAULT_ENV = REPO_ROOT / ".env"

PROVIDERS = ("deepseek",)
RETRIEVAL_MODES = ("bm25", "dense", "hybrid")


# --------------------------------------------------------------------------- #
# .env
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path = DEFAULT_ENV) -> None:
    """Minimal .env reader: KEY=value, `#` comments, optional quotes.

    Real environment variables win, so a shell export overrides the file.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


# --------------------------------------------------------------------------- #
# sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PathSettings:
    root: Path = REPO_ROOT
    out: Path = REPO_ROOT / "out"
    extracted: Path = REPO_ROOT / "out" / "extracted"
    intermediate: Path = REPO_ROOT / "out" / "intermediate"
    cache: Path = REPO_ROOT / "out" / "cache"
    metrics: Path = REPO_ROOT / "out" / "metrics"
    logs: Path = REPO_ROOT / "logs"
    schema: Path = REPO_ROOT / "resume.schema.json"
    prompt: Path = REPO_ROOT / "prompts" / "information_extraction.md"
    prompt_qa: Path = REPO_ROOT / "prompts" / "answer_question.md"
    index: Path = REPO_ROOT / "out" / "index"
    answers: Path = REPO_ROOT / "out" / "answers"

    # -- derived ---------------------------------------------------------- #
    @property
    def page_cache(self) -> Path:
        return self.cache / "pages"

    @property
    def answer_cache(self) -> Path:
        return self.cache / "answers"

    @property
    def qa_cache(self) -> Path:
        return self.cache / "qa"

    def for_output(self, output_dir: Path) -> "PathSettings":
        """Redirect every generated directory (used by the tests)."""
        return replace(
            self,
            out=output_dir,
            extracted=output_dir / "extracted",
            intermediate=output_dir / "intermediate",
            cache=output_dir / "cache",
            metrics=output_dir / "metrics",
            index=output_dir / "index",
            answers=output_dir / "answers",
        )


@dataclass(frozen=True)
class PricingSettings:
    """Token prices in `currency` per million tokens, with their source."""

    currency: str = "USD"
    as_of: str = ""
    source: str = ""
    input_per_mtok: float | None = None
    cached_input_per_mtok: float | None = None
    output_per_mtok: float | None = None
    off_peak_multiplier: float = 1.0

    @property
    def configured(self) -> bool:
        return self.input_per_mtok is not None and self.output_per_mtok is not None

    def cost(self, prompt_tokens: int, cache_hit_tokens: int,
             output_tokens: int, *, off_peak: bool) -> float | None:
        """Cost of one call, or None when no price is configured."""
        if not self.configured:
            return None
        miss = max(prompt_tokens - cache_hit_tokens, 0)
        hit_rate = (self.cached_input_per_mtok
                    if self.cached_input_per_mtok is not None
                    else self.input_per_mtok)
        total = (miss * float(self.input_per_mtok)  # type: ignore[arg-type]
                 + cache_hit_tokens * float(hit_rate)  # type: ignore[arg-type]
                 + output_tokens * float(self.output_per_mtok))  # type: ignore[arg-type]
        total /= 1_000_000
        return total * (self.off_peak_multiplier if off_peak else 1.0)

    def describe(self) -> str:
        if not self.configured:
            return "pricing not configured: no USD figure is reported"
        return (f"{self.currency} per 1M tokens: input {self.input_per_mtok}, "
                f"cached input {self.cached_input_per_mtok}, output {self.output_per_mtok}; "
                f"off-peak x{self.off_peak_multiplier}; as of {self.as_of}; {self.source}")


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "deepseek"
    model: str = "deepseek-flash"
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str | None = "https://api.deepseek.com"
    temperature: float = 0.0
    seed: int | None = 42
    max_output_tokens: int = 4096
    thinking: str = "disabled"
    timeout_s: float = 180.0
    max_retries: int = 4
    min_interval_s: float = 1.0
    pricing: PricingSettings = field(default_factory=PricingSettings)


@dataclass(frozen=True)
class OCRSettings:
    engine: str = "rapidocr"
    dpi: int = 300
    min_text_chars: int = 40
    max_image_side: int = 2400
    min_image_side: int = 1400
    max_side_len: int = 4000
    autocontrast: bool = True
    text_score: float = 0.30


@dataclass(frozen=True)
class LayoutSettings:
    gutter_ratio: float = 0.03
    column_share: float = 0.25
    max_crossing: float = 0.20


@dataclass(frozen=True)
class EvaluationSettings:
    fuzzy_threshold: float = 0.90
    object_threshold: float = 0.50
    # QA scoring is deterministic (no LLM judge): an answer counts as correct at
    # or above this normalised token-F1, a quote as accurate at or above this
    # share of its content tokens being present on the cited page.
    answer_f1_threshold: float = 0.50
    quote_coverage_threshold: float = 0.80
    recall_ks: tuple[int, ...] = (1, 3, 5)


@dataclass(frozen=True)
class EmbeddingSettings:
    """Local text-embedding model for dense retrieval (ONNX runtime, no torch).

    The model id and its revision are pinned: the same two strings must produce
    the same vectors, and a change of either invalidates the dense index.
    """

    model: str = "BAAI/bge-small-en-v1.5"
    revision: str = ""
    onnx_file: str = "onnx/model.onnx"
    tokenizer_file: str = "tokenizer.json"
    dim: int = 384
    max_tokens: int = 512
    batch_size: int = 16
    local_dir: str | None = None   # pre-downloaded copy; empty = fetch from the hub

    @property
    def identity(self) -> str:
        return f"{self.model}@{self.revision or 'main'}"


@dataclass(frozen=True)
class RAGSettings:
    """Chunking and retrieval knobs: BM25 by default, dense/hybrid as experiments."""

    window_blocks: int = 6        # consecutive blocks per chunk, in reading order
    overlap_blocks: int = 1       # blocks shared with the next chunk
    top_pages: int = 6            # pages retrieved per question
    max_context_chars: int = 15000  # context budget handed to the model
    retrieval: str = "bm25"       # bm25 | dense | hybrid
    rrf_k: int = 60               # Reciprocal Rank Fusion constant (hybrid only)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)


@dataclass(frozen=True)
class LoggingSettings:
    level: str = "INFO"


@dataclass(frozen=True)
class Settings:
    paths: PathSettings = field(default_factory=PathSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    ocr: OCRSettings = field(default_factory=OCRSettings)
    layout: LayoutSettings = field(default_factory=LayoutSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    rag: RAGSettings = field(default_factory=RAGSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    config_path: Path | None = None


# --------------------------------------------------------------------------- #
# loader
# --------------------------------------------------------------------------- #
def _path(value: object, base: Path) -> Path:
    candidate = Path(str(value)).expanduser()
    return candidate if candidate.is_absolute() else (base / candidate)


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name) or {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"config.yaml: `{name}` must be a mapping")
    return value


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"expected a number, got {value!r}") from exc


def _pricing(raw: dict) -> PricingSettings:
    return PricingSettings(
        currency=str(raw.get("currency", "USD")),
        as_of=str(raw.get("as_of", "")),
        source=str(raw.get("source", "")),
        input_per_mtok=_optional_float(raw.get("input_per_mtok")),
        cached_input_per_mtok=_optional_float(raw.get("cached_input_per_mtok")),
        output_per_mtok=_optional_float(raw.get("output_per_mtok")),
        off_peak_multiplier=float(raw.get("off_peak_multiplier", 1.0)),
    )


def load_settings(path: Path | None = None) -> Settings:
    """Read config.yaml, then overlay the environment."""
    load_dotenv()
    config_path = Path(path).expanduser() if path else DEFAULT_CONFIG
    raw: dict = {}
    if config_path.is_file():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ConfigurationError(f"{config_path}: expected a mapping at the top level")
        raw = loaded
    elif path:
        raise ConfigurationError(f"config file not found: {config_path}")

    base = config_path.parent if config_path.is_file() else REPO_ROOT
    paths_raw = _section(raw, "paths")
    defaults = PathSettings()
    paths = PathSettings(
        root=REPO_ROOT,
        out=_path(paths_raw.get("out", defaults.out), base),
        extracted=_path(paths_raw.get("extracted", defaults.extracted), base),
        intermediate=_path(paths_raw.get("intermediate", defaults.intermediate), base),
        cache=_path(paths_raw.get("cache", defaults.cache), base),
        metrics=_path(paths_raw.get("metrics", defaults.metrics), base),
        logs=_path(paths_raw.get("logs", defaults.logs), base),
        schema=_path(paths_raw.get("schema", defaults.schema), base),
        prompt=_path(paths_raw.get("prompt", defaults.prompt), base),
        prompt_qa=_path(paths_raw.get("prompt_qa", defaults.prompt_qa), base),
        index=_path(paths_raw.get("index", defaults.index), base),
        answers=_path(paths_raw.get("answers", defaults.answers), base),
    )

    llm_raw = _section(raw, "llm")
    default_llm = LLMSettings()
    provider = os.environ.get("LLM_PROVIDER", str(llm_raw.get("provider", "deepseek"))).strip()
    model = os.environ.get("LLM_MODEL", str(llm_raw.get("model", default_llm.model))).strip()
    if provider not in PROVIDERS:
        raise ConfigurationError(
            f"llm.provider {provider!r} is not supported (use one of {', '.join(PROVIDERS)})"
        )
    if not model:
        raise ConfigurationError("llm.model must be a pinned model tag, e.g. deepseek-flash")
    thinking = str(llm_raw.get("thinking", "disabled")).strip().lower()
    if thinking not in {"disabled", "enabled"}:
        raise ConfigurationError("llm.thinking must be 'disabled' or 'enabled'")

    llm = LLMSettings(
        provider=provider,
        model=model,
        api_key_env=str(llm_raw.get("api_key_env", _default_key_env())),
        base_url=str(llm_raw.get("base_url") or "") or None,
        temperature=float(llm_raw.get("temperature", 0.0)),
        seed=llm_raw.get("seed", 42),
        max_output_tokens=int(llm_raw.get("max_output_tokens", 4096)),
        thinking=thinking,
        timeout_s=float(llm_raw.get("timeout_s", 180)),
        max_retries=int(llm_raw.get("max_retries", 4)),
        min_interval_s=float(llm_raw.get("min_interval_s", 1.0)),
        pricing=_pricing(_section(llm_raw, "pricing")) if llm_raw.get("pricing") else PricingSettings(),
    )
    ocr_raw = _section(raw, "ocr")
    ocr = OCRSettings(
        engine=str(ocr_raw.get("engine", "rapidocr")),
        dpi=int(ocr_raw.get("dpi", 300)),
        min_text_chars=int(ocr_raw.get("min_text_chars", 40)),
        max_image_side=int(ocr_raw.get("max_image_side", 2400)),
        min_image_side=int(ocr_raw.get("min_image_side", 1400)),
        max_side_len=int(ocr_raw.get("max_side_len", 4000)),
        autocontrast=bool(ocr_raw.get("autocontrast", True)),
        text_score=float(ocr_raw.get("text_score", 0.30)),
    )
    if ocr.dpi < 72:
        raise ConfigurationError("ocr.dpi must be at least 72")

    layout_raw = _section(raw, "layout")
    layout = LayoutSettings(
        gutter_ratio=float(layout_raw.get("gutter_ratio", 0.03)),
        column_share=float(layout_raw.get("column_share", 0.25)),
        max_crossing=float(layout_raw.get("max_crossing", 0.20)),
    )

    eval_raw = _section(raw, "evaluation")
    evaluation = EvaluationSettings(
        fuzzy_threshold=float(eval_raw.get("fuzzy_threshold", 0.90)),
        object_threshold=float(eval_raw.get("object_threshold", 0.50)),
        answer_f1_threshold=float(eval_raw.get("answer_f1_threshold", 0.50)),
        quote_coverage_threshold=float(eval_raw.get("quote_coverage_threshold", 0.80)),
        recall_ks=tuple(int(value) for value in
                        (eval_raw.get("recall_ks") or [1, 3, 5, 10])),
    )

    rag_raw = _section(raw, "rag")
    embedding_raw = _section(rag_raw, "embedding")
    embedding = EmbeddingSettings(
        model=str(embedding_raw.get("model", "BAAI/bge-small-en-v1.5")),
        revision=str(embedding_raw.get("revision", "")),
        onnx_file=str(embedding_raw.get("onnx_file", "onnx/model.onnx")),
        tokenizer_file=str(embedding_raw.get("tokenizer_file", "tokenizer.json")),
        dim=int(embedding_raw.get("dim", 384)),
        max_tokens=int(embedding_raw.get("max_tokens", 512)),
        batch_size=int(embedding_raw.get("batch_size", 16)),
        local_dir=(str(embedding_raw["local_dir"]) if embedding_raw.get("local_dir") else None),
    )
    rag = RAGSettings(
        window_blocks=int(rag_raw.get("window_blocks", 6)),
        overlap_blocks=int(rag_raw.get("overlap_blocks", 1)),
        top_pages=int(rag_raw.get("top_pages", 6)),
        max_context_chars=int(rag_raw.get("max_context_chars", 15000)),
        retrieval=str(rag_raw.get("retrieval", "bm25")).strip().lower(),
        rrf_k=int((rag_raw.get("hybrid") or {}).get("rrf_k", 60)),
        embedding=embedding,
    )
    if rag.window_blocks < 1:
        raise ConfigurationError("rag.window_blocks must be at least 1")
    if rag.overlap_blocks >= rag.window_blocks:
        raise ConfigurationError("rag.overlap_blocks must be smaller than rag.window_blocks")
    if rag.top_pages < 1:
        raise ConfigurationError("rag.top_pages must be at least 1")
    if rag.max_context_chars < 1:
        raise ConfigurationError("rag.max_context_chars must be at least 1")
    if rag.retrieval not in RETRIEVAL_MODES:
        raise ConfigurationError(
            f"rag.retrieval {rag.retrieval!r} is not supported "
            f"(use one of {', '.join(RETRIEVAL_MODES)})"
        )
    if rag.rrf_k < 1:
        raise ConfigurationError("rag.hybrid.rrf_k must be at least 1")
    if embedding.dim < 1 or embedding.max_tokens < 1 or embedding.batch_size < 1:
        raise ConfigurationError("rag.embedding dim/max_tokens/batch_size must be positive")

    log_raw = _section(raw, "logging")
    logging = LoggingSettings(level=str(log_raw.get("level", "INFO")).upper())

    return Settings(
        paths=paths, llm=llm, ocr=ocr, layout=layout,
        evaluation=evaluation, rag=rag, logging=logging, config_path=config_path,
    )


def _default_key_env() -> str:
    return "DEEPSEEK_API_KEY"


def key_names(llm: LLMSettings) -> list[str]:
    """Environment variables that may hold the key, in priority order."""
    names = [llm.api_key_env, "DEEPSEEK_API_KEY"]
    return list(dict.fromkeys(name for name in names if name))


def api_key(llm: LLMSettings) -> str:
    """The provider key from the environment; raises with a fix-it message."""
    for name in key_names(llm):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    example = key_names(llm)[0]
    where = "https://platform.deepseek.com/api_keys"
    raise ConfigurationError(
        f"no {llm.provider} API key found.\n"
        f"  1. create a key at {where}\n"
        f"  2. put it in .env as  {example}=<your key>\n"
        "     (.env is gitignored; .env.example documents the variables)"
    )


__all__ = [
    "DEFAULT_CONFIG",
    "PROVIDERS",
    "REPO_ROOT",
    "RETRIEVAL_MODES",
    "EmbeddingSettings",
    "EvaluationSettings",
    "LLMSettings",
    "LayoutSettings",
    "LoggingSettings",
    "OCRSettings",
    "PathSettings",
    "PricingSettings",
    "RAGSettings",
    "Settings",
    "api_key",
    "key_names",
    "load_dotenv",
    "load_settings",
]
