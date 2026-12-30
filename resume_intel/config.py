"""Configuration loading: config.yaml + .env + environment overrides."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    """Bad configuration / missing dependency -> exit code 2."""


def load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE, # comments). Never overrides real env."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:1.7b"
    think: bool = False
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    num_predict: int = 1536
    timeout_s: float = 600.0
    max_retries: int = 1
    format_mode: str = "schema"


@dataclass(frozen=True)
class OCRConfig:
    engine: str = "rapidocr"
    dpi: int = 300


@dataclass(frozen=True)
class InputConfig:
    min_text_chars: int = 40
    image_exts: tuple[str, ...] = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class PathsConfig:
    extracted: Path = REPO_ROOT / "out" / "extracted"
    text: Path = REPO_ROOT / "out" / "text"
    cache: Path = REPO_ROOT / "out" / "cache"


@dataclass(frozen=True)
class PostConfig:
    ground_fields: tuple[str, ...] = (
        "name", "email", "phone", "location",
        "education", "experience", "projects", "certifications",
    )
    ground_skills: bool = False


@dataclass(frozen=True)
class EvalConfig:
    fuzzy_threshold: float = 0.90
    object_threshold: float = 0.50


@dataclass(frozen=True)
class Config:
    extractor_version: str = "1.0.0"
    llm: LLMConfig = field(default_factory=LLMConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    input: InputConfig = field(default_factory=InputConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    postprocess: PostConfig = field(default_factory=PostConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    source: Path | None = None


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _resolve(path_value: object, base: Path) -> Path:
    path = Path(str(path_value)).expanduser()
    return path if path.is_absolute() else (base / path)


def load_config(path: Path | None = None) -> Config:
    """Load config.yaml (if present), then apply environment overrides."""
    load_dotenv(REPO_ROOT / ".env")
    path = path or (REPO_ROOT / "config.yaml")
    raw: dict = {}
    if path.is_file():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path}: expected a mapping at top level")
        raw = loaded

    llm_raw = raw.get("llm") or {}
    ocr_raw = raw.get("ocr") or {}
    input_raw = raw.get("input") or {}
    paths_raw = raw.get("paths") or {}
    post_raw = raw.get("postprocess") or {}
    eval_raw = raw.get("eval") or {}

    llm = LLMConfig(
        provider=str(llm_raw.get("provider", "ollama")),
        base_url=os.environ.get("OLLAMA_BASE_URL", str(llm_raw.get("base_url", "http://127.0.0.1:11434"))).rstrip("/"),
        model=os.environ.get("OLLAMA_MODEL", str(llm_raw.get("model", "qwen3:1.7b"))),
        think=_as_bool(llm_raw.get("think", False)),
        temperature=float(llm_raw.get("temperature", 0.0)),
        seed=int(llm_raw.get("seed", 42)),
        num_ctx=int(llm_raw.get("num_ctx", 8192)),
        num_predict=int(llm_raw.get("num_predict", 1536)),
        timeout_s=float(llm_raw.get("timeout_s", 600)),
        max_retries=int(llm_raw.get("max_retries", 1)),
        format_mode=str(llm_raw.get("format_mode", "schema")),
    )
    if llm.format_mode not in {"schema", "json"}:
        raise ConfigError(f"llm.format_mode must be 'schema' or 'json', got {llm.format_mode!r}")

    ocr = OCRConfig(
        engine=str(ocr_raw.get("engine", "rapidocr")),
        dpi=int(ocr_raw.get("dpi", 300)),
    )
    inp = InputConfig(
        min_text_chars=int(input_raw.get("min_text_chars", 40)),
        image_exts=tuple(str(e).lower() for e in input_raw.get("image_exts", [".jpg", ".jpeg", ".png"])),
    )
    base = path.parent if path.is_file() else REPO_ROOT
    paths = PathsConfig(
        extracted=_resolve(paths_raw.get("extracted", "out/extracted"), base),
        text=_resolve(paths_raw.get("text", "out/text"), base),
        cache=_resolve(paths_raw.get("cache", "out/cache"), base),
    )
    post = PostConfig(
        ground_fields=tuple(str(f) for f in post_raw.get("ground_fields", list(PostConfig().ground_fields))),
        ground_skills=_as_bool(post_raw.get("ground_skills", False)),
    )
    ev = EvalConfig(
        fuzzy_threshold=float(eval_raw.get("fuzzy_threshold", 0.90)),
        object_threshold=float(eval_raw.get("object_threshold", 0.50)),
    )
    return Config(
        extractor_version=str(raw.get("extractor_version", "1.0.0")),
        llm=llm, ocr=ocr, input=inp, paths=paths, postprocess=post, eval=ev,
        source=path,
    )


def with_overrides(cfg: Config, **kwargs: object) -> Config:
    """Return a copy of cfg with selected llm fields replaced."""
    if not kwargs:
        return cfg
    return replace(cfg, llm=replace(cfg.llm, **kwargs))
