"""One resume in, one schema-valid object out.

Flow: prompt -> Gemini -> JSON parse -> normalize + validate -> (one repair call
if needed) -> validated resume. Answers are cached per (resume, model, prompt
version) so iterating on evaluation never re-bills the API.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence.config import Settings
from resume_intelligence.extraction.llm_client import LLMClient, LLMResponse
from resume_intelligence.extraction.output_parser import parse_json_object
from resume_intelligence.extraction.prompt_builder import Prompt, PromptBuilder
from resume_intelligence.extraction.schema_validator import validate_and_normalize
from resume_intelligence.ingestion.layout_reconstructor import Document
from resume_intelligence.utils import get_logger, read_json, slug, write_json

LOGGER = get_logger("extraction")

MAX_REPAIRS = 1


@dataclass
class ExtractionResult:
    resume_id: str
    resume: dict
    document: Document
    status: str = "ok"                       # ok | repaired | failed
    errors: list[str] = field(default_factory=list)
    attempts: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_hit_tokens: int = 0
    cost_usd: float | None = None
    prompt_version: str = ""
    model: str = ""
    cached: bool = False

    @property
    def usage(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "thought_tokens": self.thought_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
        }


class AnswerCache:
    """Model answers on disk, keyed by resume + model + prompt version + text."""

    def __init__(self, directory: Path | None, model: str, prompt_version: str,
                 enabled: bool = True):
        self.directory = Path(directory) if directory else None
        self.model = model
        self.prompt_version = prompt_version
        self.enabled = enabled and self.directory is not None

    def _path(self, key: str) -> Path:
        name = f"{slug(key)}--{slug(self.model)}--{self.prompt_version}.json"
        return Path(self.directory) / name  # type: ignore[arg-type]

    def get(self, key: str) -> LLMResponse | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = read_json(path)
        except (OSError, ValueError):
            return None
        return LLMResponse(
            text=str(payload.get("text", "")),
            model=str(payload.get("model", self.model)),
            prompt_tokens=int(payload.get("prompt_tokens", 0)),
            output_tokens=int(payload.get("output_tokens", 0)),
            thought_tokens=int(payload.get("thought_tokens", 0)),
            cache_hit_tokens=int(payload.get("cache_hit_tokens", 0)),
            seconds=float(payload.get("seconds", 0.0)),
            cached=True,
        )

    def put(self, key: str, response: LLMResponse) -> None:
        if not self.enabled:
            return
        write_json(self._path(key), {
            "text": response.text,
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "output_tokens": response.output_tokens,
            "thought_tokens": response.thought_tokens,
            "cache_hit_tokens": response.cache_hit_tokens,
            "seconds": response.seconds,
        }, indent=1)


class InformationExtractor:
    def __init__(self, settings: Settings, client: LLMClient | None = None,
                 refresh: bool = False):
        self.settings = settings
        self.builder = PromptBuilder(settings.paths.prompt, settings.paths.schema)
        self.client = client or LLMClient(settings.llm)
        self.refresh = refresh
        self.cache = AnswerCache(
            settings.paths.answer_cache if not refresh else None,
            model=self.client.model,
            prompt_version=self.builder.version,
        )

    # -- model calls ------------------------------------------------------- #
    def _call(self, prompt: Prompt, key: str) -> LLMResponse:
        # The key covers the whole prompt, so a re-OCR (different page text) can
        # never be answered from a cache entry produced from the old text.
        key = f"{key}--{hashlib.sha1(prompt.user.encode('utf-8')).hexdigest()[:16]}"
        cached = self.cache.get(key)
        if cached is not None:
            LOGGER.debug("answer cache hit: %s", key)
            return cached
        response = self.client.generate(
            system_instruction=prompt.system,
            prompt=prompt.user,
            response_schema=self.builder.response_schema(),
        )
        self.cache.put(key, response)
        return response

    # -- extraction -------------------------------------------------------- #
    def extract(self, document: Document) -> ExtractionResult:
        started = time.monotonic()
        result = ExtractionResult(
            resume_id=document.resume_id,
            resume={},
            document=document,
            prompt_version=self.builder.version,
            model=self.client.model,
        )
        prompt = self.builder.build(document.prompt_text())
        response = self._call(prompt, f"{document.resume_id}")
        result.attempts += 1
        self._add_usage(result, response)
        result.cached = result.cached or response.cached

        parsed = parse_json_object(response.text)
        if parsed is None:
            # A non-JSON answer is a failure even though an empty resume would
            # validate: never report "ok" for a model that did not answer.
            resume, errors = validate_and_normalize({}, self.settings.paths.schema)
            errors = ["the model answer did not contain a JSON object"]
        else:
            resume, errors = validate_and_normalize(parsed, self.settings.paths.schema)

        if errors:
            LOGGER.info("%s: %d schema error(s), asking for a repair",
                        document.resume_id, len(errors))
            repair = self.builder.build_repair(
                document.prompt_text(), errors, response.text,
            )
            repaired_response = self._call(repair, f"{document.resume_id}--repair")
            result.attempts += 1
            self._add_usage(result, repaired_response)
            result.cached = result.cached and repaired_response.cached
            repaired = parse_json_object(repaired_response.text)
            if repaired is not None:
                resume, errors = validate_and_normalize(repaired, self.settings.paths.schema)

        result.resume = resume
        result.errors = errors
        result.status = "failed" if errors else ("repaired" if result.attempts > 1 else "ok")
        result.seconds = time.monotonic() - started
        if errors:
            LOGGER.warning("%s: still invalid after %d attempt(s): %s",
                           document.resume_id, result.attempts, errors[:2])
        return result

    @staticmethod
    def _add_usage(result: ExtractionResult, response: LLMResponse) -> None:
        result.prompt_tokens += response.prompt_tokens
        result.output_tokens += response.output_tokens
        result.thought_tokens += response.thought_tokens
        result.cache_hit_tokens += response.cache_hit_tokens
        if response.cost_usd is not None:      # billed calls only (cache hits are free)
            result.cost_usd = (result.cost_usd or 0.0) + response.cost_usd


def extract_document(document: Document, settings: Settings,
                     client: LLMClient | None = None,
                     refresh: bool = False) -> ExtractionResult:
    """Convenience wrapper for one document."""
    extractor = InformationExtractor(settings, client=client, refresh=refresh)
    return extractor.extract(document)


def empty_resume(settings: Settings) -> dict:
    from resume_intelligence.extraction.schema_validator import load_schema, normalize

    return normalize({}, load_schema(str(settings.paths.schema)))


def dump_resume(resume: dict, path: Path) -> Path:
    return write_json(path, resume)


__all__ = [
    "AnswerCache",
    "ExtractionResult",
    "InformationExtractor",
    "dump_resume",
    "empty_resume",
    "extract_document",
]
