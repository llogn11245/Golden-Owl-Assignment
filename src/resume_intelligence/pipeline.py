"""Extraction orchestration: input directory -> one JSON per resume.

This module never imports `resume_intelligence.evaluation`: the inference path
must not be able to see the labels. Evaluation is wired in `run.py` only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence import __version__
from resume_intelligence.config import Settings
from resume_intelligence.errors import ConfigurationError, DocumentError
from resume_intelligence.extraction.information_extractor import (
    InformationExtractor,
    empty_resume,
)
from resume_intelligence.extraction.llm_client import LLMClient
from resume_intelligence.extraction.schema_validator import validate
from resume_intelligence.ingestion import ResumeSource, discover, ingest, warm_up
from resume_intelligence.ingestion.ocr_engine import ENGINE_NAME
from resume_intelligence.utils import get_logger, write_json, write_text

LOGGER = get_logger("pipeline")


@dataclass
class ResumeReport:
    resume_id: str
    input_type: str
    status: str = "ok"                 # ok | repaired | failed
    pages: int = 0
    chars: int = 0
    sources: list[str] = field(default_factory=list)
    cached_pages: bool = False
    cached_answer: bool = False
    attempts: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_hit_tokens: int = 0
    cost_usd: float | None = None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_type": self.input_type,
            "status": self.status,
            "pages": self.pages,
            "chars": self.chars,
            "sources": self.sources,
            "cached_pages": self.cached_pages,
            "cached_answer": self.cached_answer,
            "attempts": self.attempts,
            "seconds": round(self.seconds, 2),
            "tokens": {
                "prompt": self.prompt_tokens,
                "output": self.output_tokens,
                "thought": self.thought_tokens,
                "cache_hit": self.cache_hit_tokens,
            },
            "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 6),
            "errors": self.errors,
        }


@dataclass
class RunReport:
    started_at: str
    finished_at: str = ""
    wall_seconds: float = 0.0
    model: str = ""
    prompt_version: str = ""
    resumes: dict[str, ResumeReport] = field(default_factory=dict)
    degradations: list[str] = field(default_factory=list)
    output_dir: str = ""
    cost_usd: float | None = None
    cost_basis: str = ""

    @property
    def counts(self) -> dict[str, int]:
        counters = {"ok": 0, "repaired": 0, "failed": 0}
        for report in self.resumes.values():
            counters[report.status] = counters.get(report.status, 0) + 1
        return counters

    @property
    def tokens(self) -> dict[str, int]:
        return {
            "prompt": sum(r.prompt_tokens for r in self.resumes.values()),
            "output": sum(r.output_tokens for r in self.resumes.values()),
            "thought": sum(r.thought_tokens for r in self.resumes.values()),
            "cache_hit": sum(r.cache_hit_tokens for r in self.resumes.values()),
        }

    def to_dict(self) -> dict:
        return {
            "run": {
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "wall_seconds": round(self.wall_seconds, 2),
                "extractor_version": __version__,
                "model": self.model,
                "output_dir": self.output_dir,
                "prompt_version": self.prompt_version,
                "ocr_engine": ENGINE_NAME,
                "responses": self.counts,
                "tokens": self.tokens,
                "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 6),
                "cost_basis": self.cost_basis,
                "degradations": self.degradations,
            },
            "resumes": {resume_id: report.to_dict()
                        for resume_id, report in sorted(self.resumes.items())},
        }


def _write_intermediate(document, settings: Settings) -> None:
    write_json(settings.paths.intermediate / f"{document.resume_id}.pages.json",
               document.to_dict(), indent=1)
    write_text(settings.paths.intermediate / f"{document.resume_id}.txt",
               document.prompt_text())


def extract_one(source: ResumeSource, settings: Settings, extractor: InformationExtractor,
                refresh: bool = False) -> tuple[ResumeReport, dict]:
    """Ingest and extract one resume; never raises for a per-resume problem."""
    report = ResumeReport(resume_id=source.resume_id, input_type=source.input_type)
    started = time.monotonic()

    try:
        ingested = ingest(source, settings, refresh=refresh)
        report.pages = ingested.pages
        report.chars = ingested.chars
        report.sources = ingested.sources
        report.cached_pages = ingested.cached
        if not ingested.document.chars:
            raise DocumentError("no text could be recovered from the document")

        _write_intermediate(ingested.document, settings)

        result = extractor.extract(ingested.document)
        report.status = result.status
        report.attempts = result.attempts
        report.cached_answer = result.cached
        report.prompt_tokens = result.prompt_tokens
        report.output_tokens = result.output_tokens
        report.thought_tokens = result.thought_tokens
        report.cache_hit_tokens = result.cache_hit_tokens
        report.cost_usd = result.cost_usd
        report.errors = result.errors
        resume = result.resume
    except ConfigurationError:
        raise  # bad key / bad model aborts the whole run (exit 2)
    except Exception as exc:  # document or model failure for this resume only
        report.status = "failed"
        report.errors = [f"{type(exc).__name__}: {exc}"]
        LOGGER.warning("%s failed: %s", source.resume_id, report.errors[0])
        resume = empty_resume(settings)

    errors = validate(resume, settings.paths.schema)
    if errors:  # never write an invalid file, even after a failure
        report.errors.extend(errors)
        resume = empty_resume(settings)
        if report.status != "failed":
            report.status = "failed"
            LOGGER.warning("%s: schema violation, writing an empty resume", source.resume_id)

    write_json(settings.paths.extracted / f"{source.resume_id}.json", resume)
    report.seconds = time.monotonic() - started
    return report, resume


def run_extract(input_dir: Path, settings: Settings, *, limit: int | None = None,
                only: set[str] | None = None, refresh: bool = False,
                client: LLMClient | None = None,
                progress=None, on_result=None) -> RunReport:
    """Extract every resume in `input_dir` and write `_manifest.json`."""
    sources = discover(Path(input_dir), settings)
    if only:
        unknown = only - {source.resume_id for source in sources}
        if unknown:
            raise ConfigurationError(f"unknown resume id(s): {', '.join(sorted(unknown))}")
        sources = [source for source in sources if source.resume_id in only]
    if limit is not None:
        sources = sources[: max(0, limit)]
    if not sources:
        raise ConfigurationError(f"no resumes selected from {input_dir}")

    settings.paths.extracted.mkdir(parents=True, exist_ok=True)
    settings.paths.intermediate.mkdir(parents=True, exist_ok=True)

    extractor = InformationExtractor(settings, client=client, refresh=refresh)
    report = RunReport(
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        model=extractor.client.model,
        prompt_version=extractor.builder.version,
        output_dir=str(settings.paths.extracted),
    )

    wall_start = time.monotonic()
    for index, source in enumerate(sources, start=1):
        if progress:
            progress(index, len(sources), source.resume_id)
        resume_report, _ = extract_one(source, settings, extractor, refresh=refresh)
        report.resumes[source.resume_id] = resume_report
        if on_result:
            on_result(resume_report)

    report.wall_seconds = time.monotonic() - wall_start
    report.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    report.degradations = list(extractor.client.degradations)
    report.cost_basis = extractor.settings.llm.pricing.describe() if hasattr(
        extractor.settings.llm, "pricing") else ""
    priced = [r.cost_usd for r in report.resumes.values() if r.cost_usd is not None]
    report.cost_usd = round(sum(priced), 6) if priced else None
    write_json(settings.paths.extracted / "_manifest.json", report.to_dict())
    return report


__all__ = [
    "ResumeReport",
    "RunReport",
    "extract_one",
    "run_extract",
    "warm_up",
]
