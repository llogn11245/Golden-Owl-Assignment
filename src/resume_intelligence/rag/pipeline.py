"""`run.py ask` orchestration: questions in, answer lines + provenance out.

Two files come out of one run, next to `--output`:

* `<output>`                 the answer lines required by the contract;
* `<output stem>.retrieval.jsonl`  the pages retrieved per question (ranked, with
  their chunk ids) so retrieval quality can be scored later without re-running
  the model;
* `<output stem>.manifest.json`    run provenance: model, prompt version, index
  fingerprint, latency and token/cost totals.

Per-question failures are recorded, never fatal: one bad answer must not lose the
other forty. Missing index or questions file is a configuration error instead.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence.config import Settings
from resume_intelligence.errors import InputError
from resume_intelligence.extraction.llm_client import LLMClient
from resume_intelligence.rag.answerer import Answerer, AnswerResult
from resume_intelligence.utils import get_logger, write_json, write_jsonl

LOGGER = get_logger("rag.pipeline")


@dataclass
class AskReport:
    questions: int = 0
    answered: int = 0
    answerable: int = 0
    refused: int = 0
    uncited: int = 0
    failed: int = 0
    seconds: float = 0.0
    started_at: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_hit_tokens: int = 0
    cached_answers: int = 0
    cost_usd: float | None = None
    model: str = ""
    prompt_version: str = ""
    index_fingerprint: str = ""
    questions_path: str = ""
    answers_path: str = ""
    retrieval_path: str = ""
    manifest_path: str = ""
    failures: list[str] = field(default_factory=list)
    per_question: list[dict] = field(default_factory=list)
    retrieval: dict = field(default_factory=dict)
    retrieval_stats: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens + self.thought_tokens

    def to_dict(self) -> dict:
        return {
            "run": {
                "started_at": self.started_at,
                "seconds": round(self.seconds, 2),
                "model": self.model,
                "prompt_version": self.prompt_version,
                "index_fingerprint": self.index_fingerprint,
                "questions_path": self.questions_path,
                "answers_path": self.answers_path,
                "retrieval_path": self.retrieval_path,
                "cost_usd": round(self.cost_usd, 6) if self.cost_usd is not None else None,
                "cost_basis": "price list applied to billed calls; cached answers cost nothing",
            },
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "thought_tokens": self.thought_tokens,
                "cache_hit_tokens": self.cache_hit_tokens,
                "total_tokens": self.total_tokens,
                "cached_answers": self.cached_answers,
            },
            "per_question": self.per_question,
            "retrieval": self.retrieval,
            "retrieval_stats": self.retrieval_stats,
            "counts": {
                "questions": self.questions,
                "answered": self.answered,
                "answerable": self.answerable,
                "refused": self.refused,
                "uncited": self.uncited,
                "failed": self.failed,
            },
            "failures": self.failures,
        }


def load_questions(path: Path) -> list[dict]:
    """JSONL questions with an `id` and a `question`; anything else is an error."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"questions file not found: {path}")
    questions: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise InputError(f"{path.name}:{number}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict) or not row.get("id") or not row.get("question"):
            raise InputError(f"{path.name}:{number}: needs an `id` and a `question`")
        question_id = str(row["id"])
        if question_id in seen:
            raise InputError(f"{path.name}:{number}: duplicate question id {question_id}")
        seen.add(question_id)
        questions.append({"id": question_id, "question": str(row["question"])})
    if not questions:
        raise InputError(f"{path.name} contains no questions")
    return questions


def sidecar_path(path: Path) -> Path:
    """`answers.jsonl` -> `answers.retrieval.jsonl` (one file per answer file)."""
    return Path(path).with_suffix(".retrieval.jsonl")


def manifest_path(path: Path) -> Path:
    """`answers.jsonl` -> `answers.manifest.json`."""
    return Path(path).with_suffix(".manifest.json")


def run_ask(questions_path: Path, output_path: Path, settings: Settings, *,
            client: LLMClient | None = None, answerer: Answerer | None = None,
            refresh: bool = False) -> AskReport:
    started = time.monotonic()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    questions = load_questions(Path(questions_path))
    engine = answerer or Answerer(settings, client=client, refresh=refresh)

    report = AskReport(
        questions=len(questions),
        model=engine.client.model,
        prompt_version=engine.builder.version,
        index_fingerprint=engine.retriever.fingerprint,
        questions_path=str(questions_path),
        answers_path=str(output_path),
        retrieval_path=str(sidecar_path(Path(output_path))),
        manifest_path=str(manifest_path(Path(output_path))),
        started_at=started_at,
    )

    rows: list[dict] = []
    retrieval_rows: list[dict] = []
    pages_delivered = 0
    pages_dropped = 0
    questions_with_dropped_pages = 0
    for item in questions:
        try:
            result = engine.answer(item["id"], item["question"])
        except Exception as exc:  # one failed question never aborts the run
            LOGGER.warning("%s failed: %s: %s", item["id"], type(exc).__name__, exc)
            report.failures.append(f"{item['id']}: {type(exc).__name__}: {exc}")
            report.failed += 1
            rows.append({"id": item["id"], "answer": "", "citations": [], "answerable": False})
            retrieval_rows.append({"id": item["id"], "query": item["question"],
                                   "pages": [], "chunks": []})
            report.per_question.append({"id": item["id"], "status": "failed",
                                        "seconds": 0.0, "tokens": 0, "cost_usd": None,
                                        "cached": False})
            continue

        rows.append(result.to_row())
        retrieval_rows.append({
            "id": item["id"],
            "query": item["question"],
            "pages": result.retrieved_pages,
            "chunks": [chunk_id for page in result.retrieved_pages
                       for chunk_id in page["chunk_ids"]],
            "retrieved_pages": result.retrieved_page_count,
            "dropped_pages": result.dropped_pages,
        })
        pages_delivered += len(result.retrieved_pages)
        pages_dropped += len(result.dropped_pages)
        questions_with_dropped_pages += 1 if result.dropped_pages else 0
        report.per_question.append({
            "id": result.question_id,
            "status": result.status,
            "seconds": round(result.seconds, 3),
            "tokens": result.prompt_tokens + result.output_tokens + result.thought_tokens,
            "cost_usd": result.cost_usd,
            "cached": result.cached,
        })
        _tally(report, result)

    report.seconds = time.monotonic() - started
    report.retrieval = {
        "top_pages": settings.rag.top_pages,
        "max_context_chars": settings.rag.max_context_chars,
        "window_blocks": settings.rag.window_blocks,
        "overlap_blocks": settings.rag.overlap_blocks,
        **engine.retriever.describe(),
    }
    report.retrieval_stats = {
        "pages_delivered": pages_delivered,
        "pages_dropped": pages_dropped,
        "questions_with_dropped_pages": questions_with_dropped_pages,
    }
    write_jsonl(Path(output_path), rows)
    write_jsonl(sidecar_path(Path(output_path)), retrieval_rows)
    write_json(manifest_path(Path(output_path)), report.to_dict())
    LOGGER.info("answers %s: %d question(s), %d answerable, %d refused, %d failed",
                output_path, report.questions, report.answerable, report.refused,
                report.failed)
    return report


def _tally(report: AskReport, result: AnswerResult) -> None:
    report.prompt_tokens += result.prompt_tokens
    report.output_tokens += result.output_tokens
    report.thought_tokens += result.thought_tokens
    report.cache_hit_tokens += result.cache_hit_tokens
    if result.cached:
        report.cached_answers += 1
    if result.cost_usd is not None:
        report.cost_usd = (report.cost_usd or 0.0) + result.cost_usd
    if result.status == "failed":
        report.failed += 1
        report.failures.append(f"{result.question_id}: {'; '.join(result.errors)}")
    else:
        report.answered += 1
    if result.answerable:
        report.answerable += 1
    else:
        report.refused += 1
    if result.status == "uncited":
        report.uncited += 1


__all__ = ["AskReport", "load_questions", "manifest_path", "run_ask", "sidecar_path"]
