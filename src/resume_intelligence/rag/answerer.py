"""Turn retrieved chunks + a question into a verified answer.

Trust boundary: the model returns prose and chunk ids, nothing else. The citation
metadata (`resume_id`, `page`, `quote`) is rebuilt here from the chunk the id
resolves to inside *this* retrieval, so a hallucinated id can only be dropped, never
turned into a fake source. Only verbatim page-text chunks are citable.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence.config import Settings
from resume_intelligence.errors import ConfigurationError
from resume_intelligence.extraction.information_extractor import AnswerCache
from resume_intelligence.extraction.llm_client import LLMClient, LLMResponse
from resume_intelligence.extraction.output_parser import parse_json_object
from resume_intelligence.extraction.prompt_builder import parse_sections
from resume_intelligence.rag.chunker import Chunk
from resume_intelligence.rag.indexer import INDEX_FILE
from resume_intelligence.rag.retriever import PageGroup, Retriever
from resume_intelligence.utils import get_logger

LOGGER = get_logger("rag.answer")

REPAIR_INSTRUCTION = """Your previous reply was not valid JSON in the required shape.

Reply rejected: {errors}

Previous reply:
{previous}

Return one JSON object with exactly the keys `answerable` (boolean), `answer`
(string) and `citations` (array of chunk ids taken verbatim from the context
brackets). Answer only from the context above."""

MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class AnswerPrompt:
    system: str
    user: str
    version: str


class AnswerPromptBuilder:
    """Renders `prompts/answer_question.md`; its sha1 is the prompt version."""

    REQUIRED = ("System instruction", "Candidate roster", "Evidence", "Question")

    def __init__(self, template_path: Path):
        self.template_path = Path(template_path)
        if not self.template_path.is_file():
            raise ConfigurationError(f"prompt file not found: {self.template_path}")
        self._sections = parse_sections(self.template_path.read_text(encoding="utf-8"))
        missing = set(self.REQUIRED) - set(self._sections)
        if missing:
            raise ConfigurationError(
                f"{self.template_path.name} is missing section(s): {', '.join(sorted(missing))}"
            )
        self.version = hashlib.sha1(self.template_path.read_bytes()).hexdigest()[:10]

    @property
    def system(self) -> str:
        return self._sections["System instruction"]

    @staticmethod
    def render_roster(roster: list[dict]) -> str:
        if not roster:
            return "(no candidate metadata available; answer from the evidence alone)"
        lines = []
        for entry in roster:
            name = entry.get("name") or "unknown name"
            email = entry.get("email")
            suffix = f" ({email})" if email else ""
            lines.append(f"- {entry.get('resume_id')}: {name}{suffix}")
        return "\n".join(lines)

    @staticmethod
    def render_context(groups: list[PageGroup],
                       max_chars: int) -> tuple[str, list[PageGroup], int]:
        """Evidence blocks by chunk id, best page first, whole pages only.

        A page is either included completely or not at all: half a page of a
        comparison candidate is worse than one candidate fewer, because the model
        would answer about the candidate it can only half see.
        """
        blocks: list[str] = []
        used_groups: list[PageGroup] = []
        used = 0
        for group in groups:
            rendered = [
                f"[{chunk.chunk_id}] resume={chunk.resume_id} page={chunk.page}\n{chunk.text}"
                for chunk in group.chunks
            ]
            size = sum(len(block) for block in rendered)
            if used_groups and used + size > max_chars:
                break
            blocks.extend(rendered)
            used_groups.append(group)
            used += size
        dropped = sum(len(group.chunks) for group in groups[len(used_groups):])
        return "\n\n".join(blocks) or "(no evidence retrieved)", used_groups, dropped

    def build(self, roster: list[dict], groups: list[PageGroup], question: str,
              max_context_chars: int) -> tuple[AnswerPrompt, list[PageGroup], int]:
        context, used_groups, dropped = self.render_context(groups, max_context_chars)
        user = "\n\n".join([
            self._sections["Candidate roster"].replace(
                "{{ROSTER}}", self.render_roster(roster)),
            self._sections["Evidence"].replace("{{CONTEXT}}", context),
            self._sections["Question"].replace("{{QUESTION}}", question.strip()),
        ])
        return (AnswerPrompt(system=self.system, user=user, version=self.version),
                used_groups, dropped)


@dataclass
class AnswerResult:
    question_id: str
    question: str
    answer: str = ""
    answerable: bool = False
    citations: list[dict] = field(default_factory=list)
    retrieved_pages: list[dict] = field(default_factory=list)
    status: str = "ok"                    # ok | uncited | invalid | failed
    errors: list[str] = field(default_factory=list)
    dropped_citations: list[str] = field(default_factory=list)
    dropped_context: int = 0              # chunks of pages cut by the context budget
    retrieved_page_count: int = 0         # pages the retriever ranked for this question
    dropped_pages: list[str] = field(default_factory=list)  # ranked but never shown
    attempts: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cache_hit_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False
    model: str = ""
    prompt_version: str = ""

    def to_row(self) -> dict:
        """The answer line contract: id, answer, citations, answerable."""
        return {
            "id": self.question_id,
            "answer": self.answer,
            "citations": [{"resume_id": citation["resume_id"],
                           "page": citation["page"],
                           "quote": citation["quote"]}
                          for citation in self.citations],
            "answerable": self.answerable,
        }


def _citation_ids(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    seen: set[str] = set()
    ids: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        candidate = item.strip().strip("[]").strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            ids.append(candidate)
    return ids


def verify_citations(raw_ids: list[str], chunks: list[Chunk]) -> tuple[list[dict], list[str]]:
    """Resolve model-supplied ids against this retrieval; metadata comes from the chunk."""
    by_id: dict[str, Chunk] = {chunk.chunk_id: chunk for chunk in chunks}
    citations: list[dict] = []
    dropped: list[str] = []
    for chunk_id in raw_ids:
        chunk = by_id.get(chunk_id)
        if chunk is None or not chunk.citable:
            dropped.append(chunk_id)
            continue
        citations.append({
            "chunk_id": chunk.chunk_id,
            "resume_id": chunk.resume_id,
            "page": chunk.page,
            "quote": chunk.text,          # verbatim by construction
        })
    return citations, dropped


class Answerer:
    """Retrieve, ask, then rebuild and check the citations in Python."""

    def __init__(self, settings: Settings, client: LLMClient | None = None,
                 refresh: bool = False):
        self.settings = settings
        self.builder = AnswerPromptBuilder(settings.paths.prompt_qa)
        self.client = client or LLMClient(settings.llm)
        self.retriever = Retriever.load(settings.paths.index / INDEX_FILE, settings)
        self.cache = AnswerCache(
            None if refresh else settings.paths.qa_cache,
            model=self.client.model,
            prompt_version=self.builder.version,
        )

    # -- model call -------------------------------------------------------- #
    def _call(self, prompt: AnswerPrompt) -> LLMResponse:
        key = f"{hashlib.sha1(prompt.user.encode('utf-8')).hexdigest()}"
        cached = self.cache.get(key)
        if cached is not None:
            LOGGER.debug("qa cache hit: %s", key)
            return cached
        response = self.client.generate(system_instruction=prompt.system, prompt=prompt.user)
        self.cache.put(key, response)
        return response

    # -- one question ------------------------------------------------------ #
    def answer(self, question_id: str, question: str) -> AnswerResult:
        started = time.monotonic()
        groups = self.retriever.search_pages(question, self.settings.rag.top_pages)
        prompt, used_groups, dropped_context = self.builder.build(
            self.retriever.roster, groups, question, self.settings.rag.max_context_chars)
        chunks = [chunk for group in used_groups for chunk in group.chunks]
        result = AnswerResult(
            question_id=question_id,
            question=question,
            retrieved_pages=[group.to_dict() for group in used_groups],
            dropped_context=dropped_context,
            retrieved_page_count=len(groups),
            dropped_pages=[f"{group.resume_id}:p{group.page}"
                           for group in groups[len(used_groups):]],
            model=self.client.model,
            prompt_version=self.builder.version,
        )

        user = prompt.user
        payload: dict | None = None
        errors: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            result.attempts = attempt
            try:
                response = self._call(AnswerPrompt(prompt.system, user, prompt.version))
            except Exception as exc:  # transport or auth problem: this question only
                errors.append(f"{type(exc).__name__}: {exc}")
                break
            result.prompt_tokens += response.prompt_tokens
            result.output_tokens += response.output_tokens
            result.thought_tokens += response.thought_tokens
            result.cache_hit_tokens += response.cache_hit_tokens
            result.cached = result.cached or response.cached
            if response.cost_usd is not None:
                result.cost_usd = (result.cost_usd or 0.0) + response.cost_usd
            parsed = parse_json_object(response.text)
            if parsed is None:
                errors.append("unparsable model answer: no JSON object found")
                user = f"{prompt.user}\n\n" + REPAIR_INSTRUCTION.format(
                    errors=errors[-1], previous=response.text.strip()[:2000])
                continue
            payload = parsed
            break

        result.seconds = time.monotonic() - started

        if payload is None:
            result.status = "failed"
            result.errors = errors or ["no answer from the model"]
            LOGGER.warning("%s failed: %s", question_id, result.errors[-1])
            return result

        answer = payload.get("answer")
        result.answer = answer.strip() if isinstance(answer, str) else ""
        result.answerable = payload.get("answerable") is True

        citations, dropped = verify_citations(_citation_ids(payload.get("citations")), chunks)
        result.dropped_citations = dropped
        result.citations = citations if result.answerable else []
        if dropped:
            LOGGER.debug("%s: dropped %d unresolvable citation(s)", question_id, len(dropped))
        if result.answerable and not citations:
            result.status = "uncited"
            result.errors = ["answer claims support but cites no retrieved chunk"]
        if not result.answer:
            result.status = "invalid" if result.answerable else "ok"
            result.errors = result.errors or ["empty answer text"]
        return result


__all__ = [
    "AnswerPrompt",
    "AnswerPromptBuilder",
    "AnswerResult",
    "Answerer",
    "verify_citations",
]
