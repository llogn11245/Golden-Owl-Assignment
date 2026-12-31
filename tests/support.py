"""Shared fixtures for the tests: a valid resume, a fake LLM and temp settings."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from resume_intelligence.config import Settings, load_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "dataset" / "resumes"
SCHEMA_PATH = REPO_ROOT / "resume.schema.json"

SYNTHETIC_RESUME = {
    "name": "Jane Doe",
    "email": "jane.doe@example.com",
    "phone": "(555)123-4567",
    "location": "Berlin, Germany",
    "education": [
        {
            "university": "Technical University of Berlin",
            "degree": "M.Sc.",
            "field_of_study": "Computer Science",
            "graduation_date": "2021",
            "gpa": "3.7",
        }
    ],
    "experience": [
        {
            "company": "Acme GmbH",
            "job_title": "Backend Engineer",
            "start_date": "2021-04",
            "end_date": "Present",
        }
    ],
    "skills": ["Python", "SQL", "Docker"],
    "projects": [
        {"name": "Chat Service", "description": "Real-time chat built with Go and Redis."},
    ],
    "certifications": [
        {"name": "AWS Solutions Architect", "issuer": "Amazon", "date": "2022"},
    ],
}


def make_settings(tmp_dir: Path) -> Settings:
    """Repo config with all generated files redirected into `tmp_dir`.

    Retrieval is pinned to the BM25 baseline here: these are unit tests of the
    pipeline wiring, and they must not change behaviour when `config.yaml` is
    switched to an experiment mode that needs a dense index.
    """
    settings = load_settings()
    rag = replace(settings.rag, retrieval="bm25")
    return replace(settings, paths=settings.paths.for_output(tmp_dir), rag=rag)


def find_source(input_type: str):
    """First corpus resume of a given input type, or None when absent."""
    from resume_intelligence.ingestion import discover

    if not DATASET.is_dir():
        return None
    settings = load_settings()
    for source in discover(DATASET, settings):
        if source.input_type == input_type:
            return source
    return None


class FakeLLM:
    """Stands in for `LLMClient`: no network, deterministic answers."""

    def __init__(self, answers: Iterable[str | dict], cost_per_call: float | None = None):
        self.answers = list(answers)
        self.calls = 0
        self.model = "fake-model"
        self.cost_per_call = cost_per_call
        self.prompts: list[str] = []

    def _answer(self) -> str:
        if not self.answers:
            raise AssertionError("FakeLLM ran out of answers")
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        return answer if isinstance(answer, str) else json.dumps(answer)

    def generate(self, system_instruction: str, prompt: str):
        from resume_intelligence.extraction.llm_client import LLMResponse

        text = self._answer()
        self.calls += 1
        self.prompts.append(prompt)
        return LLMResponse(text=text, model=self.model, prompt_tokens=100,
                           output_tokens=50, cache_hit_tokens=10, seconds=0.0,
                           cost_usd=self.cost_per_call)


def copy_text_pdf(target_dir: Path, resume_id: str = "cv_test") -> Path:
    """One real text PDF in a folder layout, for ingestion/pipeline tests."""
    import shutil

    source = find_source("text_pdf")
    if source is None:
        raise FileNotFoundError("dataset/resumes has no text PDF")
    folder = target_dir / resume_id
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(source.primary, folder / "resume.pdf")
    return folder
