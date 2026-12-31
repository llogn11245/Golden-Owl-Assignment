"""Prompt and schema preparation for the LLM.

The prompt lives in `prompts/information_extraction.md` (editable without
touching code) and is split into named sections. This module:

* parses those sections,
* fills `{{SCHEMA}}` and `{{DOCUMENT}}`,
* derives a prompt version from the file contents (so the answer cache is
  invalidated whenever the prompt or the schema changes).

The JSON schema is embedded in the prompt text itself: DeepSeek's JSON mode does
not accept a response schema, so the contract is enforced afterwards by
`schema_validator` instead of by the API.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from resume_intelligence.errors import ConfigurationError
from resume_intelligence.utils import read_json

_HEADING = re.compile(r"^##\s+(?P<title>.+?)\s*$", re.MULTILINE)

REPAIR_INSTRUCTION = """Your previous answer was rejected.

Validation errors:
{errors}

Previous answer:
{previous}

Return a corrected JSON object for the SAME document. Use null / [] when a value
is missing, keep every value you can still support with the document text, and do
not add keys that are not in the schema."""


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    version: str


def parse_sections(markdown: str) -> dict[str, str]:
    """Split a markdown file into `## heading -> body` (headings kept out)."""
    matches = list(_HEADING.finditer(markdown))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        sections[match.group("title").strip()] = markdown[match.end():end].strip()
    return sections


class PromptBuilder:
    """Loads the markdown prompt and renders it for one document."""

    def __init__(self, template_path: Path, schema_path: Path):
        self.template_path = Path(template_path)
        self.schema_path = Path(schema_path)
        self._sections = self._load_sections()
        self._schema = read_json(self.schema_path)
        self.version = self._version()

    def _load_sections(self) -> dict[str, str]:
        if not self.template_path.is_file():
            raise ConfigurationError(f"prompt file not found: {self.template_path}")
        sections = parse_sections(self.template_path.read_text(encoding="utf-8"))
        missing = {"System instruction", "Target schema", "Document"} - set(sections)
        if missing:
            raise ConfigurationError(
                f"{self.template_path.name} is missing section(s): {', '.join(sorted(missing))}"
            )
        return sections

    def _version(self) -> str:
        digest = hashlib.sha1()
        digest.update(self.template_path.read_bytes())
        digest.update(self.schema_path.read_bytes())
        return digest.hexdigest()[:10]

    @property
    def system(self) -> str:
        return self._sections["System instruction"]

    @property
    def schema(self) -> dict:
        return self._schema

    def _user(self, document_text: str) -> str:
        schema_json = json.dumps(self._schema, ensure_ascii=False, indent=1)
        target = self._sections["Target schema"].replace("{{SCHEMA}}", schema_json)
        body = self._sections["Document"].replace("{{DOCUMENT}}", document_text.strip())
        return f"{target}\n\n{body}"

    def build(self, document_text: str) -> Prompt:
        return Prompt(system=self.system, user=self._user(document_text), version=self.version)

    def build_repair(self, document_text: str, errors: list[str], previous: str) -> Prompt:
        base = self._user(document_text)
        repair = REPAIR_INSTRUCTION.format(
            errors="\n".join(f"- {error}" for error in errors) or "- unknown",
            previous=(previous or "").strip()[:4000],
        )
        return Prompt(system=self.system, user=f"{base}\n\n{repair}", version=self.version)


__all__ = [
    "Prompt",
    "PromptBuilder",
    "parse_sections",
]
