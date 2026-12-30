"""Prompt and schema preparation for the LLM.

The prompt lives in `prompts/information_extraction.md` (editable without
touching code) and is split into named sections. This module:

* parses those sections,
* fills `{{SCHEMA}}` and `{{DOCUMENT}}`,
* derives a prompt version from the file contents (so the answer cache is
  invalidated whenever the prompt or the schema changes),
* converts `resume.schema.json` into the OpenAPI subset Gemini accepts as
  `responseSchema` (one uppercase `type`, `nullable`, no `additionalProperties`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from resume_intelligence.errors import ConfigurationError
from resume_intelligence.utils import read_json

_HEADING = re.compile(r"^##\s+(?P<title>.+?)\s*$", re.MULTILINE)

_TYPE_MAP = {
    "object": "OBJECT",
    "array": "ARRAY",
    "string": "STRING",
    "integer": "INTEGER",
    "number": "NUMBER",
    "boolean": "BOOLEAN",
}
_DROP_KEYS = frozenset({"$schema", "$id", "title", "additionalProperties", "examples", "default"})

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


def to_gemini_schema(node: object) -> object:
    """Translate JSON Schema into Gemini's responseSchema dialect."""
    if isinstance(node, list):
        return [to_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict = {}
    for key, value in node.items():
        if key in _DROP_KEYS or key == "type":
            continue
        out[key] = to_gemini_schema(value)

    raw_type = node.get("type")
    nullable = False
    if isinstance(raw_type, list):
        members = [member for member in raw_type if member != "null"]
        nullable = "null" in raw_type
        raw_type = members[0] if members else None
    if raw_type is not None:
        out["type"] = _TYPE_MAP.get(str(raw_type).lower(), str(raw_type).upper())
    if nullable:
        out["nullable"] = True

    properties = node.get("properties")
    if isinstance(properties, dict) and properties:
        out["propertyOrdering"] = list(properties)
    return out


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

    def response_schema(self) -> dict:
        return to_gemini_schema(copy.deepcopy(self._schema))  # type: ignore[return-value]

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
    "to_gemini_schema",
]
