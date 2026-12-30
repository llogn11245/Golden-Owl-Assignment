"""Turn raw model output into a Python object.

The model is asked for bare JSON, but a real run still sees fenced blocks,
leading prose, trailing commentary and the occasional trailing comma. Parsing is
deterministic and has no opinion about the content: it returns whatever object it
found, and `schema_validator` decides whether that object is acceptable.
"""
from __future__ import annotations

import json
import re

from resume_intelligence.errors import ExtractionError

_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(?P<body>.*?)\n?\s*```\s*$", re.DOTALL)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _braced(text: str) -> str:
    """The widest {...} span, used when the answer is wrapped in prose."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else ""


def parse_json_object(text: str) -> dict | None:
    """Best-effort JSON object from a model answer, or None."""
    if not text or not text.strip():
        return None

    candidates: list[str] = []
    stripped = text.strip()
    fence = _FENCE.match(stripped)
    if fence:
        candidates.append(fence.group("body").strip())
    candidates.append(stripped)
    braced = _braced(stripped)
    if braced:
        candidates.append(braced)

    for candidate in candidates:
        for variant in (candidate, _TRAILING_COMMA.sub(r"\1", candidate)):
            try:
                parsed = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def parse_or_raise(text: str) -> dict:
    parsed = parse_json_object(text)
    if parsed is None:
        raise ExtractionError("the model answer did not contain a JSON object")
    return parsed


__all__ = ["parse_json_object", "parse_or_raise"]
