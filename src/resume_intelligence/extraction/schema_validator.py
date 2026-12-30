"""Keep model output inside `resume.schema.json`.

Two deterministic steps, no semantics:

* `normalize()` coerces the shape (missing key -> null/[], strings trimmed,
  duplicates removed, unknown keys dropped) so a nearly-correct answer is not
  thrown away;
* `validate()` runs the real JSON Schema validator and returns human-readable
  errors, which are fed back to the model in the repair prompt.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match

from resume_intelligence.utils import read_json

_WHITESPACE = re.compile(r"\s+")
_NUMBER = (int, float)


@lru_cache(maxsize=4)
def load_schema(path: str) -> dict:
    return read_json(Path(path))


def _scalar(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = _WHITESPACE.sub(" ", value).strip()
        return cleaned or None
    if isinstance(value, _NUMBER):
        text = str(value)
        return text if text else None
    if isinstance(value, bool):
        return "true" if value else "false"
    return None


def _string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        parts = re.split(r"[,\n;]+", value)
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in parts:
        text = _scalar(part)
        if not text:
            continue
        fingerprint = text.casefold()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        items.append(text)
    return items


def _object_list(value: object, properties: dict) -> list[dict]:
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    records: list[dict] = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        record = {name: _scalar(entry.get(name)) for name in properties}
        if any(item is not None for item in record.values()):
            records.append(record)
    return records


def normalize(payload: dict | None, schema: dict) -> dict:
    """Force a model answer into the schema's shape without inventing content."""
    payload = payload if isinstance(payload, dict) else {}
    properties: dict = schema.get("properties", {})
    result: dict = {}
    for name, definition in properties.items():
        raw = payload.get(name)
        if definition.get("type") == "array":
            items = definition.get("items") or {}
            if items.get("type") == "object":
                result[name] = _object_list(raw, items.get("properties", {}))
            else:
                result[name] = _string_list(raw)
        else:
            result[name] = _scalar(raw)
    return result


def _format_error(error) -> str:
    location = ".".join(str(part) for part in error.absolute_path) or "root"
    return f"{location}: {error.message}"


def validate(payload: dict, schema_path: Path | str) -> list[str]:
    """Schema errors as readable strings; an empty list means valid."""
    schema = load_schema(str(schema_path))
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda error: list(error.absolute_path))
    if not errors:
        return []
    primary = best_match(errors)
    messages = [_format_error(primary)] if primary is not None else []
    for error in errors:
        message = _format_error(error)
        if message not in messages:
            messages.append(message)
    return messages[:10]


def validate_and_normalize(payload: dict | None, schema_path: Path | str) -> tuple[dict, list[str]]:
    schema = load_schema(str(schema_path))
    normalized = normalize(payload, schema)
    return normalized, validate(normalized, schema_path)


__all__ = ["load_schema", "normalize", "validate", "validate_and_normalize"]
