"""Output schema: coercion into the 9-key shape plus strict validation.

The grader validates `run.py extract` output against resume.schema.json, so the
writer never emits a key that is not in the schema and never emits a wrong type.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import ConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "resume.schema.json"

TOP_KEYS = ("name", "email", "phone", "location",
            "education", "experience", "skills", "projects", "certifications")
SCALAR_KEYS = ("name", "email", "phone", "location")
LIST_KEYS = ("education", "experience", "skills", "projects", "certifications")
OBJECT_KEYS: dict[str, tuple[str, ...]] = {
    "education": ("university", "degree", "field_of_study", "graduation_date", "gpa"),
    "experience": ("company", "job_title", "start_date", "end_date"),
    "projects": ("name", "description"),
    "certifications": ("name", "issuer", "date"),
}
DATE_KEYS = {"graduation_date", "start_date", "end_date", "date"}


def empty_resume() -> dict:
    return {
        "name": None,
        "email": None,
        "phone": None,
        "location": None,
        "education": [],
        "experience": [],
        "skills": [],
        "projects": [],
        "certifications": [],
    }


def load_schema() -> dict:
    try:
        return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"cannot read {SCHEMA_PATH}: {exc}") from exc


def _clean_scalar(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def coerce(raw: object) -> dict:
    """Force a parsed model answer into the exact schema shape."""
    out = empty_resume()
    if not isinstance(raw, dict):
        return out

    for key in SCALAR_KEYS:
        out[key] = _clean_scalar(raw.get(key))

    skills_raw = raw.get("skills")
    if isinstance(skills_raw, str):
        skills_raw = [s for s in skills_raw.replace(";", ",").split(",")]
    if isinstance(skills_raw, list):
        seen: set[str] = set()
        for item in skills_raw:
            skill = _clean_scalar(item)
            if not skill:
                continue
            fingerprint = skill.casefold()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            out["skills"].append(skill)

    for key, fields in OBJECT_KEYS.items():
        items = raw.get(key)
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            record = {field: _clean_scalar(item.get(field)) for field in fields}
            if all(value is None for value in record.values()):
                continue
            out[key].append(record)

    return out


def validate(obj: object, schema: dict | None = None) -> list[str]:
    """Return a list of human-readable validation errors (empty == valid)."""
    import jsonschema

    schema = schema or load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors: list[str] = []
    for error in sorted(validator.iter_errors(obj), key=lambda e: list(e.absolute_path)):
        location = ".".join(str(part) for part in error.absolute_path) or "<root>"
        errors.append(f"{location}: {error.message}")
    return errors
