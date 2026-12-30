"""Post-processing: canonical dates, de-duplication, grounding.

The LLM decides *what* the values are; this layer only makes them consistent
and drops values that cannot be found in the source text.
"""
from __future__ import annotations

from .config import Config
from .schema import DATE_KEYS, OBJECT_KEYS, SCALAR_KEYS
from .textutil import norm_date, norm_phone, norm_str


def canonical_date(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    low = text.casefold()
    if "present" in low or "current" in low or "ongoing" in low:
        return "Present"
    canonical = norm_date(text)
    return canonical if canonical else text


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _grounded(value: str, field: str, text_norm: str, text_digits: str) -> bool:
    """True when the value (or every meaningful token of it) occurs on the page."""
    if field in DATE_KEYS:
        return True  # dates are rewritten to a canonical form
    if field == "phone":
        digits = norm_phone(value)
        if not digits:
            return False
        return digits in text_digits or digits[-10:] in text_digits
    needle = norm_str(value)
    if not needle:
        return False
    if needle in text_norm:
        return True
    # punctuation-insensitive match: "99.9%" -> "999", "50k+" -> "50k"
    compact_value = needle.replace(" ", "")
    compact_text = text_norm.replace(" ", "")
    if compact_value and compact_value in compact_text:
        return True
    tokens = [t for t in needle.split() if len(t) >= 3]
    if not tokens:
        return False
    hits = sum(1 for token in tokens if token in text_norm)
    return hits / len(tokens) >= 0.8


def postprocess(raw: dict, source_text: str, cfg: Config) -> tuple[dict, dict]:
    """Canonicalise dates, de-duplicate, then drop ungrounded values."""
    text_norm = norm_str(source_text)
    text_digits = _digits(source_text)
    report: dict = {"dropped": [], "deduped": 0, "dates_canonicalised": 0}
    out = {key: raw.get(key) for key in list(SCALAR_KEYS) + list(OBJECT_KEYS) + ["skills"]}

    # --- dates ------------------------------------------------------------ #
    for key, fields in OBJECT_KEYS.items():
        for index, item in enumerate(out.get(key) or []):
            for field in fields:
                if field not in DATE_KEYS:
                    continue
                before = item.get(field)
                after = canonical_date(before)
                if after != before:
                    report["dates_canonicalised"] += 1
                item[field] = after

    # --- de-duplication --------------------------------------------------- #
    for key in OBJECT_KEYS:
        items = out.get(key) or []
        unique: list[dict] = []
        seen: set[tuple] = set()
        for item in items:
            fingerprint = tuple(norm_str(item.get(field)) for field in OBJECT_KEYS[key])
            if fingerprint in seen:
                report["deduped"] += 1
                continue
            seen.add(fingerprint)
            unique.append(item)
        out[key] = unique

    skills = out.get("skills") or []
    unique_skills: list[str] = []
    seen_skills: set[str] = set()
    for skill in skills:
        fingerprint = norm_str(skill)
        if not fingerprint or fingerprint in seen_skills:
            report["deduped"] += 1
            continue
        seen_skills.add(fingerprint)
        unique_skills.append(skill)
    out["skills"] = unique_skills

    # --- grounding -------------------------------------------------------- #
    for field in SCALAR_KEYS:
        value = out.get(field)
        if value is None or field not in cfg.postprocess.ground_fields:
            continue
        if not _grounded(value, field, text_norm, text_digits):
            report["dropped"].append({"path": field, "value": value, "reason": "not grounded"})
            out[field] = None

    for key, fields in OBJECT_KEYS.items():
        if key not in cfg.postprocess.ground_fields:
            continue
        for index, item in enumerate(out.get(key) or []):
            for field in fields:
                value = item.get(field)
                if value is None:
                    continue
                if not _grounded(value, field, text_norm, text_digits):
                    report["dropped"].append(
                        {"path": f"{key}[{index}].{field}", "value": value, "reason": "not grounded"}
                    )
                    item[field] = None
            if all(item.get(field) is None for field in fields):
                report["dropped"].append(
                    {"path": f"{key}[{index}]", "value": "empty record", "reason": "all fields dropped"}
                )

    for key in OBJECT_KEYS:
        out[key] = [item for item in out.get(key) or []
                    if any(item.get(field) is not None for field in OBJECT_KEYS[key])]

    if cfg.postprocess.ground_skills:
        kept = []
        for skill in out.get("skills") or []:
            if _grounded(skill, "skill", text_norm, text_digits):
                kept.append(skill)
            else:
                report["dropped"].append({"path": "skills", "value": skill, "reason": "not grounded"})
        out["skills"] = kept

    return out, report
