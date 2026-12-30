"""Text normalisation shared by post-processing and evaluation.

The dataset is synthetic but the *input* is degraded (scan, JPEG, OCR), so
comparisons happen on a normalised form: accents folded, case folded,
punctuation collapsed. Dates are canonicalised separately.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_PRESENT = {"present", "current", "now", "today", "present day", "ongoing"}


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def norm_str(value: object) -> str:
    """Casefold, fold accents, drop punctuation, collapse whitespace."""
    if value is None:
        return ""
    text = strip_accents(str(value)).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return collapse_ws(text)


def norm_email(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().casefold()


def norm_phone(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\D", "", str(value))


def phones_equal(a: object, b: object) -> bool:
    """Digits-only comparison; one being a suffix of the other (extension)."""
    pa, pb = norm_phone(a), norm_phone(b)
    if not pa or not pb:
        return False
    if pa == pb:
        return True
    short, long = (pa, pb) if len(pa) <= len(pb) else (pb, pa)
    return len(short) >= 7 and long.endswith(short)


def norm_date(value: object) -> str | None:
    """Canonicalise a date to 'present', 'YYYY-MM' or 'YYYY' (None if unknown)."""
    if value is None:
        return None
    text = collapse_ws(str(value))
    if not text:
        return None
    low = text.casefold().strip(" .,;")
    if low in _PRESENT:
        return "present"

    year_m = re.search(r"(19|20)\d{2}", text)
    if not year_m:
        return None
    year = int(year_m.group(0))

    month: int | None = None
    # YYYY-MM / YYYY/MM / YYYY.MM
    m = re.search(r"(19|20)\d{2}\s*[-/.]\s*(\d{1,2})\b", text)
    if m and 1 <= int(m.group(2)) <= 12:
        month = int(m.group(2))
    if month is None:
        # MM/YYYY
        m = re.search(r"\b(\d{1,2})\s*[-/.]\s*((19|20)\d{2})", text)
        if m and 1 <= int(m.group(1)) <= 12:
            month = int(m.group(1))
    if month is None:
        for token in re.split(r"[^A-Za-z]+", text):
            if token and token.casefold() in _MONTHS:
                month = _MONTHS[token.casefold()]
                break
    return f"{year:04d}-{month:02d}" if month else f"{year:04d}"


def dates_equal(a: object, b: object) -> bool:
    """Compare dates; a year-only value matches the year of a YYYY-MM value."""
    na, nb = norm_date(a), norm_date(b)
    if na is None or nb is None:
        return na == nb
    if na == nb:
        return True
    if len(na) == 4 or len(nb) == 4:
        return na[:4] == nb[:4]
    return False


def ratio(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def values_equal(field: str, a: object, b: object, fuzzy: float = 0.90) -> bool:
    """Field-aware equality used by the evaluator."""
    if a is None or b is None:
        return a is None and b is None
    if field in {"start_date", "end_date", "graduation_date", "date"}:
        return dates_equal(a, b)
    if field == "phone":
        return phones_equal(a, b)
    if field == "email":
        return norm_email(a) == norm_email(b)
    na, nb = norm_str(a), norm_str(b)
    if na == nb:
        return True
    if field == "gpa":
        # "3.4" vs "3.40" / "3,40"
        fa = re.sub(r"[^0-9.]", "", str(a).replace(",", "."))
        fb = re.sub(r"[^0-9.]", "", str(b).replace(",", "."))
        try:
            return abs(float(fa) - float(fb)) < 1e-6
        except ValueError:
            return False
    return ratio(na, nb) >= fuzzy
