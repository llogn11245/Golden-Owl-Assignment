"""Field-level precision / recall / F1 for the resume schema.

Counting rules (identical for every field, so the numbers are comparable):

* ground truth `null`/`[]` is never a positive: predicting a value where the label
  has none is a false positive, predicting `null` there is a true negative and is
  not counted (it must not inflate precision);
* a wrong non-null value is both a false positive and a false negative;
* list-of-object fields are paired with optimal assignment (Hungarian) on a
  weighted field similarity; paired records are compared field by field, an
  unmatched ground-truth record contributes a false negative per non-null field
  and an unmatched prediction a false positive per non-null field;
* `skills` is treated as a set: every prediction is paired with at most one label
  skill, duplicates in the label are collapsed.

Two documented leniencies exist and both are re-scored in `strict` mode:

1. `degree` matches when one normalised string is a prefix of the other, because
   labels sometimes keep the subject ("M.S.N., Nursing Leadership") while the
   resume states only the award ("M.S.N.");
2. a date matches when both state the same year and either side omits the month.

`evaluation/` is never imported by the inference path.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from resume_intelligence.evaluation.object_matching import (
    best_assignment,
    normalize_text,
    similarity,
)

SCALAR_FIELDS = ("name", "email", "phone", "location")
OBJECT_FIELDS: dict[str, tuple[str, ...]] = {
    "education": ("university", "degree", "field_of_study", "graduation_date", "gpa"),
    "experience": ("company", "job_title", "start_date", "end_date"),
    "projects": ("name", "description"),
    "certifications": ("name", "issuer", "date"),
}
LIST_FIELDS = ("skills",)
SECTIONS = SCALAR_FIELDS + tuple(OBJECT_FIELDS) + LIST_FIELDS

DATE_FIELDS = {
    "education.graduation_date",
    "experience.start_date",
    "experience.end_date",
    "certifications.date",
}
EXACT_FIELDS = {"email"}

# Identity fields carry more weight when pairing two records of the same section.
OBJECT_WEIGHTS: dict[str, dict[str, float]] = {
    "education": {"university": 2.0, "degree": 1.5, "field_of_study": 1.0,
                  "graduation_date": 1.0, "gpa": 0.5},
    "experience": {"company": 2.0, "job_title": 1.5, "start_date": 1.0, "end_date": 1.0},
    "projects": {"name": 2.0, "description": 1.0},
    "certifications": {"name": 2.0, "issuer": 1.0, "date": 1.0},
}

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_PRESENT = {"present", "current", "now", "ongoing", "today"}
_YEAR = re.compile(r"\b(19|20)\d{2}\b")
_MONTH_NUMBER = re.compile(r"\b(0?[1-9]|1[0-2])\b")
_EXTENSION = re.compile(r"(?:x|ext\.?|extn\.?|extension)\s*(\d{1,6})\s*$", re.IGNORECASE)


def _is_empty(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


# --------------------------------------------------------------------------- #
# per-type comparisons
# --------------------------------------------------------------------------- #
def _phone_key(value: str) -> tuple[str, str]:
    """(national digits, extension) of a phone number, punctuation-free."""
    text = normalize_text(value)
    extension = ""
    match = _EXTENSION.search(text)
    if match:
        extension = match.group(1)
        text = text[: match.start()]
    digits = re.sub(r"\D", "", text)
    return digits, extension


def _date_parts(value: str) -> tuple[int, int] | tuple[str, int] | None:
    text = normalize_text(value)
    if not text:
        return None
    if text in _PRESENT or set(text.split()) & _PRESENT:
        return ("present", 0)
    year_match = _YEAR.search(text)
    if not year_match:
        return None
    year = int(year_match.group())
    remainder = text[: year_match.start()] + " " + text[year_match.end():]
    month = 0
    for name, number in _MONTHS.items():
        if re.search(rf"\b{name}\b", remainder):
            month = number
            break
    if not month:
        numeric = _MONTH_NUMBER.search(remainder)
        if numeric:
            month = int(numeric.group())
    return (year, month)


def date_similarity(left: object, right: object) -> float:
    a, b = _date_parts(str(left)), _date_parts(str(right))
    if a is None or b is None:
        return 0.0
    if a[0] == "present" or b[0] == "present":
        return 1.0 if a[0] == b[0] else 0.0
    if a[0] != b[0]:
        return 0.0
    if a[1] and b[1] and a[1] != b[1]:
        return 0.0
    return 1.0


def field_similarity(field_name: str, ground_truth: object, prediction: object,
                     *, strict: bool = False) -> float:
    """Similarity of one field value; 1.0 when they are acceptable equal.

    `field_name` is either a leaf name ("university") or a qualified name
    ("education.university"); the leaf decides how the two values are compared.
    """
    if _is_empty(ground_truth) or _is_empty(prediction):
        return 0.0
    gt_text, pred_text = str(ground_truth), str(prediction)
    leaf = field_name.rsplit(".", 1)[-1]

    if leaf in {"graduation_date", "start_date", "end_date", "date"}:
        return date_similarity(gt_text, pred_text)
    if leaf == "email":
        return 1.0 if gt_text.strip().casefold() == pred_text.strip().casefold() else 0.0
    if leaf == "phone":
        gt_key, pred_key = _phone_key(gt_text), _phone_key(pred_text)
        if gt_key[0] and gt_key[0] == pred_key[0]:
            return 1.0
        return similarity(gt_text, pred_text)
    if leaf == "degree":
        if not strict:
            gt_norm, pred_norm = normalize_text(gt_text), normalize_text(pred_text)
            if gt_norm and pred_norm:
                shorter, longer = sorted((gt_norm, pred_norm), key=len)
                if longer.startswith(shorter):
                    return 1.0
        return similarity(gt_text, pred_text, allow_containment=not strict)
    return similarity(gt_text, pred_text)


# --------------------------------------------------------------------------- #
# counters
# --------------------------------------------------------------------------- #
@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def support(self) -> int:
        return self.tp + self.fn

    @property
    def precision(self) -> float:
        denominator = self.tp + self.fp
        return self.tp / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.tp + self.fn
        return self.tp / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def as_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "support": self.support,
        }


@dataclass
class ResumeScore:
    resume_id: str
    fields: dict[str, Counts] = field(default_factory=dict)
    objects: dict[str, Counts] = field(default_factory=dict)
    mismatches: list[dict] = field(default_factory=list)


def _record(sink: list[dict] | None, name: str, kind: str, ground_truth: object,
            prediction: object, score: float | None = None) -> None:
    """Keep one concrete difference so the report can quote real failures."""
    if sink is None:
        return
    sink.append({
        "field": name,
        "kind": kind,                      # extra | missing | wrong
        "expected": ground_truth,
        "predicted": prediction,
        "similarity": None if score is None else round(score, 3),
    })


def _count_pair(counters: dict[str, Counts], name: str, ground_truth: object,
                prediction: object, threshold: float, strict: bool,
                sink: list[dict] | None = None) -> None:
    counter = counters.setdefault(name, Counts())
    if _is_empty(ground_truth):
        if not _is_empty(prediction):
            counter.fp += 1
            _record(sink, name, "extra", ground_truth, prediction)
        return
    if _is_empty(prediction):
        counter.fn += 1
        _record(sink, name, "missing", ground_truth, prediction)
        return
    value = field_similarity(name, ground_truth, prediction, strict=strict)
    if value >= threshold:
        counter.tp += 1
    else:
        counter.fp += 1
        counter.fn += 1
        _record(sink, name, "wrong", ground_truth, prediction, value)


def _object_similarity(prediction: dict, ground_truth: dict, section: str,
                       strict: bool) -> float:
    weights = OBJECT_WEIGHTS[section]
    total = 0.0
    weight_sum = 0.0
    for name, weight in weights.items():
        gt_value, pred_value = ground_truth.get(name), prediction.get(name)
        if _is_empty(gt_value) and _is_empty(pred_value):
            continue
        weight_sum += weight
        if _is_empty(gt_value) or _is_empty(pred_value):
            continue
        total += weight * field_similarity(name, gt_value, pred_value, strict=strict)
    return total / weight_sum if weight_sum else 0.0


def _score_object_section(section: str, ground_truth: list, prediction: list,
                          counters: dict[str, Counts], object_counters: dict[str, Counts],
                          threshold: float, strict: bool,
                          sink: list[dict] | None = None) -> None:
    gt_items = [item for item in ground_truth if isinstance(item, dict)]
    pred_items = [item for item in prediction if isinstance(item, dict)]
    scores = [
        [_object_similarity(pred, gt, section, strict) for gt in gt_items]
        for pred in pred_items
    ]
    pairs = best_assignment(scores, threshold)
    matched_gt = {gt for _, gt, _ in pairs}
    matched_pred = {pred for pred, _, _ in pairs}

    object_counter = object_counters.setdefault(f"{section}[]", Counts())
    object_counter.tp += len(pairs)
    object_counter.fp += len(pred_items) - len(pairs)
    object_counter.fn += len(gt_items) - len(pairs)

    for pred_index, gt_index, _ in pairs:
        gt_item, pred_item = gt_items[gt_index], pred_items[pred_index]
        for name in OBJECT_FIELDS[section]:
            _count_pair(counters, f"{section}.{name}", gt_item.get(name),
                        pred_item.get(name), threshold, strict, sink)
    for gt_index, gt_item in enumerate(gt_items):
        if gt_index in matched_gt:
            continue
        for name in OBJECT_FIELDS[section]:
            if not _is_empty(gt_item.get(name)):
                counters.setdefault(f"{section}.{name}", Counts()).fn += 1
                _record(sink, f"{section}.{name}", "missing", gt_item.get(name), None)
    for pred_index, pred_item in enumerate(pred_items):
        if pred_index in matched_pred:
            continue
        for name in OBJECT_FIELDS[section]:
            if not _is_empty(pred_item.get(name)):
                counters.setdefault(f"{section}.{name}", Counts()).fp += 1
                _record(sink, f"{section}.{name}", "extra", None, pred_item.get(name))


def _score_skills(ground_truth: list, prediction: list, counters: dict[str, Counts],
                  threshold: float, strict: bool,
                  sink: list[dict] | None = None) -> None:
    gt_items: list[str] = []
    seen: set[str] = set()
    for item in ground_truth:
        if _is_empty(item):
            continue
        key = normalize_text(item)
        if key and key not in seen:
            seen.add(key)
            gt_items.append(str(item))
    pred_items = [str(item) for item in prediction if not _is_empty(item)]

    scores = [[field_similarity("skills", gt, pred, strict=strict) for gt in gt_items]
              for pred in pred_items]
    pairs = best_assignment(scores, threshold)

    counter = counters.setdefault("skills", Counts())
    counter.tp += len(pairs)
    counter.fp += len(pred_items) - len(pairs)
    counter.fn += len(gt_items) - len(pairs)

    paired_pred = {pred for pred, _, _ in pairs}
    paired_gt = {gt for _, gt, _ in pairs}
    for index, item in enumerate(pred_items):
        if index not in paired_pred:
            _record(sink, "skills", "extra", None, item)
    for index, item in enumerate(gt_items):
        if index not in paired_gt:
            _record(sink, "skills", "missing", item, None)


def score_resume(prediction: dict, ground_truth: dict, *, resume_id: str = "",
                 fuzzy_threshold: float = 0.90, object_threshold: float = 0.50,
                 strict: bool = False) -> ResumeScore:
    """Count tp/fp/fn for every field of one resume."""
    score = ResumeScore(resume_id=resume_id)
    prediction = prediction if isinstance(prediction, dict) else {}
    ground_truth = ground_truth if isinstance(ground_truth, dict) else {}

    for name in SCALAR_FIELDS:
        _count_pair(score.fields, name, ground_truth.get(name), prediction.get(name),
                    fuzzy_threshold, strict, score.mismatches)
    _score_skills(ground_truth.get("skills") or [], prediction.get("skills") or [],
                  score.fields, fuzzy_threshold, strict, score.mismatches)
    for section in OBJECT_FIELDS:
        _score_object_section(
            section,
            ground_truth.get(section) or [],
            prediction.get(section) or [],
            score.fields,
            score.objects,
            object_threshold,
            strict,
            score.mismatches,
        )
    return score


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def _merge(scores: list[ResumeScore]) -> tuple[dict[str, Counts], dict[str, Counts]]:
    fields: dict[str, Counts] = {}
    objects: dict[str, Counts] = {}
    for score in scores:
        for name, counter in score.fields.items():
            fields.setdefault(name, Counts()).add(counter)
        for name, counter in score.objects.items():
            objects.setdefault(name, Counts()).add(counter)
    return fields, objects


def _micro(fields: dict[str, Counts]) -> dict:
    total = Counts()
    for counter in fields.values():
        total.add(counter)
    return total.as_dict()


def _macro_f1(fields: dict[str, Counts]) -> float:
    values = [counter.f1 for counter in fields.values() if counter.support or counter.fp]
    return round(sum(values) / len(values), 4) if values else 0.0


def _sections(fields: dict[str, Counts]) -> dict[str, dict]:
    grouped: dict[str, Counts] = {}
    for name, counter in fields.items():
        section = name.split(".", 1)[0]
        grouped.setdefault(section, Counts()).add(counter)
    return {name: counter.as_dict() for name, counter in sorted(grouped.items())}


def aggregate(scores: list[ResumeScore]) -> dict:
    """Micro / macro / per-field metrics for a group of resumes."""
    fields, objects = _merge(scores)
    return {
        "resumes": len(scores),
        "micro": _micro(fields),
        "macro_f1": _macro_f1(fields),
        "sections": _sections(fields),
        "fields": {name: counter.as_dict() for name, counter in sorted(fields.items())},
        "objects": {name: counter.as_dict() for name, counter in sorted(objects.items())},
    }


__all__ = [
    "Counts",
    "DATE_FIELDS",
    "EXACT_FIELDS",
    "LIST_FIELDS",
    "OBJECT_FIELDS",
    "OBJECT_WEIGHTS",
    "ResumeScore",
    "SCALAR_FIELDS",
    "SECTIONS",
    "aggregate",
    "date_similarity",
    "field_similarity",
    "score_resume",
]
