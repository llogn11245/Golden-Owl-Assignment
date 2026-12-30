"""IE evaluation: field-level P/R/F1 with Hungarian matching for object lists.

Scoring rules (stated in metrics.json under `settings`):
- a ground-truth `null`/`[]` never counts as a positive or a negative for
  precision; only values that exist in the ground truth define recall.
- scalar fields are compared after normalisation (accents, case, punctuation),
  dates are compared by year when one side only has a year, phones by digits.
- `skills` is a set: matched pairwise (Hungarian on string similarity) and
  reported as micro P/R/F1.
- `education`/`experience`/`projects`/`certifications` are matched object by
  object (Hungarian on field similarity); every sub-field of a matched pair is
  then compared. Sub-fields of unmatched ground-truth objects are false
  negatives, sub-fields of unmatched predictions are false positives.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .schema import OBJECT_KEYS, SCALAR_KEYS
from .textutil import norm_str, ratio, values_equal

INF = float("inf")


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def as_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": _div(self.tp, self.tp + self.fp),
            "recall": _div(self.tp, self.tp + self.fn),
            "f1": _f1(self.tp, self.fp, self.fn),
            "support": self.tp + self.fn,
        }


def _div(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def _f1(tp: int, fp: int, fn: int) -> float | None:
    if tp == 0 and (fp or fn):
        return 0.0
    if tp == 0:
        return None
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return round(2 * precision * recall / (precision + recall), 4)


def hungarian(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Minimum-cost assignment for an n x m matrix (n <= m after transpose)."""
    if not cost or not cost[0]:
        return []
    rows, cols = len(cost), len(cost[0])
    transpose = rows > cols
    if transpose:
        cost = [[cost[i][j] for i in range(rows)] for j in range(cols)]
        rows, cols = cols, rows

    u = [0.0] * (rows + 1)
    v = [0.0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, cols + 1):
                if used[j]:
                    continue
                current = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = []
    for j in range(1, cols + 1):
        if p[j] > 0:
            row, col = p[j] - 1, j - 1
            pairs.append((col, row) if transpose else (row, col))
    return pairs


def _similarity(gt_item: dict, pred_item: dict, fields: tuple[str, ...],
                fuzzy: float, strict: bool = False) -> float:
    present = [f for f in fields if gt_item.get(f) is not None]
    if not present:
        return 0.0
    hits = sum(1 for f in present
               if _equal(f, gt_item.get(f), pred_item.get(f), fuzzy, strict))
    return hits / len(present)


def _equal(field: str, gt_value: object, pred_value: object, fuzzy: float,
           strict: bool) -> bool:
    """Value comparison, with the documented `degree` prefix rule.

    Templates render "M.S.N., Nursing Leadership" on one line while the ground
    truth stores degree="M.S.N." and field_of_study="Nursing Leadership", so a
    faithful extraction is not a string equality. `strict` disables the rule and
    is reported separately so the effect is visible.
    """
    if values_equal(field, gt_value, pred_value, fuzzy):
        return True
    if strict or field != "degree" or gt_value is None or pred_value is None:
        return False
    gt_norm, pred_norm = norm_str(gt_value), norm_str(pred_value)
    if not gt_norm or not pred_norm:
        return False
    return pred_norm.startswith(gt_norm) or gt_norm.startswith(pred_norm)


def _match_objects(gt_items: list[dict], pred_items: list[dict],
                   fields: tuple[str, ...], fuzzy: float,
                   threshold: float, strict: bool = False) -> list[tuple[int, int]]:
    if not gt_items or not pred_items:
        return []
    cost = [[-_similarity(g, p, fields, fuzzy, strict) for p in pred_items] for g in gt_items]
    matched = []
    for gi, pi in hungarian(cost):
        if -cost[gi][pi] >= threshold:
            matched.append((gi, pi))
    return matched


def _skill_similarity(a: str, b: str) -> float:
    return ratio(norm_str(a), norm_str(b))


def score_resume(gt: dict, pred: dict, cfg: Config,
                 strict: bool = False) -> tuple[dict[str, Counts], list[dict]]:
    """Per-field counts for one resume plus a list of mismatch explanations."""
    counts: dict[str, Counts] = {}
    mismatches: list[dict] = []
    fuzzy = cfg.eval.fuzzy_threshold

    def bump(key: str, tp: int = 0, fp: int = 0, fn: int = 0) -> None:
        counts.setdefault(key, Counts())
        counts[key].tp += tp
        counts[key].fp += fp
        counts[key].fn += fn

    # --- scalar fields ---------------------------------------------------- #
    for key in SCALAR_KEYS:
        g, p = gt.get(key), pred.get(key)
        if g is None and p is None:
            continue
        if g is None:
            bump(key, fp=1)
            mismatches.append({"field": key, "gt": None, "pred": p, "kind": "hallucinated"})
        elif p is None:
            bump(key, fn=1)
            mismatches.append({"field": key, "gt": g, "pred": None, "kind": "missed"})
        elif _equal(key, g, p, fuzzy, strict):
            bump(key, tp=1)
        else:
            bump(key, fp=1, fn=1)
            mismatches.append({"field": key, "gt": g, "pred": p, "kind": "wrong"})

    # --- skills (set) ----------------------------------------------------- #
    gt_skills = [s for s in (gt.get("skills") or []) if isinstance(s, str)]
    pred_skills = [s for s in (pred.get("skills") or []) if isinstance(s, str)]
    if gt_skills or pred_skills:
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        if gt_skills and pred_skills:
            cost = [[-_skill_similarity(g, p) for p in pred_skills] for g in gt_skills]
            for gi, pi in hungarian(cost):
                if -cost[gi][pi] >= fuzzy:
                    matched_gt.add(gi)
                    matched_pred.add(pi)
        for index, skill in enumerate(gt_skills):
            if index not in matched_gt:
                mismatches.append({"field": "skills", "gt": skill, "pred": None, "kind": "missed"})
        for index, skill in enumerate(pred_skills):
            if index not in matched_pred:
                mismatches.append({"field": "skills", "gt": None, "pred": skill, "kind": "hallucinated"})
        bump("skills", tp=len(matched_gt),
             fp=len(pred_skills) - len(matched_pred),
             fn=len(gt_skills) - len(matched_gt))

    # --- object lists ------------------------------------------------------ #
    for key, fields in OBJECT_KEYS.items():
        gt_items = [i for i in (gt.get(key) or []) if isinstance(i, dict)]
        pred_items = [i for i in (pred.get(key) or []) if isinstance(i, dict)]
        matched = _match_objects(gt_items, pred_items, fields, fuzzy,
                                 cfg.eval.object_threshold, strict)
        matched_gt = {gi for gi, _ in matched}
        matched_pred = {pi for _, pi in matched}

        for gi, pi in matched:
            g, p = gt_items[gi], pred_items[pi]
            for single in fields:
                gv, pv = g.get(single), p.get(single)
                field_key = f"{key}.{single}"
                if gv is None and pv is None:
                    continue
                if gv is None:
                    bump(field_key, fp=1)
                    mismatches.append({"field": field_key, "gt": None, "pred": pv,
                                       "kind": "hallucinated"})
                elif pv is None:
                    bump(field_key, fn=1)
                    mismatches.append({"field": field_key, "gt": gv, "pred": None,
                                       "kind": "missed"})
                elif _equal(single, gv, pv, fuzzy, strict):
                    bump(field_key, tp=1)
                else:
                    bump(field_key, fp=1, fn=1)
                    mismatches.append({"field": field_key, "gt": gv, "pred": pv,
                                       "kind": "wrong"})

        for gi, item in enumerate(gt_items):
            if gi in matched_gt:
                continue
            for single in fields:
                if item.get(single) is not None:
                    bump(f"{key}.{single}", fn=1)
            mismatches.append({"field": key, "gt": "record", "pred": None, "kind": "record missed"})

        for pi, item in enumerate(pred_items):
            if pi in matched_pred:
                continue
            for single in fields:
                if item.get(single) is not None:
                    bump(f"{key}.{single}", fp=1)
            mismatches.append({"field": key, "gt": None, "pred": "record", "kind": "record invented"})

    return counts, mismatches


def aggregate(per_resume: list[dict[str, Counts]]) -> dict:
    totals: dict[str, Counts] = {}
    for counts in per_resume:
        for key, value in counts.items():
            totals.setdefault(key, Counts()).add(value)

    per_field = {key: value.as_dict() for key, value in sorted(totals.items())}
    micro = Counts()
    for value in totals.values():
        micro.add(value)

    supported = [v for k, v in totals.items() if (v.tp + v.fn) > 0]
    macro_f1 = round(sum(_f1(v.tp, v.fp, v.fn) or 0.0 for v in supported) / len(supported), 4) \
        if supported else None
    macro_precision = round(sum(_div(v.tp, v.tp + v.fp) or 0.0 for v in supported) / len(supported), 4) \
        if supported else None
    macro_recall = round(sum(_div(v.tp, v.tp + v.fn) or 0.0 for v in supported) / len(supported), 4) \
        if supported else None

    return {
        "micro": micro.as_dict(),
        "macro": {"precision": macro_precision, "recall": macro_recall,
                  "f1": macro_f1, "fields": len(supported)},
        "per_field": per_field,
    }


def evaluate(extracted_dir: Path, labels_path: Path, cfg: Config,
             manifest: dict | None = None) -> dict:
    """Score an extraction run against ie_gold and return metrics."""
    if labels_path.is_dir():
        labels_path = labels_path / "ie_gold.json"
    gold = json.loads(Path(labels_path).read_text(encoding="utf-8"))

    tiers = {}
    dataset_dir = Path(__file__).resolve().parent.parent / "dataset" / "resumes"
    if dataset_dir.is_dir():
        for folder in sorted(dataset_dir.iterdir()):
            layout = folder / "layout.json"
            if layout.is_file():
                try:
                    tiers[folder.name] = json.loads(layout.read_text(encoding="utf-8")).get("tier")
                except (json.JSONDecodeError, OSError):
                    pass

    per_resume: dict[str, dict[str, Counts]] = {}
    pred_by_id: dict[str, dict] = {}
    per_type: dict[str, list[dict[str, Counts]]] = {}
    per_tier: dict[str, list[dict[str, Counts]]] = {}
    details: dict[str, dict] = {}
    missing: list[str] = []
    failed: list[str] = []

    manifest_resumes = (manifest or {}).get("resumes") or {}

    for resume_id in sorted(gold):
        path = Path(extracted_dir) / f"{resume_id}.json"
        info = manifest_resumes.get(resume_id) or {}
        input_type = info.get("input_type") or "unknown"
        if not path.is_file():
            missing.append(resume_id)
            continue
        pred = json.loads(path.read_text(encoding="utf-8"))
        pred_by_id[resume_id] = pred
        if info.get("status") == "failed":
            failed.append(resume_id)

        counts, mismatches = score_resume(gold[resume_id], pred, cfg)
        per_resume[resume_id] = counts
        per_type.setdefault(input_type, []).append(counts)
        tier = tiers.get(resume_id) or info.get("tier") or "unknown"
        per_tier.setdefault(tier, []).append(counts)

        total = Counts()
        for value in counts.values():
            total.add(value)
        details[resume_id] = {
            "input_type": input_type,
            "tier": tier,
            "status": info.get("status", "unknown"),
            "tp": total.tp, "fp": total.fp, "fn": total.fn,
            "mismatches": mismatches[:40],
        }

    overall = aggregate(list(per_resume.values()))
    by_type = {name: aggregate(counts) for name, counts in sorted(per_type.items())}
    by_tier = {name: aggregate(counts) for name, counts in sorted(per_tier.items())}
    strict = aggregate([
        score_resume(gold[resume_id], pred, cfg, strict=True)[0]
        for resume_id, pred in sorted(pred_by_id.items())
    ])

    run = (manifest or {}).get("run") or {}
    metrics = {
        "schema_version": 1,
        "labels": str(labels_path),
        "extracted": str(extracted_dir),
        "resumes": {
            "in_labels": len(gold),
            "scored": len(per_resume),
            "missing_output": missing,
            "failed_extraction": failed,
        },
        "run": {
            "model": (run.get("llm") or {}).get("model"),
            "prompt_version": run.get("prompt_version"),
            "ocr": run.get("ocr"),
            "tokens_in": run.get("tokens_in"),
            "tokens_out": run.get("tokens_out"),
            "cost_usd": run.get("cost_usd"),
            "wall_seconds": run.get("wall_seconds"),
        },
        "settings": {
            "normalization": "accents folded, casefolded, punctuation removed; "
                             "dates by year when year-only; phones by digits",
            "fuzzy_threshold": cfg.eval.fuzzy_threshold,
            "object_threshold": cfg.eval.object_threshold,
            "matching": "Hungarian assignment for skills and object lists",
            "degree_rule": "prediction counts as correct when it is the ground-truth "
                           "credential plus extra text (templates print degree and field "
                           "of study on one line); `ie.strict` disables this rule",
            "null_gt": "ground-truth null/[] is never scored as a positive",
        },
        "ie": {
            "overall": overall,
            "by_input_type": by_type,
            "by_tier": by_tier,
            # same scoring with the degree-prefix rule disabled: shows exactly
            # how much of the score comes from that documented rule.
            "strict": strict,
        },
        "details": details,
    }
    return metrics
