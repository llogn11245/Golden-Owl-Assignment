"""Evaluation orchestration: predictions + labels -> `metrics.json`.

Reads what `run.py extract` wrote and what `labels/` holds, scores every resume,
splits the result by input type (text PDF / scanned PDF / image) and by layout
tier (from the dataset's `layout.json`), and writes one JSON file that `run.py
eval` prints and stores.

The labels are opened here and nowhere else: the inference pipeline cannot import
this module (`run.py` imports it lazily, inside the `eval` command).
"""
from __future__ import annotations

import time
from pathlib import Path

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.errors import InputError
from resume_intelligence.evaluation.ie_metrics import ResumeScore, aggregate, score_resume
from resume_intelligence.utils import get_logger, read_json, relative_to_repo, write_json

LOGGER = get_logger("evaluation")

PLACEHOLDER_PREDICTION = {
    "name": None, "email": None, "phone": None, "location": None,
    "education": [], "experience": [], "skills": [], "projects": [],
    "certifications": [],
}


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def load_gold(labels_path: Path) -> dict[str, dict]:
    """Ground truth from `labels/ie_gold.json` (a directory or the file itself)."""
    path = Path(labels_path)
    if path.is_dir():
        path = path / "ie_gold.json"
    if not path.is_file():
        raise InputError(f"labels file not found: {path}")
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise InputError(f"{path}: expected an object mapping resume id -> resume")
    return payload


def load_predictions(extracted_dir: Path) -> dict[str, dict]:
    """Every `<resume_id>.json` written by `run.py extract`."""
    directory = Path(extracted_dir)
    if not directory.is_dir():
        raise InputError(
            f"predictions directory not found: {directory}\n"
            "  run `python run.py extract --input <dir> --output <dir>` first"
        )
    predictions: dict[str, dict] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            payload = read_json(path)
        except ValueError as exc:
            LOGGER.warning("skipping unreadable prediction %s (%s)", path.name, exc)
            continue
        if isinstance(payload, dict):
            predictions[path.stem] = payload
    return predictions


def load_input_types(extracted_dir: Path) -> dict[str, str]:
    """Input type per resume, from the extraction manifest."""
    manifest = Path(extracted_dir) / "_manifest.json"
    if not manifest.is_file():
        return {}
    try:
        payload = read_json(manifest)
    except ValueError:
        return {}
    resumes = payload.get("resumes") or {}
    return {
        str(resume_id): str(report.get("input_type", "unknown"))
        for resume_id, report in resumes.items()
    }


def load_tiers(input_dir: Path) -> dict[str, str]:
    """Layout tier per resume, from `<input>/<resume_id>/layout.json`."""
    directory = Path(input_dir)
    if not directory.is_dir():
        return {}
    tiers: dict[str, str] = {}
    for folder in sorted(directory.iterdir()):
        layout = folder / "layout.json"
        if not layout.is_file():
            continue
        try:
            tier = read_json(layout).get("tier")
        except (ValueError, AttributeError):
            continue
        if tier:
            tiers[folder.name] = str(tier)
    return tiers


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def evaluate(gold: dict[str, dict], predictions: dict[str, dict], *,
             input_types: dict[str, str] | None = None,
             tiers: dict[str, str] | None = None,
             settings: EvaluationSettings | None = None,
             labels_path: Path | None = None,
             predictions_path: Path | None = None) -> dict:
    """Score every labelled resume, including resumes the extractor failed."""
    settings = settings or EvaluationSettings()
    input_types = input_types or {}
    tiers = tiers or {}

    resume_ids = sorted(gold)
    missing = [resume_id for resume_id in resume_ids if resume_id not in predictions]
    extra = sorted(set(predictions) - set(gold))
    if missing:
        LOGGER.warning("%d labelled resume(s) have no prediction: %s",
                       len(missing), ", ".join(missing[:5]))
    if extra:
        LOGGER.warning("%d prediction(s) have no label: %s", len(extra), ", ".join(extra[:5]))

    scores: list[ResumeScore] = []
    strict_scores: list[ResumeScore] = []
    by_input: dict[str, list[ResumeScore]] = {}
    by_tier: dict[str, list[ResumeScore]] = {}
    per_resume: dict[str, dict] = {}

    for resume_id in resume_ids:
        prediction = predictions.get(resume_id, PLACEHOLDER_PREDICTION)
        kwargs = dict(
            resume_id=resume_id,
            fuzzy_threshold=settings.fuzzy_threshold,
            object_threshold=settings.object_threshold,
        )
        score = score_resume(prediction, gold[resume_id], **kwargs)
        strict = score_resume(prediction, gold[resume_id], strict=True, **kwargs)
        scores.append(score)
        strict_scores.append(strict)

        input_type = input_types.get(resume_id, "unknown")
        tier = tiers.get(resume_id, "unknown")
        by_input.setdefault(input_type, []).append(score)
        by_tier.setdefault(tier, []).append(score)

        per_resume[resume_id] = {
            "input_type": input_type,
            "tier": tier,
            "micro": _micro_of(score),
            "field_f1": {name: round(counter.f1, 4)
                         for name, counter in sorted(score.fields.items())},
        }

    overall = aggregate(scores)
    strict_overall = aggregate(strict_scores)
    errors = [
        {"resume_id": resume_id, **mismatch}
        for resume_id, score in zip(resume_ids, scores)
        for mismatch in score.mismatches
    ]
    by_kind: dict[str, int] = {}
    by_field: dict[str, int] = {}
    for item in errors:
        by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
        name = item["field"].split(".", 1)[0]
        by_field[name] = by_field.get(name, 0) + 1
    metrics = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "labels": str(labels_path) if labels_path else "",
            "predictions": str(predictions_path) if predictions_path else "",
            "labelled_resumes": len(resume_ids),
            "predicted_resumes": len(predictions),
            "scored_resumes": len(scores),
            "missing_predictions": missing,
            "extra_predictions": extra,
            "fuzzy_threshold": settings.fuzzy_threshold,
            "object_threshold": settings.object_threshold,
            "note": (
                "Micro counts pool tp/fp/fn over every field; a missing prediction "
                "counts as an empty resume, so its recall is 0. `strict` re-scores "
                "without the documented degree-prefix and date-precision leniencies."
            ),
        },
        "overall": {
            "micro": overall["micro"],
            "macro_f1": overall["macro_f1"],
            "sections": overall["sections"],
            "fields": overall["fields"],
            "objects": overall["objects"],
            "strict": {
                "micro": strict_overall["micro"],
                "macro_f1": strict_overall["macro_f1"],
                "sections": strict_overall["sections"],
            },
        },
        "by_input_type": {
            name: _group(group) for name, group in sorted(by_input.items())
        },
        "by_tier": {
            name: _group(group) for name, group in sorted(by_tier.items())
        },
        "per_resume": per_resume,
        "errors": {
            "total": len(errors),
            "by_kind": dict(sorted(by_kind.items())),
            "by_section": dict(sorted(by_field.items())),
            "items": errors,
        },
    }
    return metrics


def _micro_of(score: ResumeScore) -> dict:
    return aggregate([score])["micro"]


def _group(scores: list[ResumeScore]) -> dict:
    result = aggregate(scores)
    return {
        "resumes": result["resumes"],
        "micro": result["micro"],
        "macro_f1": result["macro_f1"],
        "sections": result["sections"],
    }


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def write_metrics(metrics: dict, output_path: Path) -> Path:
    path = write_json(Path(output_path), metrics)
    LOGGER.info("metrics written to %s", path)
    return path


def summary_table(metrics: dict) -> str:
    """A compact console table of the numbers that are in the JSON file."""
    micro = metrics["overall"]["micro"]
    strict = metrics["overall"]["strict"]["micro"]
    lines = [
        f"resumes scored : {metrics['meta']['scored_resumes']}",
        f"micro P/R/F1   : {micro['precision']:.4f} / {micro['recall']:.4f} / {micro['f1']:.4f}",
        f"macro F1       : {metrics['overall']['macro_f1']:.4f}",
        f"strict micro F1: {strict['f1']:.4f}",
        f"errors         : {metrics['errors']['total']} "
        f"({', '.join(f'{k} {v}' for k, v in metrics['errors']['by_kind'].items())})",
        "",
        f"{'field':<28}{'P':>7}{'R':>7}{'F1':>7}{'support':>9}",
    ]
    for name, values in metrics["overall"]["fields"].items():
        lines.append(
            f"{name:<28}{values['precision']:>7.3f}{values['recall']:>7.3f}"
            f"{values['f1']:>7.3f}{values['support']:>9}"
        )
    lines.append("")
    lines.append(f"{'group':<16}{'resumes':>8}{'P':>7}{'R':>7}{'F1':>7}")
    for group_name, block in metrics["by_input_type"].items():
        lines.append(
            f"input:{group_name:<10}{block['resumes']:>8}{block['micro']['precision']:>7.3f}"
            f"{block['micro']['recall']:>7.3f}{block['micro']['f1']:>7.3f}"
        )
    for group_name, block in metrics["by_tier"].items():
        lines.append(
            f"tier:{group_name:<11}{block['resumes']:>8}{block['micro']['precision']:>7.3f}"
            f"{block['micro']['recall']:>7.3f}{block['micro']['f1']:>7.3f}"
        )
    return "\n".join(lines)


def relative_paths(metrics: dict, root: Path) -> dict:
    """Rewrite the two paths in `meta` relative to the repo (stable diffs)."""
    for key in ("labels", "predictions"):
        value = metrics["meta"].get(key)
        if value:
            metrics["meta"][key] = relative_to_repo(Path(value), root)
    return metrics


__all__ = [
    "PLACEHOLDER_PREDICTION",
    "evaluate",
    "load_gold",
    "load_input_types",
    "load_predictions",
    "load_tiers",
    "relative_paths",
    "summary_table",
    "write_metrics",
]
