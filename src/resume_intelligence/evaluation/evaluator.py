"""Evaluation orchestration: predictions + labels -> `metrics.json`.

Reads what `run.py extract` wrote and what `labels/` holds, scores every resume,
splits the result by input type (text PDF / scanned PDF / image), and writes one
JSON file that `run.py eval` prints and stores.

The labels are opened here and nowhere else: the inference pipeline cannot import
this module (`run.py` imports it lazily, inside the `eval` command).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.errors import InputError
from resume_intelligence.evaluation.ie_metrics import ResumeScore, aggregate, score_resume
from resume_intelligence.evaluation.performance_metrics import score_performance
from resume_intelligence.evaluation.qa_metrics import score_qa
from resume_intelligence.evaluation.retrieval_metrics import score_retrieval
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


def load_questions(labels_path: Path) -> list[dict] | None:
    """`labels/qa_gold.jsonl`, or None when the file is not part of the labels."""
    path = Path(labels_path)
    if path.is_dir():
        path = path / "qa_gold.jsonl"
    if not path.is_file():
        return None
    questions: list[dict] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise InputError(f"{path.name}:{number}: invalid JSON ({exc})") from exc
        if isinstance(row, dict) and row.get("id"):
            questions.append(row)
    return questions


def load_rows(path: Path) -> list[dict]:
    """JSONL rows (answers or the retrieval sidecar); empty when the file is absent."""
    path = Path(path)
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            LOGGER.warning("skipping unreadable line in %s", path.name)
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def load_manifest(path: Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def load_index_text(index_path: Path) -> tuple[dict[tuple[str, int], str], dict[str, str], dict | None]:
    """Page text and chunk text from the index, so quotes can be verified verbatim.

    Reading the index never opens a label; it is the same artefact `run.py index`
    wrote and `run.py ask` read, so it is the honest reference for "is this quote
    really on that page".
    """
    payload = load_manifest(index_path)
    if payload is None:
        return {}, {}, None
    page_parts: dict[tuple[str, int], list[str]] = {}
    chunk_texts: dict[str, str] = {}
    for raw in payload.get("chunks") or []:
        try:
            resume_id = str(raw["resume_id"])
            page = int(raw["page"])
            chunk_id = str(raw["chunk_id"])
            text = str(raw["text"])
        except (KeyError, TypeError, ValueError):
            continue
        chunk_texts[chunk_id] = text
        page_parts.setdefault((resume_id, page), []).append(text)
    page_text = {key: "\n".join(parts) for key, parts in page_parts.items()}
    return page_text, chunk_texts, payload


def dataset_summary(gold: dict[str, dict], predictions: dict[str, dict],
                    questions: list[dict] | None,
                    input_types: dict[str, str],
                    index_manifest: dict | None) -> dict:
    """What was evaluated: corpus shape and question mix, all counted, not estimated."""
    by_input: dict[str, int] = {}
    for resume_id in gold:
        name = input_types.get(resume_id, "unknown")
        by_input[name] = by_input.get(name, 0) + 1
    counts = (index_manifest or {}).get("counts") or {}
    question_counts = {
        "total": 0, "answerable": 0, "unanswerable": 0,
        "multi_candidate": 0, "with_quote": 0,
    }
    for question in questions or []:
        question_counts["total"] += 1
        if question.get("answerable") is True:
            question_counts["answerable"] += 1
        else:
            question_counts["unanswerable"] += 1
        citations = question.get("citations") or []
        if len({str(item.get("resume_id")) for item in citations}) > 1:
            question_counts["multi_candidate"] += 1
        if any(item.get("quote") for item in citations):
            question_counts["with_quote"] += 1
    return {
        "resumes": {
            "labelled": len(gold),
            "predicted": len(predictions),
            "pages": counts.get("pages"),
            "chunks": counts.get("chunks"),
            "by_input_type": dict(sorted(by_input.items())),
        },
        "questions": question_counts if questions is not None else None,
        "questions_source": "labels/qa_gold.jsonl" if questions is not None else None,
    }


def add_rag_sections(metrics: dict, *, questions: list[dict] | None,
                     answers: list[dict], retrieval_rows: list[dict],
                     settings: EvaluationSettings,
                     page_text: dict[tuple[str, int], str] | None = None,
                     chunk_texts: dict[str, str] | None = None,
                     index_manifest: dict | None = None,
                     ask_manifest: dict | None = None,
                     extraction_manifest: dict | None = None,
                     answers_path: Path | None = None) -> dict:
    """Add retrieval / QA / performance sections to the IE result (in place)."""
    metrics["retrieval"] = score_retrieval(questions or [], retrieval_rows,
                                           settings, chunk_texts or {})
    metrics["qa"] = score_qa(questions or [], answers, settings, page_text or {})
    if answers_path is not None:
        metrics["qa"]["answers_path"] = str(answers_path)
    metrics["performance"] = score_performance(index_manifest, ask_manifest,
                                               extraction_manifest)
    if questions is None:
        reason = "labels/qa_gold.jsonl not found"
        for name in ("retrieval", "qa"):
            metrics[name] = {**metrics[name], "status": "not_run", "reason": reason}
    return metrics


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def evaluate(gold: dict[str, dict], predictions: dict[str, dict], *,
             input_types: dict[str, str] | None = None,
             settings: EvaluationSettings | None = None,
             labels_path: Path | None = None,
             predictions_path: Path | None = None) -> dict:
    """Score every labelled resume, including resumes the extractor failed."""
    settings = settings or EvaluationSettings()
    input_types = input_types or {}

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
        by_input.setdefault(input_type, []).append(score)

        per_resume[resume_id] = {
            "input_type": input_type,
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
    return "\n".join(lines)


def relative_paths(metrics: dict, root: Path) -> dict:
    """Rewrite the recorded paths relative to the repo (stable diffs)."""
    for key in ("labels", "predictions"):
        value = metrics["meta"].get(key)
        if value:
            metrics["meta"][key] = relative_to_repo(Path(value), root)
    answers_path = (metrics.get("qa") or {}).get("answers_path")
    if answers_path:
        metrics["qa"]["answers_path"] = relative_to_repo(Path(answers_path), root)
    return metrics


def rag_summary_table(metrics: dict) -> str:
    """Console table for the RAG sections; nothing that is not in the JSON."""
    retrieval = metrics.get("retrieval") or {}
    qa = metrics.get("qa") or {}
    citation = qa.get("citation") or {}
    refusal = qa.get("refusal") or {}
    answering = (metrics.get("performance") or {}).get("answering") or {}

    def _line(name: str, value, digits: int = 3) -> str:
        if value is None:
            return f"{name:<26}n/a"
        return f"{name:<26}{value:.{digits}f}" if isinstance(value, float) else f"{name:<26}{value}"

    recall = retrieval.get("recall_at_k") or {}
    lines = [
        "",
        f"questions              : {retrieval.get('scored_questions', 0)} with quotable evidence, "
        f"{len(retrieval.get('excluded_questions') or [])} excluded",
    ]
    if retrieval.get("status") == "computed":
        lines.append(_line("recall / mrr",
                           f"{', '.join(f'@{k} {v:.3f}' for k, v in recall.items())}"
                           f" | mrr {retrieval.get('mrr'):.3f}"))
        lines.append(_line("evidence coverage", retrieval.get("evidence_coverage")))
    else:
        lines.append(_line("retrieval", retrieval.get("reason") or "not run"))
    if qa.get("status") == "computed":
        lines.append(_line("answer f1 / correct",
                           f"{qa.get('answer_f1'):.3f} / {qa.get('answer_correct_rate'):.3f}"))
        lines.append(_line("answer token recall", qa.get("answer_token_recall")))
        lines.append(_line("citation page f1", citation.get("page_f1")))
        lines.append(_line("quote verbatim / evidence",
                           f"{citation.get('quote_verbatim_rate')} / {citation.get('quote_evidence_rate')}"))
        lines.append(_line("refusal correct / false",
                           f"{refusal.get('correct_refusal_rate')} / {refusal.get('false_refusal_rate')}"))
    else:
        lines.append(_line("qa", qa.get("reason") or "not run"))
    if answering:
        lines.append(_line("answer p50 s / cost USD",
                           f"{answering.get('p50_seconds')} / {answering.get('cost_usd')}",
                           6))
    return "\n".join(lines)


__all__ = [
    "PLACEHOLDER_PREDICTION",
    "add_rag_sections",
    "dataset_summary",
    "evaluate",
    "load_gold",
    "load_index_text",
    "load_input_types",
    "load_manifest",
    "load_predictions",
    "load_questions",
    "load_rows",
    "rag_summary_table",
    "relative_paths",
    "summary_table",
    "write_metrics",
]
