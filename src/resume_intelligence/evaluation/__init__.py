"""Evaluation of extracted resumes against `labels/ie_gold.json`.

Imported by `run.py eval` only. The inference path (ingestion, extraction,
pipeline) must never import this package, so labels cannot leak into a prompt.
"""

from .evaluator import (
    PLACEHOLDER_PREDICTION,
    evaluate,
    load_gold,
    load_input_types,
    load_predictions,
    load_tiers,
    relative_paths,
    summary_table,
    write_metrics,
)
from .ie_metrics import (
    Counts,
    ResumeScore,
    aggregate,
    date_similarity,
    field_similarity,
    score_resume,
)
from .object_matching import best_assignment, hungarian, normalize_text, similarity

__all__ = [
    "Counts",
    "PLACEHOLDER_PREDICTION",
    "ResumeScore",
    "aggregate",
    "best_assignment",
    "date_similarity",
    "evaluate",
    "field_similarity",
    "hungarian",
    "load_gold",
    "load_input_types",
    "load_predictions",
    "load_tiers",
    "normalize_text",
    "relative_paths",
    "score_resume",
    "similarity",
    "summary_table",
    "write_metrics",
]
