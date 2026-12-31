"""Operational metrics: latency, tokens and API cost, straight from the manifests.

No number here is estimated. Each block is `null` when the manifest that would
have produced it is absent, so a run without an index or without answers reports
`not_run` instead of a flattering zero.
"""
from __future__ import annotations

STATUS_OK = "computed"
STATUS_NOT_RUN = "not_run"

PERCENTILES = (50, 95)


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 3)


def _indexing(manifest: dict) -> dict:
    run = manifest.get("run") or {}
    counts = manifest.get("counts") or {}
    return {
        "seconds": run.get("seconds"),
        "cached": run.get("cached"),
        "resumes": counts.get("resumes"),
        "pages": counts.get("pages"),
        "chunks": counts.get("chunks"),
        "roster_entries": counts.get("roster_entries"),
        "cost_usd": run.get("cost_usd"),
        "cost_basis": run.get("cost_basis", ""),
        "chunker_version": run.get("chunker_version"),
        "corpus_fingerprint": run.get("corpus_fingerprint"),
    }


def _answering(manifest: dict) -> dict:
    run = manifest.get("run") or {}
    usage = manifest.get("usage") or {}
    counts = manifest.get("counts") or {}
    per_question = [row for row in manifest.get("per_question") or []
                    if isinstance(row, dict)]
    # Percentiles describe a real model call: a cached answer returns in
    # microseconds and would make the latency look better than the API is.
    latencies = [float(row.get("seconds") or 0.0) for row in per_question
                 if row.get("status") != "failed" and not row.get("cached")]
    cost = run.get("cost_usd")
    answered = int(counts.get("answered") or 0)
    seconds = run.get("seconds")
    return {
        "questions": counts.get("questions"),
        "answered": answered,
        "failed": counts.get("failed"),
        "seconds": seconds,
        "mean_seconds_per_question": (round(seconds / answered, 3)
                                      if seconds is not None and answered else None),
        "p50_seconds": _percentile(latencies, 50),
        "p95_seconds": _percentile(latencies, 95),
        "billed_answers": len(latencies),
        "questions_per_minute": (round(answered / seconds * 60, 2)
                                 if seconds and answered else None),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "thought_tokens": usage.get("thought_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "tokens_per_question": (round(usage["total_tokens"] / answered, 1)
                                if usage.get("total_tokens") and answered else None),
        "cached_answers": usage.get("cached_answers"),
        "cost_usd": cost,
        "cost_per_question_usd": (round(cost / answered, 6)
                                  if cost is not None and answered else None),
        "model": run.get("model"),
        "prompt_version": run.get("prompt_version"),
        "index_fingerprint": run.get("index_fingerprint"),
    }


def _extraction(manifest: dict) -> dict:
    run = manifest.get("run") or {}
    tokens = run.get("tokens") or {}
    responses = run.get("responses") or {}
    resumes = [row for row in (manifest.get("resumes") or {}).values()
               if isinstance(row, dict)]
    return {
        "seconds": run.get("wall_seconds"),
        "resumes": sum(int(value or 0) for value in responses.values()),
        "cached_resumes": sum(1 for row in resumes if row.get("cached_answer")),
        "responses": responses,
        "model": run.get("model"),
        "prompt_version": run.get("prompt_version"),
        "prompt_tokens": tokens.get("prompt"),
        "output_tokens": tokens.get("output"),
        "total_tokens": sum(int(tokens.get(key) or 0)
                            for key in ("prompt", "output", "thought")),
        "cost_usd": run.get("cost_usd"),
    }


def score_performance(index_manifest: dict | None = None,
                      ask_manifest: dict | None = None,
                      extraction_manifest: dict | None = None) -> dict:
    """Latency/tokens/cost per stage; missing manifests stay `null`/`not_run`."""
    blocks = {
        "extraction": _extraction(extraction_manifest) if extraction_manifest else None,
        "indexing": _indexing(index_manifest) if index_manifest else None,
        "answering": _answering(ask_manifest) if ask_manifest else None,
    }
    present = [name for name, block in blocks.items() if block]
    if not present:
        return {
            "status": STATUS_NOT_RUN,
            "reason": "no manifest found for extraction, index or ask",
            "extraction": None,
            "indexing": None,
            "answering": None,
        }
    return {
        "status": STATUS_OK,
        "reason": "" if len(present) == len(blocks) else
                  f"only {', '.join(present)} manifest(s) were available",
        **blocks,
        "note": ("Latency and tokens are read from the stage manifests "
                 "(`_manifest.json`), not measured again here. Cached answers and "
                 "cached page text are not billed, which is why cost can be 0 for "
                 "a run that did real work. Latency percentiles use billed calls "
                 "only; a cached answer says nothing about API latency."),
    }


__all__ = ["score_performance"]
