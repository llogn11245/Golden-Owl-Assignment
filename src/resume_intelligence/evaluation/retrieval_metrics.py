"""Retrieval quality: Recall@K, MRR and evidence coverage.

Everything is computed from what `run.py ask` actually did (the retrieval sidecar)
against the gold citations. Two rules come from how the gold set is built:

* only citations with a real `quote` are evidence; `quote: null` marks a question
  whose answer is "the resume does not say", so there is nothing to retrieve and
  those questions are excluded (and counted as excluded, not as misses);
* relevance is page-level, `(resume_id, page)`, because that is the granularity of
  the gold evidence and of the delivered context.
"""
from __future__ import annotations

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.rag.bm25 import tokenize

STATUS_OK = "computed"
STATUS_NOT_RUN = "not_run"


def quote_coverage(quote: str, text: str) -> float:
    """Share of the quote's content tokens present in `text` (0..1)."""
    tokens = set(tokenize(quote or ""))
    if not tokens:
        return 1.0
    return len(tokens & set(tokenize(text or ""))) / len(tokens)


def gold_evidence(question: dict) -> list[dict]:
    """Citations that carry a real quote, i.e. what retrieval should find."""
    return [citation for citation in question.get("citations") or []
            if citation.get("quote")]


def _not_run(reason: str, *, excluded: list[str] | None = None,
             missing: list[str] | None = None) -> dict:
    return {
        "status": STATUS_NOT_RUN,
        "reason": reason,
        "scored_questions": 0,
        "excluded_questions": list(excluded or []),
        "missing_questions": list(missing or []),
        "recall_at_k": {str(k): None for k in (1, 3, 5, 10)},
        "mrr": None,
        "evidence_coverage": None,
        "multi_candidate": {"questions": [], "count": 0, "recall_at_k": {},
                            "evidence_coverage": None},
        "per_question": [],
    }


def score_retrieval(questions: list[dict], retrieval_rows: list[dict],
                    settings: EvaluationSettings | None = None,
                    chunk_texts: dict[str, str] | None = None) -> dict:
    """Recall@K / MRR over the pages that were delivered to the model."""
    settings = settings or EvaluationSettings()
    if not retrieval_rows:
        return _not_run("no retrieval sidecar; run `python run.py ask` first")

    rows = {str(row.get("id")): row for row in retrieval_rows}
    chunk_texts = chunk_texts or {}
    ks = [int(k) for k in settings.recall_ks]
    recall_hits: dict[int, list[float]] = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []
    coverages: list[float] = []
    excluded: list[str] = []
    missing: list[str] = []
    per_question: list[dict] = []

    for question in questions:
        evidence = gold_evidence(question)
        question_id = str(question.get("id"))
        if not evidence:
            excluded.append(question_id)
            continue
        row = rows.get(question_id)
        if row is None:
            missing.append(question_id)
            continue

        gold_pages = {(str(item["resume_id"]), int(item["page"])) for item in evidence}
        delivered = [(str(page["resume_id"]), int(page["page"]))
                     for page in row.get("pages") or []]
        first_rank = next((rank + 1 for rank, page in enumerate(delivered)
                           if page in gold_pages), None)
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

        per_k: dict[str, float] = {}
        for k in ks:
            found = len({page for page in delivered[:k] if page in gold_pages})
            per_k[str(k)] = found / len(gold_pages)
            recall_hits[k].append(per_k[str(k)])

        delivered_chunks = [chunk_texts[chunk_id] for chunk_id in row.get("chunks") or []
                            if chunk_id in chunk_texts]
        covered = []
        for item in evidence:
            best = max((quote_coverage(item["quote"], text) for text in delivered_chunks),
                       default=0.0)
            covered.append(best >= settings.quote_coverage_threshold)
        coverage = sum(covered) / len(covered)
        coverages.append(coverage)

        per_question.append({
            "id": question_id,
            "gold_pages": sorted(f"{resume_id}:p{page}" for resume_id, page in gold_pages),
            "delivered_pages": [f"{resume_id}:p{page}" for resume_id, page in delivered],
            "first_gold_rank": first_rank,
            "recall": per_k,
            "evidence_coverage": round(coverage, 4),
        })

    scored = len(reciprocal_ranks)
    if not scored:
        reason = ("no retrieval rows matched the gold questions; run `python run.py ask` "
                  "on labels/qa_gold.jsonl" if missing
                  else "no gold question needed retrieval (every citation has quote: null)")
        return _not_run(reason, excluded=excluded, missing=missing)

    multi = _multi_candidate(per_question)
    return {
        "status": STATUS_OK,
        "reason": "",
        "k_max": max(ks),
        "scored_questions": scored,
        "excluded_questions": excluded,
        "missing_questions": missing,
        "recall_at_k": {
            str(k): round(sum(values) / len(values), 4)
            for k, values in sorted(recall_hits.items()) if values
        },
        "mrr": round(sum(reciprocal_ranks) / scored, 4),
        "evidence_coverage": round(sum(coverages) / scored, 4),
        "evidence_coverage_threshold": settings.quote_coverage_threshold,
        "multi_candidate": multi,
        "per_question": per_question,
        "note": ("Page-level relevance: a hit is the gold (resume, page). Questions "
                 "whose gold citations all carry `quote: null` ask about absent "
                 "information and are excluded here; they are scored under refusal."),
    }


def _multi_candidate(per_question: list[dict]) -> dict:
    """The same recall, restricted to questions whose evidence spans candidates.

    A question with gold pages in more than one resume asks for an exhaustive
    answer, so it is where a ranker that returns near-duplicate pages loses the
    most. Reported separately because averaging it into the overall recall hides
    it: there are only a handful of such questions.
    """
    subset = [row for row in per_question
              if len({page.split(":")[0] for page in row.get("gold_pages") or []}) > 1]
    if not subset:
        return {"questions": [], "count": 0, "recall_at_k": {}, "evidence_coverage": None}
    keys = sorted({key for row in subset for key in (row.get("recall") or {})},
                  key=int)
    return {
        "questions": [row["id"] for row in subset],
        "count": len(subset),
        "recall_at_k": {
            key: round(sum((row.get("recall") or {}).get(key, 0.0) for row in subset)
                       / len(subset), 4)
            for key in keys
        },
        "evidence_coverage": round(sum(row.get("evidence_coverage", 0.0)
                                       for row in subset) / len(subset), 4),
    }


__all__ = [
    "STATUS_NOT_RUN",
    "STATUS_OK",
    "gold_evidence",
    "quote_coverage",
    "score_retrieval",
]
