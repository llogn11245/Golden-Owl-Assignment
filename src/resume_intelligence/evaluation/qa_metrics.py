"""Question-answering quality: answer correctness, citation accuracy, refusal.

No model judges anything here: correctness is a deterministic token-F1 against the
gold answer, citations are compared page by page and token by token against the
gold evidence, and a refusal is just `answerable: false` compared with the gold
`answerable` flag.

Three groups of questions behave differently, and are scored differently:

* answerable with a real quote — answer, page and quote all matter;
* answerable with `quote: null` (e.g. "no certifications are listed") — the page
  still matters but no quote can support it, so quote coverage skips it;
* not answerable — the only thing to measure is whether the system refused.
"""
from __future__ import annotations

from collections import Counter

from resume_intelligence.config import EvaluationSettings
from resume_intelligence.evaluation.retrieval_metrics import (
    STATUS_NOT_RUN,
    STATUS_OK,
    gold_evidence,
    quote_coverage,
)
from resume_intelligence.rag.bm25 import tokenize

def words(text: str) -> list[str]:
    """Same tokenizer the retriever uses, so scoring and indexing agree."""
    return tokenize(text or "")


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 over lower-cased tokens (0..1)."""
    predicted = words(prediction)
    expected = words(reference)
    if not predicted or not expected:
        return 0.0
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def token_recall(prediction: str, reference: str) -> float:
    """Share of the gold answer's tokens that the prediction also contains."""
    predicted = Counter(words(prediction))
    expected = words(reference)
    if not expected:
        return 0.0
    overlap = sum((predicted & Counter(expected)).values())
    return overlap / len(expected)


def _pages(row: dict) -> set[tuple[str, int]]:
    return {(str(citation.get("resume_id")), int(citation.get("page", 0)))
            for citation in row.get("citations") or []}


def _not_run(reason: str) -> dict:
    return {
        "status": STATUS_NOT_RUN,
        "reason": reason,
        "scored_questions": 0,
        "answer_f1": None,
        "answer_correct_rate": None,
        "citation": {"page_precision": None, "page_recall": None, "page_f1": None,
                     "exact_page_match_rate": None, "quote_verbatim_rate": None,
                     "quote_evidence_rate": None},
        "refusal": {"correct_refusal_rate": None, "false_refusal_rate": None},
        "counts": {},
        "per_question": [],
    }


def score_qa(questions: list[dict], answers: list[dict],
             settings: EvaluationSettings | None = None,
             page_text: dict[tuple[str, int], str] | None = None) -> dict:
    """Answer F1/correctness, citation page+quote accuracy and refusal rates."""
    settings = settings or EvaluationSettings()
    if not answers:
        return _not_run("no answers; run `python run.py ask` first")

    rows = {str(row.get("id")): row for row in answers}
    page_text = page_text or {}
    answerable: list[dict] = []
    unanswerable: list[dict] = []
    f1_scores: list[float] = []
    recall_scores: list[float] = []
    page_tp = page_fp = page_fn = 0
    exact_matches = 0
    quote_total = 0
    quote_verbatim = 0
    quote_supported = 0
    correct_refusals = 0
    false_refusals = 0
    per_question: list[dict] = []

    for question in questions:
        question_id = str(question.get("id"))
        row = rows.get(question_id)
        gold_answerable = question.get("answerable") is True
        if row is None:
            predicted_answerable = False
            predicted_pages: set[tuple[str, int]] = set()
            answer = ""
            citations: list[dict] = []
            status = "missing"
        else:
            predicted_answerable = row.get("answerable") is True
            predicted_pages = _pages(row)
            answer = str(row.get("answer") or "")
            citations = list(row.get("citations") or [])
            status = "ok"

        gold_pages = {(str(citation["resume_id"]), int(citation["page"]))
                      for citation in question.get("citations") or []}
        if gold_answerable:
            answerable.append(question)
            reference = str(question.get("answer") or "")
            f1 = token_f1(answer, reference)
            f1_scores.append(f1)
            recall_scores.append(token_recall(answer, reference))
            correct = f1 >= settings.answer_f1_threshold
            page_tp += len(predicted_pages & gold_pages)
            page_fp += len(predicted_pages - gold_pages)
            page_fn += len(gold_pages - predicted_pages)
            exact = predicted_pages == gold_pages
            exact_matches += 1 if exact else 0
            if not predicted_answerable:
                false_refusals += 1

            for citation in citations:
                page_key = (str(citation.get("resume_id")), int(citation.get("page", 0)))
                quote = str(citation.get("quote") or "")
                quote_total += 1
                if quote and _verbatim(quote, page_text.get(page_key, "")):
                    quote_verbatim += 1
                quoted_gold = [item["quote"] for item in gold_evidence(question)
                               if (str(item["resume_id"]), int(item["page"])) == page_key]
                if quoted_gold and any(
                        quote_coverage(gold_quote, quote) >= settings.quote_coverage_threshold
                        for gold_quote in quoted_gold):
                    quote_supported += 1

            per_question.append({
                "id": question_id,
                "status": status,
                "gold_answerable": True,
                "predicted_answerable": predicted_answerable,
                "answer_f1": round(f1, 4),
                "answer_correct": correct,
                "gold_pages": sorted(f"{resume_id}:p{page}" for resume_id, page in gold_pages),
                "predicted_pages": sorted(f"{resume_id}:p{page}"
                                          for resume_id, page in predicted_pages),
                "page_exact": exact,
                "answer": answer,
                "gold_answer": str(question.get("answer") or ""),
            })
        else:
            unanswerable.append(question)
            refused = not predicted_answerable
            correct_refusals += 1 if refused else 0
            per_question.append({
                "id": question_id,
                "status": status,
                "gold_answerable": False,
                "predicted_answerable": predicted_answerable,
                "answer_f1": None,
                "answer_correct": refused,
                "gold_pages": sorted(f"{resume_id}:p{page}" for resume_id, page in gold_pages),
                "predicted_pages": sorted(f"{resume_id}:p{page}"
                                          for resume_id, page in predicted_pages),
                "page_exact": None,
                "answer": answer,
                "gold_answer": str(question.get("answer") or ""),
            })

    precision = page_tp / (page_tp + page_fp) if (page_tp + page_fp) else None
    recall = page_tp / (page_tp + page_fn) if (page_tp + page_fn) else None
    f1_page = (2 * precision * recall / (precision + recall)
               if precision is not None and recall is not None and (precision + recall)
               else None)

    return {
        "status": STATUS_OK,
        "reason": "",
        "scored_questions": len(per_question),
        "answer_f1": round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else None,
        "answer_token_recall": (round(sum(recall_scores) / len(recall_scores), 4)
                                if recall_scores else None),
        "answer_correct_rate": (round(sum(1 for score in f1_scores
                                          if score >= settings.answer_f1_threshold)
                                      / len(f1_scores), 4) if f1_scores else None),
        "answer_f1_threshold": settings.answer_f1_threshold,
        "citation": {
            "page_precision": round(precision, 4) if precision is not None else None,
            "page_recall": round(recall, 4) if recall is not None else None,
            "page_f1": round(f1_page, 4) if f1_page is not None else None,
            "exact_page_match_rate": (round(exact_matches / len(answerable), 4)
                                      if answerable else None),
            "quote_verbatim_rate": (round(quote_verbatim / quote_total, 4)
                                    if quote_total else None),
            "quote_evidence_rate": (round(quote_supported / quote_total, 4)
                                    if quote_total else None),
            "quote_coverage_threshold": settings.quote_coverage_threshold,
            "citations": quote_total,
        },
        "refusal": {
            "correct_refusal_rate": (round(correct_refusals / len(unanswerable), 4)
                                     if unanswerable else None),
            "false_refusal_rate": (round(false_refusals / len(answerable), 4)
                                   if answerable else None),
            "refused": correct_refusals,
            "unanswerable_questions": len(unanswerable),
            "false_refusals": false_refusals,
            "answerable_questions": len(answerable),
        },
        "counts": {
            "questions": len(questions),
            "answered": sum(1 for row in answers if str(row.get("answer") or "").strip()),
            "missing_answers": sum(1 for question in questions
                                   if str(question.get("id")) not in rows),
            "predicted_answerable": sum(1 for row in answers if row.get("answerable") is True),
        },
        "per_question": per_question,
        "note": ("`answer_f1` is a token-F1 against the gold answer sentence; a question "
                 "counts as correct at the configured threshold. `answer_token_recall` is "
                 "the share of gold tokens that appear in the answer, which separates a "
                 "verbose-but-right answer from a wrong one. `quote_verbatim_rate` "
                 "checks that a cited quote really is on the cited page; "
                 "`quote_evidence_rate` checks that it covers the gold quote's content."),
    }


def _verbatim(quote: str, text: str) -> bool:
    """Whitespace-insensitive substring check of a quote against its page text."""
    needle = " ".join((quote or "").split())
    haystack = " ".join((text or "").split())
    if not needle or not haystack:
        return False
    return needle in haystack


__all__ = [
    "score_qa",
    "token_f1",
    "words",
]
