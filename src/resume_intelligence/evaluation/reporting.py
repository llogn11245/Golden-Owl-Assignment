"""One evaluation result -> `metrics.json` (machine) + `metrics.md` (human).

Both files are rendered from the same dict in the same call, so they cannot drift
apart. The markdown is deliberately compact: summary first, then one table per
family of metrics, then the failures that explain the numbers, then a short
glossary. Per-question detail stays in the JSON (each family keeps its own list),
never in the markdown.

The report itself is written in Vietnamese (the reader is Vietnamese); metric
names, field names and technical terms stay in English so they keep matching the
JSON and the code. Code, comments and docstrings stay English.
"""
from __future__ import annotations

from pathlib import Path

from resume_intelligence.utils import get_logger, write_json

LOGGER = get_logger("evaluation.reporting")

MAX_FAILURE_EXAMPLES = 6

HEADLINE_LABELS = {
    "text_pdf": "text-based PDF",
    "scanned_pdf": "scanned PDF",
    "image": "image",
}


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _dataset_section(metrics: dict) -> list[str]:
    dataset = metrics.get("dataset") or {}
    resumes = dataset.get("resumes") or {}
    questions = dataset.get("questions") or {}
    rows = [
        ["resumes (labelled / predicted)", f"{_fmt(resumes.get('labelled'))} / "
                                           f"{_fmt(resumes.get('predicted'))}"],
        ["indexed pages", _fmt(resumes.get("pages"))],
        ["indexed chunks", _fmt(resumes.get("chunks"))],
        ["questions", _fmt(questions.get("total"))],
        ["answerable / unanswerable", f"{_fmt(questions.get('answerable'))} / "
                                      f"{_fmt(questions.get('unanswerable'))}"],
        ["multi-candidate questions", _fmt(questions.get("multi_candidate"))],
        ["questions with quotable evidence", _fmt(questions.get("with_quote"))],
    ]
    by_type = resumes.get("by_input_type") or {}
    if by_type:
        rows.append(["input types", ", ".join(
            f"{HEADLINE_LABELS.get(name, name)} {count}"
            for name, count in by_type.items())])
    return ["## Dataset", ""] + _table(["item", "value"], rows) + [""]


def _headline_section(metrics: dict) -> list[str]:
    overall = metrics.get("overall") or {}
    micro = overall.get("micro") or {}
    retrieval = metrics.get("retrieval") or {}
    qa = metrics.get("qa") or {}
    citation = qa.get("citation") or {}
    refusal = qa.get("refusal") or {}
    performance = metrics.get("performance") or {}
    answering = performance.get("answering") or {}
    indexing = performance.get("indexing") or {}

    rows = [
        ["IE micro precision", _fmt(micro.get("precision"))],
        ["IE micro recall", _fmt(micro.get("recall"))],
        ["IE micro F1", _fmt(micro.get("f1"))],
        ["IE macro F1", _fmt(overall.get("macro_f1"))],
        ["Retrieval Recall@5", _fmt((retrieval.get("recall_at_k") or {}).get("5"))],
        ["Retrieval MRR", _fmt(retrieval.get("mrr"))],
        ["Multi-candidate Recall@5",
         _fmt(((retrieval.get("multi_candidate") or {}).get("recall_at_k") or {}).get("5"))],
        ["QA answer F1", _fmt(qa.get("answer_f1"))],
        ["QA answer correct rate", _fmt(qa.get("answer_correct_rate"))],
        ["Citation page F1", _fmt(citation.get("page_f1"))],
        ["refusal correct rate", _fmt(refusal.get("correct_refusal_rate"))],
        ["refusal false rate", _fmt(refusal.get("false_refusal_rate"))],
        ["latency p50 (s)", _fmt(answering.get("p50_seconds"), 2)],
        ["cost per answer (USD)", _fmt(answering.get("cost_per_question_usd"), 6)],
        ["index build time (s)", _fmt(indexing.get("seconds"), 2)],
    ]
    return ["## Kết quả tổng quan", ""] + _table(["metric", "value"], rows) + [""]


def _ie_sections(metrics: dict) -> list[str]:
    overall = metrics.get("overall") or {}
    fields = overall.get("fields") or {}
    lines = ["## Trích xuất thông tin (IE)", ""]
    rows = [[name, _fmt(values.get("precision")), _fmt(values.get("recall")),
             _fmt(values.get("f1")), _fmt(values.get("support"))]
            for name, values in fields.items()]
    lines += _table(["field", "P", "R", "F1", "support"], rows) + [""]

    group_rows = []
    for name, block in (metrics.get("by_input_type") or {}).items():
        micro = block.get("micro") or {}
        group_rows.append([HEADLINE_LABELS.get(name, name), _fmt(block.get("resumes")),
                           _fmt(micro.get("precision")), _fmt(micro.get("recall")),
                           _fmt(micro.get("f1"))])
    if group_rows:
        lines += _table(["input type", "resumes", "P", "R", "F1"], group_rows) + [""]
    return lines


def _retrieval_section(metrics: dict) -> list[str]:
    retrieval = metrics.get("retrieval") or {}
    lines = ["## Retrieval", ""]
    if retrieval.get("status") != "computed":
        return lines + [f"Chưa chạy: {retrieval.get('reason') or 'không có dữ liệu'}.",
                        ""]

    recall = retrieval.get("recall_at_k") or {}
    rows = [[f"Recall@{k}", _fmt(value)] for k, value in recall.items()]
    rows.append(["MRR", _fmt(retrieval.get("mrr"))])
    rows.append(["evidence coverage", _fmt(retrieval.get("evidence_coverage"))])
    multi = retrieval.get("multi_candidate") or {}
    if multi.get("count"):
        rows.append(["multi-candidate questions", _fmt(multi.get("count"))])
        for k, value in (multi.get("recall_at_k") or {}).items():
            rows.append([f"multi-candidate Recall@{k}", _fmt(value)])
        rows.append(["multi-candidate evidence coverage",
                     _fmt(multi.get("evidence_coverage"))])
    rows.append(["scored questions", _fmt(retrieval.get("scored_questions"))])
    rows.append(["excluded (no quotable evidence)",
                 _fmt(len(retrieval.get("excluded_questions") or []))])
    lines += _table(["metric", "value"], rows) + [""]

    misses = [row for row in retrieval.get("per_question") or []
              if not row.get("first_gold_rank")][:MAX_FAILURE_EXAMPLES]
    if misses:
        lines.append("Câu hỏi không tìm thấy trang chứa bằng chứng:")
        lines.append("")
        for row in misses:
            lines.append(f"- `{row['id']}` — cần {', '.join(row.get('gold_pages') or [])}")
        lines.append("")
    return lines


def _qa_section(metrics: dict) -> list[str]:
    qa = metrics.get("qa") or {}
    lines = ["## Hỏi đáp (QA)", ""]
    if qa.get("status") != "computed":
        return lines + [f"Chưa chạy: {qa.get('reason') or 'không có câu trả lời'}.", ""]

    citation = qa.get("citation") or {}
    refusal = qa.get("refusal") or {}
    rows = [
        ["answer F1 (mean)", _fmt(qa.get("answer_f1"))],
        ["answer token recall", _fmt(qa.get("answer_token_recall"))],
        ["answer correct rate", _fmt(qa.get("answer_correct_rate"))],
        ["citation page precision", _fmt(citation.get("page_precision"))],
        ["citation page recall", _fmt(citation.get("page_recall"))],
        ["citation page F1", _fmt(citation.get("page_f1"))],
        ["exact page match", _fmt(citation.get("exact_page_match_rate"))],
        ["quote verbatim on page", _fmt(citation.get("quote_verbatim_rate"))],
        ["quote covers gold evidence", _fmt(citation.get("quote_evidence_rate"))],
        ["refusal correct rate", _fmt(refusal.get("correct_refusal_rate"))],
        ["refusal false rate", _fmt(refusal.get("false_refusal_rate"))],
    ]
    lines += _table(["metric", "value"], rows) + [""]

    failures = [row for row in qa.get("per_question") or []
                if row.get("gold_answerable") and not row.get("answer_correct")]
    failures += [row for row in qa.get("per_question") or []
                 if not row.get("gold_answerable") and row.get("predicted_answerable")]
    if failures:
        lines.append(f"Câu hỏi sai ({len(failures)}):")
        lines.append("")
        for row in failures[:MAX_FAILURE_EXAMPLES]:
            if not row.get("gold_answerable"):
                verdict = "đã trả lời một câu không trả lời được"
            elif not row.get("predicted_answerable"):
                verdict = "từ chối một câu trả lời được"
            else:
                verdict = f"F1 {_fmt(row.get('answer_f1'))}"
            lines.append(f"- `{row['id']}` — {verdict}; "
                         f"trang dự đoán {', '.join(row.get('predicted_pages') or []) or 'không có'}, "
                         f"trang gold {', '.join(row.get('gold_pages') or []) or 'không có'}")
        lines.append("")
    return lines


def _performance_section(metrics: dict) -> list[str]:
    performance = metrics.get("performance") or {}
    lines = ["## Hiệu năng hệ thống", ""]
    if performance.get("status") not in {"computed", "not_run"}:
        return lines + ["Không có dữ liệu vận hành.", ""]
    rows: list[list[str]] = []
    extraction = performance.get("extraction") or {}
    indexing = performance.get("indexing") or {}
    answering = performance.get("answering") or {}
    if extraction:
        rows += [
            ["extract: wall time (s)", _fmt(extraction.get("seconds"), 2)],
            ["extract: tokens", _fmt(extraction.get("total_tokens"))],
            ["extract: cost (USD)", _fmt(extraction.get("cost_usd"), 6)],
            ["extract: resumes served from cache", _fmt(extraction.get("cached_resumes"))],
        ]
    if indexing:
        rows += [
            ["index: wall time (s)", _fmt(indexing.get("seconds"), 2)],
            ["index: resumes / chunks", f"{_fmt(indexing.get('resumes'))} / "
                                        f"{_fmt(indexing.get('chunks'))}"],
            ["index: cost (USD)", _fmt(indexing.get("cost_usd"), 6)],
        ]
    if answering:
        rows += [
            ["ask: questions", _fmt(answering.get("questions"))],
            ["ask: wall time (s)", _fmt(answering.get("seconds"), 2)],
            ["ask: p50 / p95 per question (s, billed only)",
             f"{_fmt(answering.get('p50_seconds'), 2)} / "
             f"{_fmt(answering.get('p95_seconds'), 2)}"],
            ["ask: billed answers", _fmt(answering.get("billed_answers"))],
            ["ask: tokens", _fmt(answering.get("total_tokens"))],
            ["ask: tokens per question", _fmt(answering.get("tokens_per_question"), 1)],
            ["ask: cost (USD)", _fmt(answering.get("cost_usd"), 6)],
            ["ask: cost per question (USD)", _fmt(answering.get("cost_per_question_usd"), 6)],
            ["ask: answers from cache", _fmt(answering.get("cached_answers"))],
        ]
    if not rows:
        lines.append(f"Chưa chạy: {performance.get('reason') or 'không có manifest'}.")
        lines.append("")
        return lines
    return lines + _table(["stage", "value"], rows) + [""]


def _ie_error_section(metrics: dict) -> list[str]:
    errors = metrics.get("errors") or {}
    items = errors.get("items") or []
    lines = ["## Phân tích lỗi", ""]
    if not items:
        lines += ["Không có lỗi trích xuất thông tin.", ""]
        return lines
    by_kind = errors.get("by_kind") or {}
    by_section = errors.get("by_section") or {}
    lines.append(f"Tổng {errors.get('total')} lỗi IE: "
                 + ", ".join(f"{name} {count}" for name, count in by_kind.items()) + ".")
    lines.append("")
    lines.append("Theo section: " + ", ".join(f"{name} {count}"
                                              for name, count in by_section.items()) + ".")
    lines.append("")
    if len(items) > MAX_FAILURE_EXAMPLES:
        lines.append(f"(hiển thị {MAX_FAILURE_EXAMPLES}/{len(items)} lỗi đầu tiên)")
        lines.append("")
    for item in items[:MAX_FAILURE_EXAMPLES]:
        lines.append(f"- `{item.get('resume_id')}` {item.get('field')}: "
                     f"{item.get('kind')} (expected {item.get('expected')!r}, "
                     f"predicted {item.get('predicted')!r})")
    lines.append("")
    return lines


def _glossary() -> list[str]:
    return [
        "## Cách đọc các metric",
        "",
        "- **IE micro P/R/F1** gộp toàn bộ true/false positive và negative trên mọi",
        "  field có label; resume không có prediction bị tính là resume rỗng.",
        "- **Recall@K / MRR** tính ở mức trang: một hit là cặp `(resume, page)` có",
        "  trong top-K trang được retrieve; MRR là trung bình nghịch đảo thứ hạng của",
        "  trang gold đầu tiên. Câu hỏi mà mọi citation gold đều `quote: null` (hỏi về",
        "  thông tin không có trong resume) được loại khỏi đây và chấm ở phần từ chối.",
        "- **evidence coverage** là tỉ lệ quote gold có token nội dung xuất hiện trong",
        "  các chunk đã retrieve (ngưỡng nằm trong `config.yaml`).",
        "- **answer F1 / answer correct rate** so câu trả lời với câu trả lời gold theo",
        "  từng token; đúng/sai dùng cùng một ngưỡng, và không có model nào đi chấm.",
        "  **answer token recall** cho biết câu trả lời dài vẫn phủ được bao nhiêu phần",
        "  của câu gold.",
        "- **citation page P/R/F1** so tập `(resume, page)` mà hệ thống trích dẫn với",
        "  tập gold; **quote verbatim** kiểm tra quote thật sự nằm trên trang được",
        "  trích, **quote phủ bằng chứng vàng** kiểm tra quote đó có chứa nội dung của",
        "  quote gold hay không.",
        "- **refusal correct rate** = từ chối khi câu gold không trả lời được;",
        "  **refusal false rate** = từ chối khi thông tin có trong resume.",
        "- Các metric không tính được sẽ là `null` / `not_run` kèm lý do, không bao giờ",
        "  được điền bằng số 0.",
        "",
    ]


def to_markdown(metrics: dict) -> str:
    """Render the human-readable report from the same result object."""
    meta = metrics.get("meta") or {}
    lines = [
        "# Resume Intelligence — đánh giá",
        "",
        f"- tạo lúc: {_fmt(meta.get('generated_at'))}",
        f"- labels: `{_fmt(meta.get('labels'))}`",
        f"- predictions: `{_fmt(meta.get('predictions'))}`",
        f"- answers: `{_fmt((metrics.get('qa') or {}).get('answers_path', 'n/a'))}`",
        "",
    ]
    lines += _dataset_section(metrics)
    lines += _headline_section(metrics)
    lines += _ie_sections(metrics)
    lines += _retrieval_section(metrics)
    lines += _qa_section(metrics)
    lines += _performance_section(metrics)
    lines += _ie_error_section(metrics)
    lines += _glossary()
    return "\n".join(lines).rstrip() + "\n"


def write_reports(metrics: dict, json_path: Path, markdown_path: Path) -> tuple[Path, Path]:
    """Write both reports from one result object; same numbers, two formats."""
    json_path = write_json(Path(json_path), metrics)
    markdown_path = Path(markdown_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(to_markdown(metrics), encoding="utf-8")
    LOGGER.info("reports written to %s and %s", json_path, markdown_path)
    return json_path, markdown_path


__all__ = ["to_markdown", "write_reports"]
