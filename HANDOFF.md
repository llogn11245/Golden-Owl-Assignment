# HANDOFF.md

State of the repository at the end of the information-extraction session.
Companion to `AGENTS.md` (how to work here) and `GO_Assignment.md` (the brief).

- Branch: `main`, pushed to `origin`.
- Last commit: `9b4408d chore: drop Gemini provider and the local OCR models folder`.
- Interpreter used below: `venv/bin/python` (Python 3.10).

## Where the task stands

| Brief item | State |
| --- | --- |
| Task 1.1 — information extraction (text PDF / scanned PDF / image, single- and multi-column) | **done** |
| Task 1.3 — IE evaluation: field-level precision / recall / F1 | **partly done, will finish when come to last phase with task 1.3** |
| Task 1.2 — RAG chatbot (`index` / `ask`, citations, refusal) | **not implemented** |
| Task 1.3 — retrieval Recall@K / MRR, QA correctness / citation accuracy / refusal rate | **not implemented** |
| Task 2 — improvement experiments | **not done** |
| `README.md`, `REPORT.md`, `AI_USAGE.md`, `Dockerfile` | **absent** (deliberately: not requested) |

Provider is DeepSeek only (`deepseek-flash`, pinned). Gemini support and the
local `models/` folder were removed on purpose: RapidOCR's ONNX weights ship in
the wheel, and one provider keeps the config honest.

## What is measured (recomputed 2026-12-31, not copied)

```bash
venv/bin/python run.py eval --labels labels/ --output metrics.json
```

25 labelled resumes, 25 predictions, none missing:

| Metric | Value |
| --- | --- |
| micro P / R / F1 | 0.9967 / 0.9967 / 0.9967 |
| macro F1 | 0.9952 |
| strict micro F1 (no degree-prefix / date-precision leniency) | 0.9959 |
| errors | 7 (3 extra, 3 missing, 1 wrong) |

Per input type: image 0.993 F1 (8), scanned PDF 0.997 (8), text PDF 1.000 (9).
Per layout tier: T1 1.000, T2 0.998, T3 0.992, T4 0.996, T5 0.998.

Weakest fields: `projects.description` F1 0.943 (P 0.926), `projects.name` 0.981,
`education.graduation_date` 0.986. Everything else is 1.000.

Extraction run behind those predictions (`out/extracted/_manifest.json`):
25/25 `ok`, 0 repaired, 0 failed; 63,370 prompt tokens (46,208 cache hits),
7,804 output tokens; 45.8 s wall; **USD 0.0148** at the prices pinned in
`config.yaml` (`llm.pricing`, as of 2026-12-31).

## How to reproduce

```bash
venv/bin/python -m unittest discover -s tests -t .   # 110 tests, offline
venv/bin/python run.py selftest --offline            # config/schema/prompt/layout/OCR
venv/bin/python run.py extract --input dataset/resumes --output out/extracted
venv/bin/python run.py eval --labels labels/ --output metrics.json
```

`extract` needs `DEEPSEEK_API_KEY` in `.env`. With `out/cache` warm, re-extraction
mostly re-reads cached answers and costs ~USD 0.015 for the whole corpus;
`--refresh` bypasses both caches and bills every call.

## What is on disk but not in git

`out/extracted/*.json` (25 predictions + `_manifest.json`), `out/intermediate/`
(page text + layout per resume), `out/cache/` (page + answer caches),
`out/metrics/metrics.json`, `logs/run.log`. All regenerable and git-ignored.

## Open issues, in priority order

1. **RAG is the big gap.** `run.py index` and `run.py ask` do not exist, so the
   mandatory interface contract is only half met, and the QA half of Task 1.3
   (correctness, citation accuracy, refusal rate) is unmeasured. Prior work on it
   was removed in this session at the user's request — rebuild it in one piece,
   with its own metrics and its own tests, when it is in scope.
2. **`labels/qa_gold.jsonl` is stale.** 27 questions, but several reference
   `cv_00035`, `cv_00037`, `cv_00048`, which are not in the current 25-CV corpus
   (`dataset/resumes/cv_00001..cv_00025`). Regenerate/fix before any QA work.
   `labels/qa_gold.jsonl` is committed; `out/cache/qa` leftovers are not used.
3. **Cost reporting on cache hits is misleading.** A cached answer carries no
   `cost_usd`, so `run.py extract` prints "cost USD unknown: llm.pricing is not
   configured" even though pricing *is* configured. The manifest total is still
   right for calls actually made.
4. **`.gitignore` still negates `.gitkeep` files that no longer exist**
   (`!out/*/.gitkeep`, `!logs/.gitkeep`). Harmless, but the tracked empty dirs
   are gone, so `out/` and `logs/` are created by `utils.ensure_dir` at runtime.
   Clean up when convenient.
5. **`.gitignore` is not the only place `.gitkeep` lingers**: stale
   `__pycache__` entries for the deleted `rag`/`qa_metrics`/`test_rag` modules sit
   under `src/` and `tests/`; ignored by git, safe to delete.
6. **`dataset/finalize_dataset.py`, `make_inputs.py`, `make_ie_gold.py`** document
   how the corpus and gold labels were generated. Re-run them only if the corpus
   is being regenerated, and recompute every metric afterwards.
7. **Remote URL moved.** GitHub answers `git@github.com:llogn11245/Golden-Owl-Assignment.git`
   for the configured `GoldenOwlAssignment` path. `git remote set-url` is harmless
   and not yet done.

## Gotchas worth knowing before the next change

- Editing `prompts/information_extraction.md` or `resume.schema.json` changes
  `PromptBuilder.version` (`sha1` of both), invalidating every cached answer:
  the next `extract` re-bills the corpus.
- `config.yaml` throttles to 1 request/second and retries 408/429/5xx; a full
  refresh takes ~4–6 min for 25 resumes, dominated by OCR on the scanned tier.
- The schema is *not* enforced by the API (DeepSeek takes JSON mode only); the
  contract is enforced by `extraction/schema_validator.py` plus one repair call.
  A resume that still fails validation is written as an empty but valid object and
  counted `failed` — never silently scored as `ok`.
- `evaluation/ie_metrics.py` uses fuzzy matching (0.90 for strings, 0.50 to pair
  records) with documented leniencies for degree prefixes and date precision;
  `strict` re-scores without them and is the number to quote when in doubt.
- Tests must stay offline: `tests/support.py::FakeLLM` stands in for the client,
  and no test may touch `dataset/resumes` other than copying one text PDF.
