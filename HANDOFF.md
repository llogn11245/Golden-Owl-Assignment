# HANDOFF.md

State of the repository at the end of the RAG session (Task 1.2 + the QA half of
Task 1.3). Companion to `AGENTS.md` (how to work here) and `GO_Assignment.md`
(the brief).

- Branch: `main`; the working tree holds this session's changes, **nothing is
  committed yet**.
- Last commit: `9b4408d chore: drop Gemini provider and the local OCR models folder`.
- Interpreter used below: `venv/bin/python` (Python 3.10).

## Where the task stands

| Brief item | State |
| --- | --- |
| Task 1.1 — information extraction (text PDF / scanned PDF / image, single- and multi-column) | **done** |
| Task 1.2 — RAG chatbot: `index` / `ask`, citations, refusal | **done** (BM25 baseline) |
| Task 1.3 — IE field-level precision / recall / F1 | **done** |
| Task 1.3 — retrieval Recall@K / MRR, QA correctness, citation accuracy, refusal rate | **done** |
| `metrics.json` + `metrics.md` from one evaluation result | **done** |
| Task 2 — improvement experiments | **not started** |
| `README.md`, `REPORT.md`, `AI_USAGE.md`, `Dockerfile` | **absent** (not requested yet) |

Provider is DeepSeek only (`deepseek-flash`, pinned). Retrieval is BM25 only: no
embedding model, no vector store, no hybrid path — Task 2 is where alternatives
get measured against this baseline.

## What is measured (recomputed 2026-12-31, not copied)

All numbers below come from one command and are reproducible with it:

```bash
venv/bin/python run.py extract --input dataset/resumes --output out/extracted
venv/bin/python run.py index   --input dataset/resumes
venv/bin/python run.py ask     --questions labels/qa_gold.jsonl --output out/answers/answers.jsonl
venv/bin/python run.py eval    --labels labels/                  # -> out/metrics/metrics.{json,md}
```

Corpus and labels: 25 resumes (9 text PDF, 8 scanned PDF, 8 image; 29 pages,
364 chunks), 43 questions (36 answerable, 7 unanswerable, 35 with a quotable
source, 7 multi-candidate).

### Information extraction (unchanged by this session)

| Metric | Value |
| --- | --- |
| micro P / R / F1 | 0.9967 / 0.9967 / 0.9967 |
| macro F1 | 0.9952 |
| strict micro F1 (no degree-prefix / date-precision leniency) | 0.9959 |
| errors | 7 (3 extra, 3 missing, 1 wrong) |

Per input type: image 0.993 F1 (8), scanned PDF 0.997 (8), text PDF 1.000 (9).
Weakest fields: `projects.description` 0.943 (P 0.926), `projects.name` 0.981,
`education.graduation_date` 0.986. Every `overall` / `by_input_type` /
`errors` block is byte-identical to the pre-RAG baseline; `per_resume` differs
only by the dropped layout-tier key, and `meta.generated_at` by the clock.

### Retrieval (35 questions with a quotable gold source)

| Metric | Value |
| --- | --- |
| Recall@1 / @3 / @5 | 0.837 / 0.921 / 0.959 |
| MRR | 0.964 |
| evidence coverage (quote tokens present in delivered chunks, ≥0.80) | 0.855 |
| questions scored / excluded | 35 / 8 |

The 8 excluded questions have `quote: null` in every gold citation (they ask
about absent information, e.g. "does she list any certifications?"); they are
scored under refusal instead, not as retrieval misses.

### Question answering and citations (43 questions)

| Metric | Value |
| --- | --- |
| answer token-F1 (mean) | 0.719 |
| answer token recall (share of gold tokens answered) | 0.850 |
| correct answer rate (F1 ≥ 0.50) | 0.889 |
| citation page precision / recall / F1 | 0.978 / 0.863 / 0.917 |
| exact page set match | 0.861 |
| quote verbatim on the cited page | 1.000 |
| quote covers the gold evidence (≥0.80) | 0.707 |
| correct refusal rate (7 unanswerable) | 1.000 |
| false refusal rate (36 answerable) | 0.028 (1 question: `qa_028`) |

Correctness and citation accuracy are deterministic: token-F1 with thresholds in
`config.yaml`, page sets compared as sets, quotes verified against the indexed
page text. No LLM judges anything.

### System performance (from the stage manifests)

| Stage | Value |
| --- | --- |
| extract (billed run, 08:27) | 45.8 s, 63,370 + 7,804 tokens (46,208 cache hits), USD 0.0148 |
| index | 0.08 s, 25 resumes / 364 chunks, USD 0.00 (local, no model call) |
| ask | 68.8 s for 43 questions, 235,507 tokens, USD 0.00333, p50 1.56 s / p95 1.90 s per billed question |

The extraction manifest currently on disk is from a **cached** re-run (0.14 s,
`cost_usd: null` — nothing was billed), so `metrics.md` shows `n/a` for the
extract cost and "25 resumes served from cache". `ask` was run with `--refresh`,
so its latency percentiles are real API calls. The low ask cost is DeepSeek
prefix caching: 225,017 of 233,104 prompt tokens were cache hits, priced at the
cache-hit rate pinned in `config.yaml`.

## How to reproduce

```bash
venv/bin/python -m unittest discover -s tests -t .   # 183 tests, offline, ~5 s
venv/bin/python run.py selftest --offline            # config/schema/prompt/layout/corpus/OCR
venv/bin/python run.py selftest                      # + DeepSeek key/model check (network)
venv/bin/python run.py index --input dataset/resumes [--refresh]
venv/bin/python run.py ask   --questions labels/qa_gold.jsonl --output out/answers/answers.jsonl [--refresh]
venv/bin/python run.py eval  --labels labels/ [--answers <file>] [--output <file>]
```

`eval` writes `out/metrics/metrics.json` (and the matching `.md`) unless
`--output` points somewhere else; it defaults to `out/answers/answers.jsonl` for
answers, and its sidecar
(`answers.retrieval.jsonl`) and manifest (`answers.manifest.json`) are read from
the same directory. Exit codes: `0` ok, `1` partial (some resume failed, or the
answers file is missing while `labels/qa_gold.jsonl` exists), `2` bad config.

## Structure added in this session

```
run.py                                  extract | index | ask | eval | selftest
config.yaml                             rag:, evaluation.answer_f1_threshold,
                                        evaluation.quote_coverage_threshold,
                                        evaluation.recall_ks, paths.index/answers/prompt_qa
prompts/answer_question.md              answer prompt; its sha1 is the prompt version
src/resume_intelligence/rag/
  chunker.py     page text -> chunks (geometry only) + the page identity line
  bm25.py        Okapi BM25, stdlib, tokenizer + BM25_VERSION
  indexer.py     corpus -> out/index/index.json + _manifest.json (+ fingerprint)
  retriever.py   query -> ranked pages with their chunks (PageGroup)
  answerer.py    prompt render, model call, citation verification, repair retry
  pipeline.py    `ask` orchestration: answers.jsonl + retrieval sidecar + manifest
src/resume_intelligence/evaluation/
  retrieval_metrics.py   Recall@K, MRR, evidence coverage
  qa_metrics.py          token-F1/recall, citation page + quote accuracy, refusal
  performance_metrics.py latency/tokens/cost from the manifests
  reporting.py           one result object -> metrics.json + metrics.md
  evaluator.py           IE scoring (unchanged) + loaders + RAG sections
```

Output artefacts: `out/index/index.json` (+ `_manifest.json`), `out/answers/`
(`answers.jsonl`, `answers.retrieval.jsonl`, `answers.manifest.json`),
`out/cache/qa/`, `out/metrics/metrics.{json,md}` (the only copy: the report lives
next to the artefacts it describes, not at the repo root).

## Design decisions worth knowing

- **Chunking is pure geometry.** Consecutive blocks of one page, fixed window
  (`rag.window_blocks: 6`) with overlap (`rag.overlap_blocks: 1`). No section
  keywords, no field patterns, no "if 'University' in line".
- **The page's first block is searchable, never quotable.** Each chunk carries
  `header` (the page's first block, i.e. the identity line) and `search_text`
  (header + window) for BM25 only. Without it, "What is Michelle Miles's current
  job title?" matches only the header chunk and never the experience chunk, which
  does not repeat her name (`qa_001` returned the wrong evidence before the
  change). The quoted `text` stays a contiguous block window.
- **Retrieve pages, not fragments.** BM25 ranks chunks; a page scores the sum of
  its two best chunk scores (`PAGE_SCORE_DEPTH = 2`); the top
  `rag.top_pages: 6` pages are delivered whole (budget `rag.max_context_chars:
  15000`). Citations and gold evidence are page-level, and a comparison question
  needs the whole page of each candidate — chunk-only top-k used to spend six
  slots on near-duplicate windows of one long page. Measured offline on the same
  35 questions: MRR 0.90 → 0.96, gold evidence present in the delivered chunks
  21/35 → 27/35.
- **Tokenizer drops length-1 tokens and trailing `.`/`-`.** Keeps `c#`, `c++`,
  `m.tech`, `2022-06`, `hl7`; stops "Miles's" from matching every stray `s` on an
  OCR-noise page, and lets `Python.` match `python`. `BM25_VERSION` and
  `CHUNKER_VERSION` are part of the index fingerprint, so a tokenizer or chunker
  edit rebuilds the index instead of silently reusing a stale one.
- **The trust boundary is in Python.** The model returns prose plus chunk ids; the
  `resume_id`/`page`/`quote` of every citation is rebuilt from the chunk the id
  resolves to *inside that retrieval*. Unknown ids are dropped (`status:
  "uncited"` if none survive), a refusal always has `citations: []`, and only
  verbatim page text is citable. One repair retry on unparsable JSON, then the
  question is recorded as failed without aborting the run.
- **Answer line is exactly the contract**: `{"id", "answer", "citations":
  [{resume_id, page, quote}], "answerable"}`.
- **Inference cannot see labels.** `rag/*` never imports `evaluation`;
  `tests/test_pipeline.py::ImportGraphTest` proves it in a subprocess. `eval`
  imports the label reader lazily inside the command.
- **Answers are cached by rendered prompt hash** (`out/cache/qa`), so any change
  to the index, roster or prompt re-bills, and `--refresh` bypasses it.
- **Nothing unavailable is faked.** A section that cannot be computed is
  `{"status": "not_run", "reason": ...}` with `null` metrics; latency percentiles
  use billed calls only, because a cached answer says nothing about the API.

## Deviations from the planned layout

- `evaluation/` stays flat (`evaluator.py`, `ie_metrics.py`, `object_matching.py`
  + the four new modules). No `ie/` subpackage move: the IE files were already
  committed and the move would have been churn, not behaviour.
- No separate `index_store.py`; persistence lives in `indexer.py` (build, write,
  load-guard). One file, one job still holds because `retriever.py` only reads.
- `ingestion.discover()` gained `tolerant: bool = False` and
  `skipped: list[str] | None`, so the indexer can skip an unreadable PDF and
  report it instead of aborting. `extract` still calls it with the defaults, so
  its behaviour is unchanged.
- Config keys actually used: `rag.{window_blocks, overlap_blocks, top_pages,
  max_context_chars}`, `evaluation.{answer_f1_threshold, quote_coverage_threshold,
  recall_ks}`, `paths.{index, answers, prompt_qa}`. No dead options.
- No layout-tier breakdown. The dataset generator still records a tier in
  `layout.json`, but the evaluation splits results only by input type (text-based
  PDF / scanned PDF / image), which is the axis the brief cares about; the tier
  grouping (`by_tier`, `load_tiers`, the `eval --input` flag that only fed it)
  is gone rather than left as a dead option.
- `metrics.md` is written in Vietnamese (the reader's language) for the prose,
  section titles and glossary, while table rows and headers stay English so they
  match `metrics.json` key for key. Code, comments, docstrings and CLI output
  stay English.

## Known weaknesses — the measured case for Task 2

1. **Multi-candidate questions lose candidates.** `qa_040` (four AI Engineers)
   retrieves 2 of 4 gold pages, `qa_041` (Python + ChromaDB) 3 of 5; both also
   score 0.40 / 0.35 F1. BM25 ranks a page full of "engineer"/"AI" boilerplate
   above the page that says "AI Engineer" once, and `top_pages: 6` cannot cover
   four candidates plus noise. This is the strongest candidate for embeddings,
   hybrid scoring or per-candidate retrieval.
2. **One false refusal.** `qa_028` ("Does Emily Rios have any certifications?",
   gold answer "No.") is answered as unanswerable. The prompt says "if the
   evidence does not contain the information, refuse", and confirmed absence is
   exactly the case where the model takes that exit.
3. **Quote support is the weakest citation metric** (0.707): the returned chunk
   often contains the gold quote but not only the gold quote — a wide quote is
   still verbatim, it just covers more page than the answer needs.
4. **Verbosity costs F1.** `qa_036` retrieves both gold pages and answers both
   candidates correctly, yet scores 0.429 F1 because the gold sentence is
   "Two candidates list HL7 FHIR: Monica Herrera and Jennifer Santiago." Token
   recall (0.850 vs F1 0.719) quantifies exactly this gap.
5. **OCR text leaks into answers.** `qa_006` returns "Al Engineer" because the
   OCR'd page reads `Al` (capital A, lowercase L) where the gold says `AI`; the
   answer is faithful to the page and still counted wrong.

## What is on disk but not in git

`out/extracted/*.json` (25 predictions + `_manifest.json`), `out/intermediate/`,
`out/index/`, `out/answers/`, `out/cache/` (page, answer and QA caches),
`out/metrics/`, `logs/run.log`. All regenerable; `out/` and `logs/` are
git-ignored.

## Open issues, in priority order

1. **Docs are still missing**: `README.md`, `REPORT.md`, `AI_USAGE.md` do not
   exist. When written, they must quote the numbers above and be re-checked
   against `metrics.md` after any change.
2. **Extraction cost is `null` when everything is cached** — the cached answer
   carries no `cost_usd`, so `run.py extract` prints "cost USD unknown" and the
   manifest loses the number the billed run had (USD 0.0148). The manifest total
   is still right for calls actually made; the message is what misleads.
3. **`.gitignore` still negates `.gitkeep` files that no longer exist**
   (`!out/*/.gitkeep`, `!logs/.gitkeep`). Harmless; the directories are created
   by `utils.ensure_dir` at runtime.
4. **Stale `__pycache__` entries** for the previously deleted `rag` / `qa_metrics`
   / `test_rag` modules sit under `src/` and `tests/`; ignored by git, safe to
   delete.
5. **`dataset/finalize_dataset.py`, `make_inputs.py`, `make_ie_gold.py`** document
   how the corpus and gold labels were generated. Re-run them only when
   regenerating the corpus, and recompute every metric afterwards.
6. **Remote URL moved.** GitHub answers
   `git@github.com:llogn11245/Golden-Owl-Assignment.git` for the configured
   `GoldenOwlAssignment` path. `git remote set-url` is harmless and not yet done.

## Gotchas worth knowing before the next change

- Editing `prompts/answer_question.md` changes its sha1 (the QA prompt version)
  and re-bills every question; editing `prompts/information_extraction.md` or
  `resume.schema.json` changes `PromptBuilder.version` and re-bills extraction.
- Any chunking, tokenizer or roster change re-bills the QA side too, because the
  QA cache key is the rendered prompt (which contains the retrieved text).
- `rag.top_pages` bounds `evaluation.recall_ks`: a Recall@K larger than the number
  of delivered pages cannot exceed the smaller cut-off, so keep `recall_ks ≤
  top_pages` (currently 6 and `[1, 3, 5]`).
- `config.yaml` throttles to 1 request/second and retries 408/429/5xx; a full
  `ask --refresh` over 43 questions takes ~70 s and is dominated by model latency.
- The schema is *not* enforced by the API (DeepSeek takes JSON mode only); the
  contract is enforced by `extraction/schema_validator.py` plus one repair call.
  A resume that still fails validation is written as an empty but valid object and
  counted `failed` — never silently scored as `ok`.
- `evaluation/ie_metrics.py` uses fuzzy matching (0.90 for strings, 0.50 to pair
  records) with documented leniencies for degree prefixes and date precision;
  `strict` re-scores without them and is the number to quote when in doubt.
- Tests must stay offline: `tests/support.py::FakeLLM` (which now records prompts)
  stands in for the client, OCR tests use generated arrays, and no test touches
  `dataset/resumes` other than copying one text PDF.
