# REPORT.md

Resume Intelligence System — Task 1 (core system) and Task 2 (controlled
experiments). Every number here comes from `python run.py eval --labels labels/`
or from scoring an experiment's answers file; nothing is estimated and an
uncomputable metric is `null`, never `0`.

## 1. Dataset

The corpus is **synthetic**: 25 CVs generated with the EraMatch CV Benchmark v3
generator (the generation notebook ships in `dataset/`, fixed seed, reproducible).
Only the generated documents are used; every label the evaluation consumes comes
from our own generation and export step, described below.

**From records to three input forms.** The generator writes one structured record
per CV and renders a document from it. We then transform each document into
exactly one of three input forms, so the same content exercises every ingestion
path:

- **text PDF** (9 documents): the rendered page with its embedded text layer;
- **scanned PDF** (8): the same page rasterised, reskewed, with light scan noise and
  no text layer;
- **page image** (8): the same page as JPG.

Result: 25 resumes, 29 pages, 1,206 labelled field values, 364 text windows.

**How the ground truth was produced.** The generator keeps the structured record
in memory, renders the template *from that record*, and exports that same record
as the ground truth. There is no second pass and no human transcription, so the
label and the pixels cannot drift apart: the rendering only positions and formats
values (a date, a degree prefix), it never substitutes a different one — which is
why the scorer keeps exactly two documented formatting leniencies and re-scores
without them in strict mode. Every record is validated at generation time (schema,
exact key sets, types) and again when the labels are exported (key sets, flat
skill list), so a malformed label would break the build instead of silently
entering the evaluation.

**Why this is accurate without hand labelling.** Three independent checks:

1. *By construction* — the label is the data that produced the page; a mismatched
   value would require the template to substitute a value, which it never does.
2. *By recovery* — the system reads **1,203 of 1,206** values back out of the
   rendered documents (micro F1 0.997); the three misses are traced individually
   (§6): two strings destroyed by OCR (`ML0ps`, a missing `C`) and one project
   split into two records. None of them is a label that contradicts the document.
3. *By contract* — labels are exported by a validator that rejects any record with
   a missing or extra key, so the label file cannot drift from the schema.

`labels/ie_gold.json` is a verbatim export of that ground truth, so it inherits
its accuracy. `labels/qa_gold.jsonl` is the one part authored by us: 43 questions
written against the rendered resumes, each with an expected answer, the expected
resume/page and (where quotable) the exact quote — 36 answerable, 7 unanswerable
because the evidence is absent, 7 spanning several candidates, 35 with a quotable
evidence span. `dataset/job_description.md` is the AI-engineer role behind the
"most relevant candidate" questions.

## 2. Architecture

![System architecture](img/architecture.png)

The figure shows the whole data path; in words:

Documents enter through three different readers (embedded text, OCR for scans,
OCR for photos) but leave the first stage in one shape: page text plus layout
blocks with bounding boxes and reading order. From there the data forks. One
branch sends the document text to the language model with the output schema and
turns the reply into a validated resume record. The other branch cuts the same
page text into overlapping windows, indexes them (keyword statistics and local
embeddings) and stores one index artefact.

A question enters the retrieval stage, is scored against those windows, and the
results are collapsed to whole pages in rank order. The top pages plus a roster
of candidates become the bounded evidence block of the answer prompt. The model
returns prose and *ids only*; Python rebuilds each citation from the chunk the id
points to, so resume id, page and quote cannot be fabricated. Answers, retrieval
sidecar and run manifests are then joined with the labels in the evaluation
stage, which is the only place labels are opened.

Between stages, everything expensive is cached on disk (OCR text, model answers,
the index), and every run records model, prompt version, index fingerprint, tokens
and cost.

## 3. Choices and why

| Part | Choice | Why this one |
| --- | --- | --- |
| Runtime | Python 3.10, stdlib where possible | one language for ingest, CLI, evaluation and tests; no service to keep running |
| Text layer + raster | PDFium (`pypdfium2`) | reads the embedded layer and rasterises the same page for OCR, so text and scanned paths share one source of truth |
| OCR | RapidOCR on ONNX Runtime, CPU only | weights ship inside the wheel: no model download, no system packages, no per-page API, deterministic offline |
| Image preparation | Pillow + headless OpenCV | contrast/scale normalisation before OCR, with a bounded side length so the engine does not downscale glyphs away |
| Model | DeepSeek `deepseek-flash`, pinned, through the LangChain DeepSeek client | JSON mode, low price, and **prompt caching**, which dominates cost here; one pinned tag keeps every run comparable |
| Output contract | JSON Schema + `jsonschema` | the API has no response schema, so validation (+ one repair round) is the actual guard, not the prompt |
| Keyword ranking | own Okapi BM25 | 364 windows: an exact full scan is instant and inspectable; a search service or ANN index would add operations with no quality gain |
| Semantic ranking | `bge-small-en-v1.5` ONNX, 384 dims | local, 133 MB, no embedding API, CPU-fast, and measurably better top-1 than BM25 |
| Storage | JSON / JSONL artefacts + manifests | every intermediate is diffable and inspectable; caches are files, not a database |
| Configuration | one `config.yaml` | changing behaviour (retrieval mode, budget, depth, thresholds) is a config edit, not a code fork — this is what makes Task 2 reproducible |
| Tests | stdlib `unittest` + a scripted fake model | 220 tests in ~7 s with no network, pinning schema, caches and the label boundary |
| Packaging | venv, optional Docker | Docker pins OCR system libraries; the code path is identical |

Deliberately **not** used: a vector database or retrieval framework (the corpus is
25 resumes — brute force is exact and free), an LLM judge (it would add an
unmeasured variable to every experiment), and automatic model/provider fallback (a
bad tag must fail loudly, otherwise the metrics describe a different model).

## 4. Evaluation — Task 1

Shipped configuration, `out/metrics/metrics.json`:

| Area | Metric | Value |
| --- | --- | ---: |
| IE (25 resumes) | micro P / R / F1 | 0.9967 / 0.9975 / 0.9971 |
| | macro F1 / strict micro F1 | 0.9959 / 0.9963 |
| | F1 by input: text PDF / scanned / image | 1.000 / 0.997 / 0.994 |
| Retrieval (35 q) | Recall@1 / @3 / @5 | 0.837 / 0.938 / 0.963 |
| | MRR / evidence coverage | 0.967 / 0.850 |
| | multi-candidate subset (7 q) R@5 | 0.817 |
| Answers (43 q) | token-F1 / token recall / correct | 0.851 / 0.874 / 0.972 |
| Citations (60) | page P / R / F1 / exact set | 0.958 / 0.902 / 0.929 / 0.917 |
| | quote verbatim / quote covers gold | 1.000 / 0.717 |
| Refusal | correct (7 unanswerable) / false (36 answerable) | 1.000 / 0.000 |
| Cost, latency | ask, 43 q / per question | 67.6 s, USD 0.0065 / p50 1.51 s |

What the numbers say:

- **Extraction is effectively solved on this corpus** (F1 0.997, strict 0.996).
  The remaining six errors are input or grouping problems, not schema violations;
  the text-PDF path is perfect, so the gap comes from OCR and layout.
- **Single-candidate retrieval is not the bottleneck** (R@5 0.963, MRR 0.967).
  The weak point is explicit: the 7 questions that need several candidates score
  0.817, and two of them miss half or more of the gold pages. That is what Task 2
  attacks.
- **Answers usually have the right facts** (correct 0.972) but not always the
  expected wording (F1 0.851, token recall 0.874); the loss is phrasing, not
  fabrication.
- **Citations are verifiable by construction** (quote verbatim 1.000) and page
  recall is 0.902; page precision 0.958 means a few non-gold pages are cited
  alongside the right ones. Quote evidence 0.717 is a structural limit: the quote
  is always the whole retrieved window, and prompt rules cannot shorten it.
- **Refusal is clean** (7/7 refusals, no false refusal), and the cost of a full
  answer pass is USD 0.0065 — the evaluation itself is free and deterministic.
- **Determinism caveat**: retrieval is deterministic for a fixed index and
  question set; answer prose and the pages it chooses to cite are not, so two runs
  of one configuration differ by a few citation points (E: page F1 0.940, recall
  0.922; default run: 0.929 / 0.902).

## 5. Task 2 — improvement experiments

### 5.1 Weakest part

Failures cluster, in this order: the **7 multi-candidate questions** (Recall@5
0.795; `qa_040` 0.50, `qa_041` 0.40), then **answer phrasing** (right candidates,
F1 0.444), then **quote support** (0.714). Extraction is not the gap, and neither
is single-candidate retrieval.

### 5.2 Proposed method

Seven controlled runs, one variable at a time, against one baseline (43 questions,
same corpus, index, model and parameters). Every change is a value in
`config.yaml`, and the run is only reproducible if the answer cache is bypassed —
so the reminder that matters:

- `rag.retrieval: bm25 | dense | hybrid` — which ranker feeds the page layer;
- `rag.hybrid.rrf_k` — fusion constant (60);
- `rag.top_pages` — how many pages are retrieved (6);
- `rag.max_context_chars` — evidence budget (15,000);
- prompt file — prompt version changes with its text, which invalidates the cache;
- after any of these, run `ask` with `--refresh` (otherwise the cached answers from
  the old settings are returned). Index-side settings are safe: the index
  fingerprint covers file metadata, chunking and ranker versions, so changing them
  rebuilds the index instead of reusing a stale one.

Each run writes `out/experiments/<id>/` with a config snapshot, answers, retrieval
sidecar, manifest and metrics. A `baseline_repeat` control re-ran the identical
config: answer F1 moved 0.7234 → 0.7173, the correct rate did not move and every
retrieval metric was identical — so **an answer-F1 delta below ~0.007 is noise**.

### 5.3 Results

| Metric | baseline BM25 | A top_pages 10 | B dense | C hybrid | D1 prompt v1 | D2 prompt v2 | E = C + D2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recall@1 | 0.8271 | 0.8271 | 0.8652 | 0.8367 | 0.8271 | 0.8271 | 0.8367 |
| Recall@3 | 0.9210 | 0.9210 | 0.9219 | 0.9376 | 0.9210 | 0.9210 | 0.9376 |
| Recall@5 | 0.9590 | 0.9590 | 0.9529 | 0.9633 | 0.9590 | 0.9590 | 0.9633 |
| MRR | 0.9500 | 0.9500 | 0.9786 | 0.9667 | 0.9500 | 0.9500 | 0.9667 |
| multi-candidate R@5 | 0.7952 | 0.7952 | 0.7643 | 0.8167 | 0.7952 | 0.7952 | 0.8167 |
| answer F1 | 0.7234 | 0.7179 | 0.7350 | 0.7255 | 0.7225 | 0.8470 | 0.8508 |
| token recall | 0.8430 | 0.8409 | 0.8540 | 0.8703 | 0.7302 | 0.8654 | 0.8780 |
| correct rate | 0.8889 | 0.8611 | 0.8611 | 0.8889 | 0.9167 | 0.9722 | 0.9722 |
| citation page P / R / F1 | .977/.843/.905 | .977/.843/.905 | .978/.863/.917 | .958/.902/.929 | .978/.882/.928 | .978/.863/.917 | .959/.922/.940 |
| quote evidence | 0.7143 | 0.7273 | 0.7593 | 0.7213 | 0.7000 | 0.7193 | 0.7213 |
| false refusal | 0.0278 | 0.0278 | 0.0278 | 0.0278 | 0.0000 | 0.0000 | 0.0000 |
| ask wall (43 q) | 70.2 s | 72.0 s | 72.7 s | 72.7 s | 68.5 s | 68.5 s | 67.9 s |
| ask cost | $0.0033 | $0.0033 | $0.0474 | $0.0432 | $0.0592 | $0.0589 | $0.0455 |

- **A — depth (`top_pages: 6 → 10`): no effect, and it proves why.** Rank order is
  unchanged, so recall is identical by construction, and the extra pages never
  reach the model: A delivered exactly the same 220 page sets as the baseline
  while **191 of 411 ranked pages were dropped by the 15,000-character budget**
  (41 of 43 questions). Depth was never the bottleneck.
- **B — dense: better top-1, worse listing.** Recall@1 0.827 → 0.865 and MRR 0.950
  → 0.979, but Recall@5 slips and multi-candidate recall *drops* to 0.764
  (`qa_040` 1 of 4 gold pages, `qa_037` 2 of 4), because near-duplicate pages of
  one candidate are promoted. Answer F1 0.735 is outside the noise band.
- **C — hybrid (RRF, k = 60): the retrieval win.** Recall@3 0.938, Recall@5 0.963,
  multi-candidate 0.817 (`qa_041` 0.40 → 0.80), page recall 0.843 → 0.902, at the
  cost of page precision 0.977 → 0.958. Answer F1 stays in the noise band: better
  retrieval alone did not improve the prose.
- **D — the answer prompt: the quality win.** v1 (answer-first, exhaustive
  enumeration, "value unstated" vs "this page does not list it") fixed `qa_028`
  (F1 0.381 → 0.706, false refusal → 0.000) and `qa_036` (0.444 → 0.762), but
  over-corrected into fragments (`qa_009` = `AI Engineer`) and unasked dates
  (`qa_012` = `SDET at Notion, from 2024-11 to Present.`), token recall 0.730. v2
  ("one complete sentence that names the candidate", "no unasked dates"): F1
  0.847, correct 0.972, page F1 0.917.
- **E — combined (hybrid + v2): the shipped setting.** Best page F1 0.940 and page
  recall 0.922, F1 0.851, no false refusal, 67.9 s, USD 0.0455. Through the
  default commands it gives page F1 0.929 and token recall 0.874
  (`out/metrics/metrics.json`); the difference is which pages the model cited, not
  retrieval.
- **Cost** is dominated by DeepSeek's prompt cache, not by retrieval: an unchanged
  prompt costs USD 0.0033 for 43 questions, any change to the delivered pages or
  prompt text USD 0.043–0.059 (USD 0.0010–0.0014 per question). Indexing is local:
  BM25 0.09 s, warm rebuild with dense vectors 4.7 s, reuse 0.03 s, first dense
  build 133 MB of ONNX weights.

**Shipped configuration:** `rag.retrieval: hybrid`, `rag.hybrid.rrf_k: 60`, prompt
v2. It is the only measured configuration better than the baseline on every recall
and answer metric, trading page precision (0.977 → 0.959). Setting
`rag.retrieval: bm25` restores Task 1 retrieval (no download, 0.09 s index, prompt
v2 still active); nothing switches automatically.

## 6. Error analysis

1. **`qa_040`, four candidates with one job title — unfixed.** Gold: Gina Carter,
   Maria Brown, Matthew Fernandez, Sherry Wood; the answer names Maria Brown and
   *Leslie Alvarado at Block* (not gold), F1 0.333. Gold pages rank 4, 5, 20, 24
   under BM25 (4, 7, 10, 12 under dense) and only 5 pages fit the budget (6 under
   dense), so two candidates never reach the model.
2. **`qa_037`, a plausible extra candidate, wrong page.** All four gold pages were
   delivered (Recall@5 1.0), but the answer replaces Shannon Hernandez with
   Brittney Campbell — whose page lists Pinecone, ChromaDB, Qdrant but not Python —
   and cites `cv_00014:p1` instead of `cv_00005:p2`: token-F1 0.536.
3. **`qa_006`, OCR leaking into a faithful answer.** The page reads `Al Engineer`
   (OCR of "AI Engineer") and the prompt says to quote values as printed, so the
   answer says "Al Engineer": F1 0.667 with the correct page.
4. **`cv_00018`, digit/letter confusion.** Gold `MLOps`, prediction `ML0ps` — the
   OCR text itself has `ML0ps`, which the model copied: one extra, one missing.
5. **`cv_00021`, a skill absent from the text.** Gold lists `C`; after OCR the list
   jumps from `Go` to `Azure Sentinel`, so the value is not there to extract.
6. **`cv_00011`, one project split into two records.** The last project became name
   `SEO Content Hub` (its description's opening words) plus the real description,
   and an extra record copied `Product Launch Campaign` into both fields: 1 wrong +
   2 extra.
7. **Quote width limits support.** `quote` is always the whole retrieved window, so
   prompt rules cannot shorten it and quote evidence stays 0.717; a model-chosen
   substring with a Python check would be needed.

## 7. Limitations

- **43 questions, 7 multi-candidate.** Evidence for this corpus and schema; the
  ±0.007 noise band is one control run.
- **Synthetic corpus.** Templated layouts and generator ground truth: F1 0.997
  says more about coverage of these templates than about arbitrary real resumes.
- **No chat UI.** `ask` answers a JSONL file in one batch — the same surface the
  evaluation uses.
- **`qa_040`-style exhaustiveness is unsolved**; quote width is not
  model-controlled.
- **One provider, one model.** An unavailable API fails the run instead of
  degrading silently; dense needs one 133 MB download unless
  `rag.embedding.local_dir` is set. Cost is only comparable at equal cache state
  (manifests carry tokens and the price basis).
- **Docker path unverified.** The image mirrors the tested venv setup; no daemon
  was available here.
