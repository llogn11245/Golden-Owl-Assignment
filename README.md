# Resume Intelligence System

This project turns a folder of resumes into structured candidate profiles, and then lets you ask questions about those candidates with retrieved information.

## What it does

- **Reads resumes however they arrive:** Text PDFs, scanned PDFs and page photos
  (JPG/PNG), including multi-column and  designed layouts.
- **Builds one structured profile per candidate:** Contact details, education,
  work experience, skills, projects and certifications, in a fixed JSON shape that
  downstream tools can consume without guessing.
- **Answers questions across the whole candidate pool:** Single-candidate,
  multi-candidate and comparison questions, answered in one short sentence.
- **Citation with every answer:** Every answer cites the resume, the page and a verbatim
  quote from that page, so a reviewer can verify it in seconds.
- **Refuses when the answer is not there:** No guessing, no plausible-sounding
  filler; absent information is reported as absent.
- **Scoring:** Field-level extraction quality, retrieval quality, answer
  correctness, citation accuracy, refusal behaviour, plus the measured latency and
  cost of every stage. All scoring is deterministic and reproducible with one
  command, so the numbers can be re-checked rather than trusted.

How each score is computed, the improvement experiments and the error analysis
are in `REPORT.md`.

## Project structure

```
.
├── run.py
├── config.yaml
├── resume.schema.json
├── requirements.txt
├── .env.example
├── prompts/
│   ├── information_extraction.md
│   └── answer_question.md
├── src/resume_intelligence/
│   ├── config.py
│   ├── ingestion/
│   ├── extraction/
│   ├── rag/
│   ├── evaluation/
│   └── pipeline.py
├── dataset/
│   └── resumes/
├── labels/
├── tests/
├── Dockerfile
├── .dockerignore
├── REPORT.md
├── AI_USAGE.md
└── out/
```

## Requirements

- Python 3.10, Linux or macOS, CPU only — no GPU and no local model server.
- A `DEEPSEEK_API_KEY`
- About 720 MB of disk for the virtualenv, plus 133 MB for the local embedding model on the shipped configuration (downloaded once, on the first `index`).

### Dataset layout

Both `extract` and `index` accept any directory; the shipped corpus looks like
this:

```text
dataset/resumes/                     one folder per resume (= resume_id)
├── cv_00001/
│   ├── resume.pdf                   either one PDF ...
│   ├── layout.json                  generator annotation, ignored by the pipeline
│   └── ground_truth.json            generator labels, ignored by the pipeline
├── cv_00003/
│   ├── page_1.jpg                   ... or the page images of one resume...
│   ├── page_2.jpg                   ... ordered by the page number
│   ├── layout.json
│   └── ground_truth.json
└── ...
```

- One resume per folder; the folder name becomes the output file name
  (`out/extracted/<resume_id>.json`). A folder must contain one `.pdf` or at
  least one `.jpg`/`.jpeg`/`.png`.
- A flat directory works too: every PDF in it is one resume (id = file stem), and
  images are grouped into one resume per `<name>_page_<n>` / `<name>_img_<n>`
  filename pattern.
- Whether a PDF is read as text or OCR'd is decided by its text layer (under
  `ocr.min_text_chars: 40` → scanned), never by the file name.
- `eval` reads only `labels/ie_gold.json` and `labels/qa_gold.jsonl`; everything
  else in a resume folder is ignored.

## Setup


### Option A — local virtualenv

```bash
python3 -m venv venv                      # Python 3.10
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # then set DEEPSEEK_API_KEY=sk-...
python3 run.py selftest --offline         # install sanity check, no API call
```

### Option B — Docker image

```bash
docker build -t resume-intelligence .
cp .env.example .env                      # then set DEEPSEEK_API_KEY=sk-...
docker run --rm resume-intelligence selftest --offline
```

### Task 1 vs Task 2 — one configuration switch

Both tasks run the same code; the difference is `rag.retrieval` in `config.yaml`:

| Task | `rag.retrieval` | Extra download | Index build (warm page cache) |
| --- | --- | --- | --- |
| Task 1 — BM25 baseline | `bm25` | none | 0.09 s |
| Task 2 — shipped config | `hybrid` | 133 MB embedder | 4.7 s |

`bm25` is the fully offline path: no embedder, no `out/index/dense.json`.
`dense` and `hybrid` are the Task 2 paths, and a plain `index` builds the dense
vectors if they are missing. The answer prompt is a single file
(`prompts/answer_question.md`) — the repo ships the Task 2 version, the baseline
prompt is in git history. Every Task 2 experiment kept the exact config it ran
with in `out/experiments/<id>/config.snapshot.yaml`. Results for both tasks are
in `REPORT.md`.

## How to run

Run in this order: `index` reads `out/extracted/` to build the candidate roster,
so `extract` must come first.

```bash
# 1. One validated JSON per resume (billed: ~117 s, USD 0.0057 for 25 resumes)
python3 run.py extract --input dataset/resumes --output out/extracted

# 2. Build the retrieval index (local, no API call)
python3 run.py index --input dataset/resumes

# 3. Answer questions, one JSON line per question
python3 run.py ask --questions labels/qa_gold.jsonl \
                           --output out/answers/answers.jsonl

# 4. Score everything against labels/ (writes out/metrics/metrics.{json,md})
python3 run.py eval --labels labels/
```

### Running on Docker

Same four commands, prefixed with the container run line. Mount `out/` so
results, caches and the embedder survive `--rm`:

```bash
docker run --rm --env-file .env -v "$PWD/out:/app/out" resume-intelligence \
    extract --input dataset/resumes --output out/extracted

docker run --rm --env-file .env -v "$PWD/out:/app/out" resume-intelligence \
    index --input dataset/resumes

docker run --rm --env-file .env -v "$PWD/out:/app/out" resume-intelligence \
    ask --questions labels/qa_gold.jsonl --output out/answers/answers.jsonl

docker run --rm --env-file .env -v "$PWD/out:/app/out" resume-intelligence \
    eval --labels labels/
```

Paths are relative to `/app`, where the repository lives inside the image.
`--env-file` is needed by `extract` and `ask`; `index` and `eval` run without it.
The first `index` downloads the 133 MB embedder into the mounted
`out/cache/models/`, so the container needs network access once. To score a
corpus that is not the one baked into the image, mount it over the copy:
`-v "$PWD/dataset:/app/dataset:ro"`.

An answer line is exactly the contract:

```json
{"id": "qa_001", "answer": "Michelle Miles is a Design Lead at Anthropic.",
 "citations": [{"resume_id": "cv_00001", "page": 1,
                "quote": "… Design Lead\nAnthropic(full-time) …"}],
 "answerable": true}
```

Exit codes: `0` ok, `1` partial (some resume failed / a labelled resume has no
prediction, or answers missing while `labels/qa_gold.jsonl` exists — reports are
still written), `2` configuration or usage error.

## Models used

| Stage | Model |
| --- | --- |
| Extraction + answers | `deepseek-flash` (`api.deepseek.com`) |
| OCR | RapidOCR `PP-OCRv6-small` (det + rec ONNX) |
| Dense chunk ranking | `BAAI/bge-small-en-v1.5` @ `5c38ec7c…` |
| Keyword chunk ranking | Okapi BM25 (stdlib) |

`rag.retrieval` in `config.yaml` picks the chunk ranker: `hybrid` (shipped, BM25 +
dense fused with reciprocal rank fusion, `k = 60`), `dense` (embeddings only) or
`bm25` (fully offline).

## Expected cost and latency

Measured on this repository with the shipped configuration: 25 resumes (29 pages)
and 43 questions. Each number below is recorded by the stage that produced it —
`out/extracted/_manifest.json`, `out/index/_manifest.json`,
`out/answers/answers.manifest.json` — and `eval` copies them into
`out/metrics/metrics.json`. Re-running the four commands regenerates them.

### Per stage

| Stage | What runs | Wall time | Prompt / output tokens | Cost (USD) |
| --- | --- | ---: | ---: | ---: |
| `extract` | OCR of 16 documents + 25 DeepSeek calls | 117.4 s | 63,361 / 7,897 | 0.0057 |
| `index`, rebuild | chunking + 364 local embeddings | 4.7 s | — | 0.00 |
| `index`, nothing changed | reuse of the existing index | 0.03 s | — | 0.00 |
| `ask` | 43 DeepSeek calls over retrieved pages | 67.6 s | 237,590 / 2,198 | 0.0065 |
| `eval` | rescoring from files on disk | 0.9 s | — | 0.00 |
| **One full pass** | **all of the above** | **~190 s** | **300,951 / 10,095** | **0.0122** |

Reading the table:

- **Tokens** are prompt tokens sent / output tokens received, as the provider
  reports them in the manifest.
- Every `extract` call is billed: 25 of 25, nothing served from cache. Each call
  carries the extraction prompt, the schema and one resume's page text.
- Every `ask` call is billed too (43 of 43, local answer cache empty). Each call
  carries the answer prompt plus the retrieved pages, up to 5–6 pages per
  question.
- The total is the sum of the two API stages: 0.005719 + 0.006517 = USD 0.0122.

### Per unit

| Unit | Cost |
| --- | ---: |
| One resume extracted (0.005719 ÷ 25) | USD 0.00023 |
| One question answered (`metrics.json`) | USD 0.000152 |
| One index build, one eval | USD 0.00 |

### Latency

- `extract`: 117.4 s for 25 resumes ≈ **4.7 s per resume**. OCR dominates: 16 of
  the 25 documents are scanned or photographed, and only those go through the
  OCR engine.
- `ask`: 67.6 s for 43 questions = 1.57 s mean, **p50 1.51 s / p95 1.81 s**
  (billed calls only), because `llm.min_interval_s: 1.0` throttles to one
  request per second.
- `index` and `eval` are local: 4.7 s + 0.9 s = 5.6 s combined on a warm cache.

### What can change the total (all measured)

- **Price window.** The extract run fell in DeepSeek's off-peak window (×0.5,
  recorded in the manifest), the ask run was at peak. At peak prices the same
  extraction tokens cost USD 0.0114, i.e. double. Prices, their date and the
  multiplier live in `config.yaml` (`llm.pricing`), so any run can be re-priced
  by hand.
- **Provider prompt cache dominates ask cost.** With the same prompt and the same
  delivered pages, 229,244 of 237,590 prompt tokens were cache hits, which is why
  43 answers cost USD 0.0065. Change the prompt or the retrieved pages and every
  question pays full price: USD 0.043–0.059 for the same 43 questions
  (≈ USD 0.0011 per question).
- **Local answer cache.** A repeated `ask` with unchanged prompts makes no API
  call at all (USD 0.00); `--refresh` bypasses it. Cached answers carry no price,
  so a fully cached run reports cost as unknown.
- **Cold index.** The 4.7 s row assumes the page cache that `extract` leaves
  behind. From empty `out/`, `index` must OCR the 16 scanned/photographed
  documents and fetch the 133 MB embedder: 104.7 s measured, of which 8.3 s was
  the dense build including the download (4.6 s on a later rebuild).