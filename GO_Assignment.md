# AI Intern Assignment – Resume Intelligence System

## Overview

Build a Resume Intelligence System that extracts structured data from resumes and answers questions about candidates through a chatbot, grounded in the source documents. Input: text-based PDFs, scanned PDFs and images (JPG/PNG).

We run your system on a private test set and re-run your evaluation. Results on unseen data and the quality of your evaluation and error analysis count far more than the number of features.

## AI tools policy

- You may use any AI tool (ChatGPT, Claude, Cursor, Copilot, …) to write code, docs and reports. We expect you to.
- You are responsible for every line. Every metric in your report must be reproducible with one command (run.py eval below).
- Optional, counts as a plus: an `AI_USAGE.md` with the tools and key prompts you used, and one place where the AI was wrong and how you noticed.
- Never report a metric you did not actually compute. Fabricated or unverifiable numbers disqualify the submission.

## Data

We provide no data. You collect, label and document your own dataset:

- At least 20 resumes covering text PDFs, scanned PDFs and images (JPG/PNG), and single-column, multi-column and designed layouts. A scan can be a printed-and-scanned or photographed PDF.
- Use public sample resumes, templates or synthetic resumes you generate. Do not use real people's resumes without their consent.
- `labels/ie_gold.json`: ground-truth fields for at least 10 resumes, labeled by you.
- `labels/qa_gold.jsonl`: at least 20 questions with expected answers and source resume/page, including at least 3 unanswerable ones.
- `job_description.md`: one target role written by you, used for "most relevant candidate" questions.
- Include the dataset in your submission and describe in the report how you collected and labeled it.

## Output format

Each extracted resume is one JSON file with at least these top-level keys: `name`, `email`, `phone`, `education`, `experience`, `skills`, `projects`, `certifications`. The last five are lists; a missing value is `null` or an empty list. Define the full structure in your own `resume.schema.json` and include it.

## Interface contract (mandatory)

We run your code on a private test set with this exact interface. If it does not run, the submission is not graded further.

```bash
# 1. Extract: one JSON file per resume, valid against your resume.schema.json
python run.py extract --input <dir> --output <dir>

# 2. Index the extracted + raw documents
python run.py index --input <dir>

# 3. Answer questions: one JSON line per question
python run.py ask --questions <file.jsonl> --output <answers.jsonl>

# 4. Reproduce every metric in your report from your labels
python run.py eval --labels labels/ --output metrics.json
```

Each answer line: `{"id", "answer", "citations": [{"resume_id", "page", "quote"}], "answerable": true|false}`.

- Provide a `Dockerfile` or a one-command setup; secrets via `.env` only (include `.env.example`).
- Local/open models and free tiers are accepted and scored the same as paid APIs. Total processing of 30 resumes on our side should cost under USD 2 if you use paid APIs; state the actual cost.

## Task 1 — Core system (required)

1. **Information extraction**: name, email, phone, education, work experience, skills, projects, certifications → JSON matching the schema. Must handle all three input types and the layouts listed under Data.
2. **RAG chatbot**: answers single-candidate, multi-candidate and comparison questions; cites resume and page; says it cannot find the answer when the information is absent.
3. **Evaluation** on your labeled dataset:
   - IE: field-level precision, recall, F1.
   - Retrieval: Recall@K and MRR.
   - QA: answer correctness, citation accuracy, and correct refusal rate on unanswerable questions.
   - State how each metric is computed. If you use an LLM as judge, say so and validate it on at least 10 items by hand.

## Task 2 — Improvement experiments (bonus)

- Find the weakest part of your system using the evaluation from Task 1 and state it with numbers.
- Propose and test at least two changes (e.g. chunking by section vs by tokens, hybrid search, reranker, vision LLM vs OCR for scanned files).
- Change one thing at a time against the same baseline; report before/after in one table, plus cost and latency.
- Explain why each change helped or did not.

## Deliverables

1. Source code with the interface above.
2. `README.md`: setup, run, models used, expected cost.
3. `REPORT.md` (max 4 pages): architecture, choices and why, evaluation results, Task 2 experiments, error analysis with at least 5 failure examples, limitations.
4. `AI_USAGE.md` (optional, a plus).

## Notes

- A partial submission that runs and is honest about what is missing beats a complete one that does not run.
