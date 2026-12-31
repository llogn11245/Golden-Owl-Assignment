# AI_USAGE.md

How AI was used, how it was prompted, and where it was wrong. Claims point at
commits, files or `metrics.json`; quotes come from the five working sessions
(78 user turns) in the CLI's session history.

## 1. Tools

**DeepSeek, running as the agent in the OpenCode CLI, was used throughout** —
for ideation and design, for coding, and for writing the documentation. It had
repository tools (read, edit, shell, tests, web search) and worked in sessions,
one task each:

| Session | Task |
| --- | --- |
| 1 | Find input data; build a generated corpus, `dataset/` + `labels/` |
| 2 | Extend the generator; write `AGENTS.md` / `HANDOFF.md` |
| 3 | Task 1: label audit, ingestion, extraction, IE evaluation, provider switch |
| 4 | `qa_gold` repair; RAG and QA evaluation; Task 2 experiments |
| 5 | Documentation: README, REPORT, AI_USAGE |

## 2. How the AI was prompted

- **Contract and repo state first.** Every task session after the rules file
  existed opens by making the agent read `GO_Assignment.md`, `AGENTS.md`,
  `HANDOFF.md` and the code — *"Phải đảm bảo được phần interface contract
  (mandatory) do sai là t ko dc chấm điểm."*
- **The human chooses the stack.** PDFium, PP-OCRv6-small on ONNX Runtime, and
  *"không dùng rule-base để phân loại dữ liệu vào các trường resume"* — so
  `ingestion/` holds geometry and `extraction/` every semantic choice.
- **Ideation, then a task split, then one task per run.** *"chia task 1 ra thành
  nhiều đầu việc ... theo sprint"*; packaging deferred explicitly. §2.2 lists
  the tasks.
- **Numbered decisions.** Open design choices came back as a numbered list and
  were answered in the same numbering — that is where the metric definitions
  came from (scalar exact match, set-based skill P/R/F1, bipartite object
  matching, null not scored).
- **Freeze the non-negotiables before an experiment.** The Task 2 brief opens
  with *"Những yêu cầu tuyệt đối không được thay đổi"*: CLI, IE metric logic, no
  `evaluation` import, deterministic metrics, BM25 kept, citations verified in
  Python.
- **Frozen files and negative scope.** *"2 file make_inputs.py
  finalize_dataset.py ... ko đụng vào"*; *"cái gì chưa làm thì ko thêm vào"*
  (after an empty `rag/` package had appeared).
- **Read-only guard on labels.** *"không thay đổi bất kì thông tin nào trong
  file này, nếu cần thay đổi hãy hỏi ý kiến"* — the agent could backfill a page
  number, nothing else.
- **Verification by command.** *"test xem có phần nào bị lỗi giữa gt với resume
  không"*; later the human re-ran everything from an empty `out/`.
- **Reading the agent's reasoning.** *"tôi đọc lại quá trình suy luận của bạn"*
  — the human read the transcript, spotted a distorted input mix, and lowered
  the scanned-PDF share.
- **One change per run, with a control.** Each Task 2 run changes one thing and
  keeps the rest fixed; `baseline_repeat` gave the noise band (answer F1 0.7234
  → 0.7173 on an identical config).
- **Cross-session memory.** *"Mục tiêu là ở session mới model có thể hiểu được
  context mà t đang làm"* — `AGENTS.md` carries the rules, `HANDOFF.md` the
  state; every later session read both.

### 2.1 Rules in `AGENTS.md`

Never report a metric you did not compute; inference must never import
`evaluation` (test-enforced); no rule-based semantic classification in Python;
the model tag is pinned with no fallback; no scaffolds or stubs; only change
what was asked; commit/push only when asked.

### 2.2 Tasks, in execution order

| # | Task | Checked by |
| --- | --- | --- |
| 1 | Corpus: 3 input forms from one generated record | input-type, page counts |
| 2 | Label format + export (`ie_gold`, `qa_gold`, job description) | key sets, 25/25 present |
| 3 | Ground-truth vs rendered-page audit; template patch; rebuild | per-value audit (`6d99321`, `5707929`) |
| 4 | Ingestion: PDF text, rasterise, OCR, preprocessing, layout | `extract`, no per-document failure |
| 5 | Extraction: prompt, client, JSON parsing, schema validation | 25/25 valid, 0 failed |
| 6 | IE evaluation: bipartite matching, P/R/F1 per input type | F1 0.9971 strict 0.9963 |
| 7 | Provider switch Qwen → Gemini → DeepSeek; restructure | `selftest`, online and offline |
| 8 | RAG: chunker, BM25 index, retrieval, answer + citations | retrieval metrics, 60 citations |
| 9 | QA evaluation: retrieval, answer, citation, refusal, cost | `eval` against `labels/` |
| 10 | Task 2: dense, hybrid, prompt, depth, budget runs | one variable per run + control |
| 11 | Documentation | every number re-derived from artefacts |

## 3. Where the AI was wrong

Each was caught by the human — a diff, a printed artefact, the test suite, or a
single resume checked against its label — not by the agent's confidence.

**1. Labels contained values no page ever showed.** Labels were exported from
the record, but a template only draws what it has room for: six had no Projects
section, most never rendered `gpa`, three cut the skills list to 8–10–12
entries, two had no Certifications. Those values were unreachable and capped
recall before any model call. The human spotted a project in the ground truth
that was not printed on the resume; fixed by patching templates and regenerating
(`6d99321`, tooling pruned in `5707929`). Exporting a label is not the same as
checking it is observable.

**2. The explanation of that mismatch was wrong.** The QC script flagged values
and the agent said the scan step lost them. The human had checked the resumes:
*"tại sao bạn nói ocr cắt đi nhưng ... gt của nó thì vẫn thấy nó đúng với resume
mà"*. Re-run: every value was there; the checker compared exact strings against
raw OCR (`Ráils`/`Rails`, `Cl/CD`/`CI/CD`, values split across cells). The bug
was in the diagnostic, not the data.

**3. `qa_gold` first came from a model that never opened a resume.** Pages were
missing, so citations could not be checked. The human rewrote the file; the agent
backfilled pages, added multi-candidate questions and gave unanswerable ones
`null` citations. One citation still lacked its page and the human caught it
(`qa_028`). Final: 43 questions, 7 unanswerable, 7 multi-candidate.

**4. `gold None` printed for every extraction error.** The error list read
`errors.items[...]["gold"]`, but the key is `expected`; the table above was
correct, so it looked fine until the Markdown was read line by line. Fixed in
`b35eb35` with a test.

**5. Numbers in the draft drifted from the artefacts.** A draft of this file said
"430 pages ranked"; the sidecar says 411 ranked, 220 delivered, 191 dropped on
41 of 43 questions. A cost range and a "better on every metric" claim were also
wrong (page precision 0.959 vs 0.977). Hence the rule: no number that cannot be
recomputed.

**6. An `auto` model selector and unrequested scaffolding.** The agent added
automatic model selection with fallback and an empty `rag/` package. Rejected:
*"ko dùng auto gì hết, hardcode model"* and *"cái gì chưa làm thì ko thêm
vào"*; both are now rules.

**7. Scope creep while removing Gemini.** Asked to remove Gemini and `models/`,
the agent also edited RAG and evaluation code. *"t chỉ kêu là xử lý phần gemini
với folder models thôi mà ... revert hết lại đi"* — reverted; `9b4408d` now
does only that.

**8. A confident hypothesis, falsified by one run.** Raising `rag.top_pages`
6 → 10 was predicted to fix multi-candidate questions. Recall was identical and
so were the 43 delivered page sets: 191 of 411 ranked pages never reached the
model because `rag.max_context_chars` dropped them. The bottleneck was the
delivery budget, not depth.

**9. The first "improved" answer prompt made answers worse.** Putting the answer
first produced fragments (`AI Engineer`) and token recall fell 0.843 → 0.730. v2
(*one complete sentence naming the candidate*, *no unasked dates*) reached F1
0.847; both versions stay as a negative and a positive result.

## 4. What was not delegated

The stack, the schema, each metric definition, whether a delta is worth
shipping, and every commit stayed human. The agent proposes and measures; the
artefacts decide. No label value was invented by the agent: the IE ground truth
is the generator's record, exported unchanged by `dataset/make_ie_gold.py`. The
43 questions were written and reviewed against the rendered resumes with answer,
page and (when quotable) evidence span; an unanswerable question is scored as a
refusal, not a retrieval miss.
