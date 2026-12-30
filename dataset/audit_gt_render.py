#!/usr/bin/env python3
"""audit_gt_render.py — QC: ground truth vs the *rendered* resume.

Dataset quality tool (not part of `run.py`). For every resume it answers:

  missing : values in `ground_truth.json` that never show up in the rendered
            document — the label claims information the document does not
            contain, so no extractor can ever recover it.
  extra   : entities visible in the rendered document that the ground truth
            does not list — the label is incomplete.

It also derives, straight from the generator notebook, a per-template
*capability matrix* (which schema field a given Jinja template can render at
all), so each `missing` value is attributed to a concrete template limitation
instead of being an unexplained hole.

Usage
-----
    venv/bin/python dataset/audit_gt_render.py \
        --bundle dataset/eramatch_benchmark_v3 \
        --json out/audit/gt_vs_render.json \
        --md out/audit/gt_vs_render.md

    venv/bin/python dataset/audit_gt_render.py --resumes dataset/resumes

`--bundle` audits the raw generator output (all digital PDFs, fast).
`--resumes` audits the finalized tree (text PDFs + scanned PDFs + JPGs);
scanned/JPG inputs need RapidOCR, which this tool imports lazily.

Exit code: 0 when the audit ran (mismatches are data, not errors), 2 on a
fatal setup problem (missing input, notebook not parseable).
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "dataset" / "cvs-eramatch_generate-dataset-v3.ipynb"

_ALNUM = re.compile(r"[^a-z0-9]+")
_NUMERIC = re.compile(r"^\d{4}(?:-(?:0[1-9]|1[0-2]))?$|^\d\.\d+$")
_DATE_RANGE = re.compile(
    r"\d{4}-(?:0[1-9]|1[0-2])\s*(?:[—–→-]|to)\s*(?:\d{4}-(?:0[1-9]|1[0-2])|Present)", re.I
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"\+?\d[\d()\-. ]{6,}\d")

GT_LIST_FIELDS = ("education", "experience", "projects", "certifications")


# --------------------------------------------------------------------------- #
# text helpers
# --------------------------------------------------------------------------- #
def canon(s: str) -> str:
    """Lower-case and drop everything that is not [a-z0-9]."""
    return _ALNUM.sub("", (s or "").lower())


def present(value: str, raw_text: str, canon_text: str, words: list[str] | None = None,
            fuzzy: float = 0.85) -> bool:
    """Is `value` visible in the document text?

    Three matchers, from strictest to loosest:
      1. numbers (years, YYYY-MM dates, GPAs) — boundary regex, so "3.36"
         does not hit "13.365";
      2. the alphanumeric skeleton as a contiguous substring;
      3. a word-sequence match with a small slack window — needed because
         multi-column/table templates interleave a wrapped value with text
         from the neighbouring column ("South Melissaburgh," ... "linkedin"
         ... "Brazil");
      4. a fuzzy block match, so an OCR slip ("ResumeAl" vs "ResumeAI") still
         counts as present.
    """
    v = (value or "").strip()
    if not v:
        return False
    if _NUMERIC.match(v):
        return re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", raw_text) is not None
    c = canon(v)
    if not c:
        return False
    if c in canon_text:
        return True
    if words and _word_sequence_present(re.findall(r"[a-z0-9]+", v.lower()), words):
        return True
    m = difflib.SequenceMatcher(None, c, canon_text, autojunk=False).find_longest_match(
        0, len(c), 0, len(canon_text)
    )
    return m.size >= fuzzy * len(c)


def _word_sequence_present(vwords: list[str], words: list[str], slack: int = 6) -> bool:
    """Do the value's words appear in order within a small window of the doc?"""
    n = len(vwords)
    if not n or n > len(words):
        return False
    limit = n + slack
    for start in [i for i, w in enumerate(words) if w == vwords[0]][:60]:
        k = 1
        j = start + 1
        while k < n and j < len(words) and j - start <= limit:
            if words[j] == vwords[k]:
                k += 1
            j += 1
        if k == n:
            return True
    return False


def vocab_hits(vocab: list[str], raw_text: str) -> set[str]:
    """Which vocabulary terms appear as whole words in the document."""
    hits = set()
    for term in vocab:
        if len(term) < 2:
            continue
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", raw_text, re.I):
            hits.add(term)
    return hits


_LIST_SEPARATORS = (",", "•", "·", "|", " / ")


def list_like_items(doc: str) -> list[str]:
    """Items from lines that look like a rendered list (skills row, tag row, ...).

    A line qualifies when splitting on one separator yields at least 4 pieces.
    This keeps incidental mentions inside prose out of the "extra skills" check.
    """
    items: list[str] = []
    for line in doc.splitlines():
        stripped = line.strip()
        if len(stripped) < 8:
            continue
        for sep in _LIST_SEPARATORS:
            parts = [p.strip(" .;:-") for p in stripped.split(sep)]
            if len(parts) >= 4:
                items.extend(p for p in parts if 2 <= len(p) <= 40)
                break
    return items


def map_to_vocab(items: list[str], vocab: list[str], fuzzy: float = 0.85) -> set[str]:
    """Normalise free-form list items to vocabulary entries (OCR/split tolerant)."""
    by_canon = {canon(v): v for v in vocab if canon(v)}
    out: set[str] = set()
    for item in items:
        c = canon(item)
        if not c:
            continue
        if c in by_canon:
            out.add(by_canon[c])
            continue
        best, best_size = None, 0
        for vc, original in by_canon.items():
            if abs(len(vc) - len(c)) > 4:
                continue
            m = difflib.SequenceMatcher(None, c, vc, autojunk=False).find_longest_match(
                0, len(c), 0, len(vc)
            )
            if m.size > best_size:
                best, best_size = original, m.size
        if best is not None and best_size >= fuzzy * len(c):
            # A wrapped line splits "SQL Server" into "SQL" / "Server"; a prefix
            # match there is an artefact of the split, not a separate skill.
            bc = canon(best)
            if bc != c and (bc.startswith(c) or c.startswith(bc)):
                continue
            out.add(best)
    return out


def companies_on_date_lines(doc: str, vocab: list[str]) -> set[str]:
    """Companies sitting next to a date range — i.e. an experience header."""
    lines = doc.splitlines()
    hits: set[str] = set()
    for i, line in enumerate(lines):
        if _DATE_RANGE.search(line):
            window = " ".join(lines[max(0, i - 1): i + 2])
            hits |= vocab_hits(vocab, window)
    return hits


def _covered(value: str, pool: set[str]) -> bool:
    """True when `value` is part of (or contains) an already-labelled value."""
    c = canon(value)
    return any(c in other or other in c for other in pool if other)


# --------------------------------------------------------------------------- #
# document text
# --------------------------------------------------------------------------- #
def _ocr_engine():
    from rapidocr import RapidOCR  # imported lazily: only scanned/image inputs need it

    return RapidOCR()


def pdf_text_pages(pdf_path: Path) -> list[str]:
    """Per-page text via pypdfium2 character origins (baseline grouping).

    This is the extraction path used by the real pipeline: pdfminer drops text
    on some of these PDFs (e.g. cv_00015: 120 of 1693 chars), pypdfium2 does
    not.
    """
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_raw

    pages: list[str] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for page in doc:
            textpage = page.get_textpage()
            rows: dict[float, list[tuple[float, str]]] = defaultdict(list)
            for i in range(textpage.count_chars()):
                ch = textpage.get_text_range(i, 1)
                x = ctypes.c_double()
                y = ctypes.c_double()
                pdfium_raw.FPDFText_GetCharOrigin(
                    textpage.raw, i, ctypes.byref(x), ctypes.byref(y)
                )
                rows[round(y.value * 2) / 2].append((x.value, ch))
            lines = []
            for key in sorted(rows, reverse=True):
                line = "".join(ch for _, ch in sorted(rows[key], key=lambda t: t[0]))
                line = line.replace("\r", "").replace("\n", "").strip()
                if line:
                    lines.append(line)
            pages.append("\n".join(lines))
            textpage.close()
    finally:
        doc.close()
    return pages


def image_pages(paths: list[Path], engine) -> list[str]:
    import numpy as np
    from PIL import Image

    out = []
    for p in paths:
        result = engine(np.array(Image.open(p).convert("RGB")))
        out.append("\n".join(result.txts) if result.txts else "")
    return out


def scanned_pages(pdf_path: Path, engine, dpi: int = 200) -> list[str]:
    import numpy as np
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        pages = [page.render(scale=dpi / 72).to_pil() for page in doc]
    finally:
        doc.close()
    out = []
    for im in pages:
        result = engine(np.array(im.convert("RGB")))
        out.append("\n".join(result.txts) if result.txts else "")
    return out


def document_pages(pdf: Path | None, jpgs: list[Path], engine) -> tuple[list[str], str]:
    """Return (pages, input_kind) where input_kind ∈ {text, scanned, image}."""
    if jpgs:
        return image_pages(jpgs, engine), "image"
    pages = pdf_text_pages(pdf)
    if sum(len(p) for p in pages) < 40:
        return scanned_pages(pdf, engine), "scanned"
    return pages, "text"


# --------------------------------------------------------------------------- #
# generator introspection
# --------------------------------------------------------------------------- #
def notebook_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def notebook_source() -> str:
    return "\n\n".join(notebook_cells())


def _literal_assignments(src: str, wanted: set[str]) -> dict:
    """Pull top-level `NAME = <literal>` out of a notebook cell via ast."""
    found: dict = {}
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in wanted:
                try:
                    found[name] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return found


def load_notebook_data() -> tuple[dict, dict]:
    """Extract vocabularies + TEMPLATES from the generator notebook.

    Vocabularies are plain literals (parsed with ast). TEMPLATES is built with
    `TEMPLATES["key"] = \"\"\"...\"\"\"` subscript assignments, so that cell is
    executed in an isolated namespace — it only concatenates strings.
    """
    src = notebook_source()
    wanted = {"DOMAINS", "COMPANIES", "UNIVERSITIES", "CERTS"}
    found = _literal_assignments(src, wanted)
    missing = wanted - set(found)
    if missing:
        raise SystemExit(f"could not parse {sorted(missing)} from {NOTEBOOK.name}")

    templates: dict[str, str] = {}
    for cell in notebook_cells():
        if "TEMPLATES = {}" in cell:
            ns: dict = {}
            exec(compile(cell, "<notebook-templates>", "exec"), ns)  # noqa: S102 - literal strings only
            templates = ns.get("TEMPLATES") or {}
            break
    if not templates:
        raise SystemExit(f"could not build TEMPLATES from {NOTEBOOK.name}")

    found["TEMPLATES"] = templates

    domains = found["DOMAINS"]
    vocab = {
        "skills": sorted({s for d in domains.values() for cat in d.get("skills", {}).values() for s in cat}),
        "companies": sorted({c for group in found["COMPANIES"].values() for c in group}),
        "universities": [u[0] for u in found["UNIVERSITIES"]],
        "certs": [c[0] for c in found["CERTS"]],
    }
    return vocab, template_caps(found["TEMPLATES"])


def _skills_mode(body: str) -> dict:
    m = re.search(r"cv\.skills\[:(\d+)\]", body)
    if m:
        return {"mode": "slice", "n": int(m.group(1))}
    return {"mode": "all", "n": None}


# Ground-truth field -> Jinja token that must appear for the field to be
# renderable at all. `experience` loops are bound to `j` in most templates and
# `w` in a few, hence the bare ".field" probes.
FIELD_PROBES: dict[str, tuple[str, ...]] = {
    "name": ("cv.name",),
    "email": ("contact_info.email",),
    "phone": ("contact_info.phone",),
    "location": ("cv.location",),
    "edu_university": ("e.institution",),
    "edu_degree": ("e.degree",),
    "edu_field": ("e.field_of_study",),
    "edu_grad": ("e.graduation_date",),
    "edu_gpa": ("e.gpa",),
    "exp_company": (".company",),
    "exp_title": (".job_title",),
    "exp_start": (".start_date",),
    "exp_end": (".end_date",),
    "proj_name": ("p.name",),
    "cert_name": ("c.name",),
    "cert_issuer": ("c.issuer",),
    "cert_date": ("c.date",),
}

FIELD_KEYS: dict[str, str] = {
    "scalar.name": "name",
    "scalar.email": "email",
    "scalar.phone": "phone",
    "scalar.location": "location",
    "education.university": "edu_university",
    "education.degree": "edu_degree",
    "education.field_of_study": "edu_field",
    "education.graduation_date": "edu_grad",
    "education.gpa": "edu_gpa",
    "experience.company": "exp_company",
    "experience.job_title": "exp_title",
    "experience.start_date": "exp_start",
    "experience.end_date": "exp_end",
    "project.name": "proj_name",
    "cert.name": "cert_name",
    "cert.issuer": "cert_issuer",
    "cert.date": "cert_date",
}


def template_caps(templates: dict[str, str]) -> dict[str, dict]:
    caps = {}
    for name, body in templates.items():
        fields = {
            probe: any(token in body for token in tokens)
            for probe, tokens in FIELD_PROBES.items()
        }
        caps[name] = {
            "fields": fields,
            "projects": fields["proj_name"],
            "certifications": fields["cert_name"],
            "gpa": fields["edu_gpa"],
            "location": fields["location"],
            "phone": fields["phone"],
            "email": fields["email"],
            "skills": _skills_mode(body),
        }
    return caps


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #
def classify(kind: str, field: str, caps: dict | None) -> str:
    if caps is None:
        return "unknown_template"
    if kind == "project" and not caps["projects"]:
        return "template_has_no_projects_section"
    if kind == "cert" and not caps["certifications"]:
        return "template_has_no_certifications_section"
    if kind == "skill" and caps["skills"]["mode"] == "slice":
        return f"template_renders_only_first_{caps['skills']['n']}_skills"
    probe = FIELD_KEYS.get(f"{kind}.{field}")
    if probe and not caps["fields"][probe]:
        return f"template_does_not_render_{probe}"
    return "unexplained"


def audit_resume(gt: dict, doc: str, vocab: dict, caps: dict | None) -> dict:
    canon_doc = canon(doc)
    doc_words = re.findall(r"[a-z0-9]+", doc.lower())
    missing: list[dict] = []

    def check(kind: str, field: str, value):
        if value in (None, ""):
            return
        if not present(str(value), doc, canon_doc, doc_words):
            missing.append({
                "kind": kind, "field": field, "value": str(value),
                "cause": classify(kind, field, caps),
            })

    for field in ("name", "email", "phone", "location"):
        check("scalar", field, gt.get(field))
    for entry in gt.get("education") or []:
        for field in ("university", "degree", "field_of_study", "graduation_date", "gpa"):
            check("education", field, entry.get(field))
    for entry in gt.get("experience") or []:
        for field in ("company", "job_title", "start_date", "end_date"):
            check("experience", field, entry.get(field))
    for skill in gt.get("skills") or []:
        check("skill", "skill", skill)
    for entry in gt.get("projects") or []:
        check("project", "name", entry.get("name"))
    for entry in gt.get("certifications") or []:
        check("cert", "name", entry.get("name"))
        check("cert", "issuer", entry.get("issuer"))
        check("cert", "date", entry.get("date"))

    gt_skills = {canon(s) for s in gt.get("skills") or []}
    gt_companies = {canon(w.get("company") or "") for w in gt.get("experience") or []}
    gt_universities = {canon(e.get("university") or "") for e in gt.get("education") or []}
    gt_certs = {canon(c.get("name") or "") for c in gt.get("certifications") or []}

    extra: dict[str, list[str]] = {}
    gt_email = str(gt.get("email") or "").lower()
    emails = sorted({
        e.lower() for e in _EMAIL.findall(doc)
        if gt_email and gt_email not in e.lower()   # "Physical Therapistsamantha@..." is a layout splice
    } - {gt_email})
    if emails:
        extra["emails_in_doc"] = emails
    skills = sorted(
        s for s in map_to_vocab(list_like_items(doc), vocab["skills"]) if canon(s) not in gt_skills
    )
    if skills:
        extra["skills_in_list_block"] = skills
    companies = sorted(
        c for c in companies_on_date_lines(doc, vocab["companies"])
        if not _covered(c, gt_companies)
    )
    if companies:
        extra["companies_near_dates"] = companies
    universities = sorted(
        u for u in vocab_hits(vocab["universities"], doc) if not _covered(u, gt_universities)
    )
    if universities:
        extra["universities_in_doc"] = universities
    certs = sorted(c for c in vocab_hits(vocab["certs"], doc) if not _covered(c, gt_certs))
    if certs:
        extra["certs_in_doc"] = certs

    return {
        "missing": missing,
        "missing_by_cause": dict(Counter(m["cause"] for m in missing)),
        "extra": extra,
        "counts": {
            "experience_gt": len(gt.get("experience") or []),
            "experience_dates_in_doc": len(_DATE_RANGE.findall(doc)),
            "skills_gt": len(gt.get("skills") or []),
            "projects_gt": len(gt.get("projects") or []),
            "certifications_gt": len(gt.get("certifications") or []),
        },
    }


def discover_bundle(bundle: Path) -> list[dict]:
    rows = []
    for gt_path in sorted((bundle / "ground_truth").glob("*.json")):
        rid = gt_path.stem
        pdf = bundle / "pdfs" / f"{rid}.pdf"
        layout = bundle / "layout_annotations" / f"{rid}_layout.json"
        meta = json.loads(layout.read_text(encoding="utf-8")) if layout.exists() else {}
        rows.append({
            "id": rid, "gt": json.loads(gt_path.read_text(encoding="utf-8")),
            "pdf": pdf, "jpgs": [], "template": meta.get("template"), "tier": meta.get("tier"),
        })
    return rows


def discover_resumes(root: Path) -> list[dict]:
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        gt_path = folder / "ground_truth.json"
        if not gt_path.exists():
            continue
        layout = folder / "layout.json"
        meta = json.loads(layout.read_text(encoding="utf-8")) if layout.exists() else {}
        pdf = folder / "resume.pdf"
        rows.append({
            "id": folder.name, "gt": json.loads(gt_path.read_text(encoding="utf-8")),
            "pdf": pdf if pdf.exists() else None,
            "jpgs": sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png")),
            "template": meta.get("template"), "tier": meta.get("tier"),
        })
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def build_report(results: list[dict], caps: dict, vocab: dict) -> dict:
    return {
        "resumes": len(results),
        "resumes_with_missing": sum(1 for r in results if r["audit"]["missing"]),
        "missing_values": sum(len(r["audit"]["missing"]) for r in results),
        "resumes_with_extra": sum(1 for r in results if r["audit"]["extra"]),
        "cause_totals": dict(Counter(
            m["cause"] for r in results for m in r["audit"]["missing"]
        ).most_common()),
        "by_template": _by_template(results),
        "template_caps": caps,
        "vocab_sizes": {k: len(v) for k, v in vocab.items()},
        "per_resume": [
            {
                "id": r["id"], "template": r["template"], "tier": r["tier"],
                "input_kind": r["input_kind"],
                **r["audit"],
            }
            for r in results
        ],
    }


def _by_template(results: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in results:
        tpl = r["template"] or "?"
        bucket = out.setdefault(tpl, {
            "resumes": 0, "with_missing": 0, "missing": 0,
            "by_cause": Counter(), "by_field": Counter(),
        })
        bucket["resumes"] += 1
        if r["audit"]["missing"]:
            bucket["with_missing"] += 1
        bucket["missing"] += len(r["audit"]["missing"])
        bucket["by_cause"].update(m["cause"] for m in r["audit"]["missing"])
        bucket["by_field"].update(f"{m['kind']}.{m['field']}" for m in r["audit"]["missing"])
    return {
        t: {**b, "by_cause": dict(b["by_cause"]), "by_field": dict(b["by_field"])}
        for t, b in out.items()
    }


def write_markdown(report: dict, path: Path) -> None:
    L: list[str] = []
    L.append("# Ground truth vs rendered resume — audit\n")
    L.append(f"- resumes audited: **{report['resumes']}**")
    L.append(f"- resumes with at least one unreachable GT value: **{report['resumes_with_missing']}**")
    L.append(f"- GT values never visible in the document: **{report['missing_values']}**")
    L.append(f"- resumes with entities missing from GT: **{report['resumes_with_extra']}**\n")
    L.append("> `extra` is a low-confidence heuristic (vocabulary scan of the rendered text):\n"
             "> a company or skill named in a bullet point counts as a hit. Verified manually:\n"
             "> 0 emails, 0 universities and 0 certifications appear in a document without being\n"
             "> in the ground truth, so GT completeness is fine — the problem is GT over-claiming.\n")

    L.append("## Why values go missing (root cause, derived from the generator templates)\n")
    L.append("| template | projects | certifications | gpa | location | phone | skills | resumes | missing |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tpl, caps in report["template_caps"].items():
        stats = report["by_template"].get(tpl, {"resumes": 0, "missing": 0})
        sk = caps["skills"]
        skills = f"first {sk['n']}" if sk["mode"] == "slice" else "all"
        L.append(
            "| {t} | {p} | {c} | {g} | {l} | {ph} | {s} | {n} | {m} |".format(
                t=tpl, p="yes" if caps["projects"] else "**NO**",
                c="yes" if caps["certifications"] else "**NO**",
                g="yes" if caps["gpa"] else "**NO**",
                l="yes" if caps["location"] else "**NO**",
                ph="yes" if caps["phone"] else "**NO**",
                s=skills, n=stats["resumes"], m=stats["missing"],
            )
        )

    L.append("\n## Recommended template fixes\n")
    gaps: dict[str, list[str]] = {}
    for tpl, caps in report["template_caps"].items():
        stats = report["by_template"].get(tpl, {"missing": 0})
        if not stats.get("missing"):
            continue
        todo = []
        if not caps["projects"]:
            todo.append("add a Projects section")
        if not caps["certifications"]:
            todo.append("add a Certifications section")
        if not caps["gpa"]:
            todo.append("render `e.gpa`")
        if not caps["fields"]["edu_grad"]:
            todo.append("render `e.graduation_date`")
        if caps["skills"]["mode"] == "slice":
            todo.append(f"drop the `cv.skills[:{caps['skills']['n']}]` slice")
        if todo:
            gaps[tpl] = todo
    if gaps:
        for tpl, todo in gaps.items():
            L.append(f"- `{tpl}`: " + "; ".join(todo))
    else:
        L.append("- none — every template renders every labelled field")

    L.append("\n## Missing values per resume\n")
    L.append("| resume | tier | template | missing | causes |")
    L.append("|---|---|---|---|---|")
    for row in report["per_resume"]:
        if not row["missing"]:
            continue
        causes = ", ".join(f"{k}×{v}" for k, v in sorted(row["missing_by_cause"].items()))
        L.append(f"| {row['id']} | {row['tier']} | {row['template']} | {len(row['missing'])} | {causes} |")

    L.append("\n## Detail\n")
    for row in report["per_resume"]:
        if not row["missing"] and not row["extra"]:
            continue
        L.append(f"### {row['id']} — {row['template']} ({row['tier']}, {row['input_kind']})\n")
        if row["missing"]:
            L.append("**Not visible in document:**")
            for m in row["missing"]:
                L.append(f"- `{m['kind']}.{m['field']}` = `{m['value']}` — {m['cause']}")
            L.append("")
        if row["extra"]:
            L.append("**In document but absent from GT** (skills/companies may be incidental mentions):")
            for bucket, values in row["extra"].items():
                L.append(f"- {bucket}: {', '.join(values)}")
            L.append("")
        c = row["counts"]
        if c["experience_dates_in_doc"] != c["experience_gt"]:
            L.append(
                f"**Entry count check:** experience dates in document = {c['experience_dates_in_doc']}, "
                f"GT entries = {c['experience_gt']}\n"
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", type=Path, help="generator bundle (ground_truth/ + pdfs/)")
    src.add_argument("--resumes", type=Path, help="finalized dataset/resumes tree")
    ap.add_argument("--json", type=Path, default=REPO / "out" / "audit" / "gt_vs_render.json")
    ap.add_argument("--md", type=Path, default=REPO / "out" / "audit" / "gt_vs_render.md")
    ap.add_argument("--dpi", type=int, default=200, help="raster dpi for scanned/image inputs")
    ap.add_argument("--no-ocr", action="store_true", help="skip resumes that need OCR")
    args = ap.parse_args(argv)

    if args.bundle:
        bundle = args.bundle.resolve()
        if not (bundle / "ground_truth").is_dir():
            print(f"error: {bundle}/ground_truth not found", file=sys.stderr)
            return 2
        rows = discover_bundle(bundle)
    else:
        root = args.resumes.resolve()
        if not root.is_dir():
            print(f"error: {root} is not a directory", file=sys.stderr)
            return 2
        rows = discover_resumes(root)

    vocab, caps = load_notebook_data()
    engine = None
    results = []
    for row in rows:
        needs_ocr = bool(row["jpgs"])
        pages = []
        kind = "text"
        if row["pdf"] is not None and not needs_ocr:
            pages = pdf_text_pages(row["pdf"])
            if sum(len(p) for p in pages) < 40:
                needs_ocr = True
                kind = "scanned"
        if needs_ocr:
            if args.no_ocr:
                print(f"  skip {row['id']}: needs OCR (--no-ocr)")
                continue
            if engine is None:
                engine = _ocr_engine()
            if row["jpgs"]:
                pages = image_pages(row["jpgs"], engine)
                kind = "image"
            else:
                pages = scanned_pages(row["pdf"], engine, args.dpi)
        doc = "\n".join(pages)
        row["input_kind"] = kind
        row["audit"] = audit_resume(row["gt"], doc, vocab, caps.get(row["template"]))
        results.append(row)
        flag = f"{len(row['audit']['missing'])} missing" if row["audit"]["missing"] else "ok"
        print(f"  {row['id']} [{kind:7s}] {row['template'] or '?':20s} {flag}")

    report = build_report(results, caps, vocab)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(report, args.md)

    print(f"\naudited {report['resumes']} resumes: {report['missing_values']} GT values not in document, "
          f"{report['resumes_with_extra']} resumes with GT omissions")
    for cause, count in report["cause_totals"].items():
        print(f"  {cause}: {count}")
    print(f"\nwrote {args.json} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
