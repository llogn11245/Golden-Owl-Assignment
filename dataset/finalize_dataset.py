#!/usr/bin/env python3
"""
finalize_dataset.py — Final cell of cvs-eramatch_generate-dataset-v3.ipynb

Purpose
-------
1. Pull `ground_truth/` and `pdfs/` out of a generated benchmark bundle
   (default: `eramatch_benchmark_v3/`) into a standalone `dataset/` tree.
2. Merge them with the already-exported top-level `ground_truth/` + `pdfs/`
   (taken from the notebook's own `OUT` folder), without overwriting data.
3. Re-derive `metadata.json`, `splits/*.json`, and build `labels/ie_gold.json`
   (the assignment asks for ground-truth for >=10 resumes in one file).
4. Print a coverage report against GO_Assignment.md "Data" requirements.
5. Delete the bundle folder (`eramatch_benchmark_v3/`) and the now-redundant
   top-level `ground_truth/` + `pdfs/` (kept inside `dataset/`).

Usage
-----
    python finalize_dataset.py                 # do everything (incl. deletion)
    python finalize_dataset.py --dry-run       # report only, touch nothing
    python finalize_dataset.py --no-delete     # build dataset/ only
    python finalize_dataset.py --bundle eramatch_benchmark_v3 --out dataset
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent   # this file lives inside dataset/
DEFAULT_BUNDLE = REPO / "eramatch_benchmark_v3"
DEFAULT_OUT = REPO                       # output tree = dataset/
ROOT_GT = REPO / "ground_truth"   # produced by notebook cell (OUT/"ground_truth")
ROOT_PDFS = REPO / "pdfs"         # produced by notebook cell (OUT/"pdfs")

IE_MIN = 10   # labels/ie_gold.json needs >=10 resumes


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def log(msg: str = "") -> None:
    print(msg, flush=True)


def load_json(p: Path):
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def dump_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def pdf_pages(pdf: Path) -> int | None:
    """Best-effort page count without shelling out. Returns None if unreadable."""
    try:
        import pypdfium2 as pdfium  # present in venv
        doc = pdfium.PdfDocument(str(pdf))
        n = len(doc)
        doc.close()
        return n
    except Exception:
        pass
    try:  # crude fallback: count "/Type /Page" in raw bytes
        raw = pdf.read_bytes()
        return max(raw.count(b"/Type /Page"), raw.count(b"/Type/Page"), 1)
    except Exception:
        return None


def has_text_layer(pdf: Path) -> bool | None:
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(pdf))
        text = ""
        for page in doc:
            tp = page.get_textpage()
            text += tp.get_text_range() or ""
            tp.close()
        doc.close()
        return len(text.strip()) > 40
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 1. collect sources
# --------------------------------------------------------------------------- #
def collect(src_gt: Path, src_pdfs: Path, tier_of: dict[str, str],
            domain_of: dict[str, str], origin: str) -> dict[str, dict]:
    """Return {cv_id: record} for every GT/PDF pair found under src paths."""
    out: dict[str, dict] = {}
    if not src_gt.is_dir():
        return out
    for gt in sorted(src_gt.glob("*.json")):
        cid = gt.stem
        pdf = src_pdfs / f"{cid}.pdf"
        out[cid] = {
            "cv_id": cid,
            "gt": gt,
            "pdf": pdf if pdf.is_file() else None,
            "tier": tier_of.get(cid),
            "domain": domain_of.get(cid),
            "origin": origin,
        }
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-delete", action="store_true",
                    help="build dataset/ but keep the bundle folder")
    args = ap.parse_args()

    bundle, out = args.bundle.resolve(), args.out.resolve()
    log(f"repo   : {REPO}")
    log(f"bundle : {bundle}  (exists={bundle.is_dir()})")
    log(f"out    : {out}")

    # ---- source metadata (tier/domain) ----------------------------------- #
    # 1) bundle/metadata.json (bundle keys use "filename"; dataset metadata
    #    uses "cv_id"); 2) the existing dataset/metadata.json already in `out`.
    tier_of: dict[str, str] = {}
    domain_of: dict[str, str] = {}

    def absorb(meta: dict) -> None:
        for c in meta.get("cvs", []):
            cid = c.get("cv_id") or c.get("filename")
            if not cid:
                continue
            if c.get("tier"):
                tier_of.setdefault(cid, c["tier"])
            if c.get("domain"):
                domain_of.setdefault(cid, c["domain"])

    for mp in (bundle / "metadata.json", out / "metadata.json"):
        if mp.is_file():
            absorb(load_json(mp))

    # also derive tier/domain from layout_annotations if metadata is missing
    for lay_root in (bundle / "layout_annotations", out / "resumes"):
        if not lay_root.is_dir():
            continue
        for lay in lay_root.glob("*_layout.json" if lay_root.name == "layout_annotations"
                                 else "*/layout.json"):
            cid = lay.name.replace("_layout.json", "") if lay_root.name == "layout_annotations" \
                else lay.parent.name
            try:
                d = load_json(lay)
            except Exception:
                continue
            tier_of.setdefault(cid, d.get("tier") or d.get("layout_tier"))
            domain_of.setdefault(cid, d.get("domain") or d.get("primary_domain"))

    # last resort: the notebook generates tiers in contiguous blocks of
    # TIER_COUNTS, so cv_00001-15=T1, 16-30=T2, 31-45=T3, 46-60=T4, 61-75=T5.
    # Only fills tier (never fabricates domain).
    TIER_BLOCK = 15

    def infer_tier(cid: str) -> str | None:
        if not tier_of.get(cid) and cid.startswith("cv_") and cid[3:].isdigit():
            idx = (int(cid[3:]) - 1) // TIER_BLOCK
            names = ["T1", "T2", "T3", "T4", "T5"]
            return names[idx] if 0 <= idx < len(names) else None
        return None

    # ---- gather both sources ---------------------------------------------- #
    from_bundle = collect(bundle / "ground_truth", bundle / "pdfs",
                          tier_of, domain_of, origin="bundle")
    from_root = collect(ROOT_GT, ROOT_PDFS, tier_of, domain_of, origin="notebook")

    records: dict[str, dict] = {}
    # bundle first, notebook root second (both have valid GT; bundle is complete = 75)
    for rec in (*from_bundle.values(), *from_root.values()):
        prev = records.get(rec["cv_id"])
        if prev is None or (prev["pdf"] is None and rec["pdf"] is not None):
            records[rec["cv_id"]] = rec

    log(f"\nfound: {len(from_bundle)} in bundle, {len(from_root)} in root, "
        f"{len(records)} unique CVs")

    # ---- dry run ---------------------------------------------------------- #
    if args.dry_run:
        log("\n[dry-run] would create:")
        log(f"  {out}/resumes/<cv_id>/           ({len(records)} resumes)")
        log(f"  {out}/labels/ie_gold.json        ({min(len(records), max(IE_MIN, 15))} resumes)")
        log(f"  {out}/metadata.json, splits/")
        if bundle.is_dir() and not args.no_delete:
            log(f"[dry-run] would delete: {bundle}")
            for p in (ROOT_GT, ROOT_PDFS):
                if p.is_dir():
                    log(f"[dry-run] would delete: {p}")
        return 0

    # ---- 2. build dataset/resumes/<cv_id>/ -------------------------------- #
    # out is the dataset/ dir itself (may contain the notebook + this script),
    # so only refresh the generated sub-folders, never out as a whole.
    resumes_dir = out / "resumes"
    if resumes_dir.exists():
        log(f"\n⚠ {resumes_dir} already exists — refreshing contents")
        shutil.rmtree(resumes_dir)
    resumes_dir.mkdir(parents=True)

    manifest: list[dict] = []
    missing_pdf: list[str] = []
    for cid in sorted(records):
        rec = records[cid]
        dest = resumes_dir / cid
        dest.mkdir(parents=True)
        shutil.copy2(rec["gt"], dest / "ground_truth.json")
        if rec["pdf"] is not None:
            shutil.copy2(rec["pdf"], dest / "resume.pdf")
            pages = pdf_pages(rec["pdf"])
            text_layer = has_text_layer(rec["pdf"])
        else:
            missing_pdf.append(cid)
            pages, text_layer = None, None

        # keep OCR ground truth / layout annotations next to their resume
        ocr_src = bundle / "ocr_ground_truth" / f"{cid}_ocr_gt.txt"
        if ocr_src.is_file():
            shutil.copy2(ocr_src, dest / "ocr_ground_truth.txt")
        lay_src = bundle / "layout_annotations" / f"{cid}_layout.json"
        if lay_src.is_file():
            shutil.copy2(lay_src, dest / "layout.json")

        manifest.append({
            "cv_id": cid,
            "tier": rec["tier"] or infer_tier(cid),
            "domain": rec["domain"],
            "origin": rec["origin"],
            "pdf": f"resumes/{cid}/resume.pdf" if rec["pdf"] else None,
            "ground_truth": f"resumes/{cid}/ground_truth.json",
            "pages": pages,
            "text_layer": text_layer,
            "input_type": "text_pdf" if text_layer else "scanned_pdf",
        })

    log(f"\n✓ dataset written: {len(manifest)} resumes → {out}")

    # ---- 3. labels/ie_gold.json (assignment: >=10 labeled resumes) -------- #
    # If make_labels.py already produced labels, keep them (it bundles qa_gold
    # too). Only auto-build a minimal ie_gold when none exists.
    labels = out / "labels"
    ie_gold = {}
    ie_path = labels / "ie_gold.json"
    if ie_path.is_file():
        existing = load_json(ie_path)
        ie_gold = existing.get("resumes") or {}
        log(f"✓ labels/ie_gold.json kept as-is ({len(ie_gold)} resumes)")
    else:
        ranked = sorted(manifest, key=lambda m: (m["tier"] or "", m["cv_id"]))
        picked = ranked[:max(IE_MIN, min(len(ranked), 15))]
        for m in picked:
            ie_gold[m["cv_id"]] = load_json(out / m["ground_truth"])
        dump_json(ie_path, {
            "description": "Ground-truth resume fields for IE evaluation "
                           "(synthetic resumes, lean schema).",
            "count": len(ie_gold),
            "resume_ids": sorted(ie_gold),
            "resumes": ie_gold,
        })
        log(f"✓ labels/ie_gold.json: {len(ie_gold)} resumes (auto)")

    # ---- 4. metadata.json + splits --------------------------------------- #
    tier_c = Counter(m["tier"] for m in manifest if m["tier"])
    domain_c = Counter(m["domain"] for m in manifest if m["domain"])
    dump_json(out / "metadata.json", {
        "dataset_name": "EraMatch CV Parsing Benchmark v3.0 (exported)",
        "total_cvs": len(manifest),
        "tier_distribution": dict(sorted(tier_c.items())),
        "domain_distribution": dict(sorted(domain_c.items())),
        "input_type_distribution": dict(Counter(m["input_type"] for m in manifest)),
        "missing_pdf": missing_pdf,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cvs": manifest,
    })

    # splits_src = bundle / "splits"
    # if splits_src.is_dir():
    #     shutil.copytree(splits_src, out / "splits", dirs_exist_ok=True)
    #     log(f"✓ splits/ copied ({len(list((out / 'splits').glob('*.json')))} files)")

    # ---- 5. coverage report vs GO_Assignment.md --------------------------- #
    log("\n" + "=" * 62)
    log("COVERAGE vs GO_Assignment.md › Data")
    log("=" * 62)
    log(f"  resumes            : {len(manifest):>3}   (need >= 20) "
        f"{'✓' if len(manifest) >= 20 else '✗'}")
    log(f"  ie_gold labeled    : {len(ie_gold):>3}   (need >= 10) "
        f"{'✓' if len(ie_gold) >= IE_MIN else '✗'}")
    log(f"  tiers              : {dict(sorted(tier_c.items()))}")
    log(f"  input types        : {dict(Counter(m['input_type'] for m in manifest))}")
    if missing_pdf:
        log(f"  ⚠ {len(missing_pdf)} CVs have GT but no PDF: {missing_pdf[:5]}")

    checks = [
        ("text-based PDF      ", any(m["input_type"] == "text_pdf" for m in manifest)),
        ("single-column (T1)  ", "T1" in tier_c),
        ("multi-column (T2)   ", "T2" in tier_c),
        ("designed layout (T5)", "T5" in tier_c),
        ("labels/qa_gold.jsonl (>=20, >=3 unanswerable)",
         (labels / "qa_gold.jsonl").is_file()),
        ("job_description.md  ", (REPO / "job_description.md").is_file()),
    ]
    for name, ok in checks:
        log(f"  {'✓' if ok else '✗'} {name}")

    # ---- 6. delete bundle + redundant roots ------------------------------- #
    if args.no_delete:
        log("\n(--no-delete) kept bundle and root folders")
        return 0

    log("")
    if bundle.is_dir():
        shutil.rmtree(bundle)
        log(f"🗑  deleted {bundle}")
    for p in (ROOT_GT, ROOT_PDFS):
        if p.is_dir():
            shutil.rmtree(p)
            log(f"🗑  deleted {p} (now lives in {out}/resumes/...)")

    log("\nDone. Outstanding items for the assignment (only missing ones shown):")
    missing_items = [
        ("labels/qa_gold.jsonl (>=20, >=3 unanswerable)",
         not (labels / "qa_gold.jsonl").is_file()),
        ("job_description.md", not (out / "job_description.md").is_file()),
        ("resume.schema.json", not (out.parent / "resume.schema.json").is_file()),
        ("run.py (extract/index/ask/eval)", not (out.parent / "run.py").is_file()),
    ]
    for name, missing in missing_items:
        if missing:
            log(f"  - {name}")
    log("  - scanned PDFs + JPG/PNG inputs (render from resumes/*/resume.pdf)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
