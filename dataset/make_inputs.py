#!/usr/bin/env python3
"""
make_inputs.py — give every resume in dataset/resumes/ a random input type so
the dataset mixes text PDFs, scanned PDFs and page images (JPG).

Just run it:

    python make_inputs.py

Behaviour
---------
For each resume the script keeps a target balance of the three input types
(see TARGET below). Resumes that are already scanned are left as scanned, and
the remaining text PDFs are split so that the FINAL counts line up with the
target — so you don't end up with too many scanned PDFs just because a chunk
of the dataset was scanned beforehand.

    keep    -> stays a text-based PDF
    scanned -> text PDF becomes an image-only PDF (overwrites resume.pdf)
    image   -> text PDF becomes page_1.jpg, page_2.jpg, ... (resume.pdf deleted)

A resume is always exactly ONE of {text PDF, scanned PDF, JPGs}: the three
outputs never coexist in the same folder.

Everything (seed, dpi, scan artifacts) is fixed at the top of the file, so a
run is reproducible. Images/scans get light scan-like noise by default so OCR
has to do real work; set SCAN_NOISE = False for perfectly clean output.
"""
from __future__ import annotations

import io
import json
import random
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageFilter

# --------------------------------------------------------------------------- #
# configuration — edit here if you want different numbers
# --------------------------------------------------------------------------- #
DATASET = Path(__file__).resolve().parent
RESUMES = DATASET / "resumes"

SEED = 42                    # fixed -> reproducible runs
DPI = 200                    # render resolution for scans / images
JPEG_QUALITY = 85
MIN_TEXT_CHARS = 40          # below this => PDF has no text layer (already scanned)

# target share of each input type in the FINAL dataset (must sum to 1)
TARGET = {
    "text_pdf": 0.34,
    "scanned_pdf": 0.33,
    "image_jpg": 0.33,
}

# scan realism (applied to anything converted)
SCAN_SKEW = True
SCAN_NOISE = True
SCAN_BLUR = True
SCAN_JPEG = True
GRAYSCALE = False            # keep colour so designed layouts survive


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def pdf_text_len(pdf_path: Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return sum(len(p.get_textpage().get_text_range().strip()) for p in doc)
    finally:
        doc.close()


def render_pages(pdf_path: Path, grayscale: bool) -> list[Image.Image]:
    doc = pdfium.PdfDocument(str(pdf_path))
    scale = DPI / 72.0
    imgs: list[Image.Image] = []
    try:
        for page in doc:
            bitmap = page.render(scale=scale)
            pil = bitmap.to_pil()
            imgs.append(pil.convert("L") if grayscale else pil.convert("RGB"))
            bitmap.close()
    finally:
        doc.close()
    return imgs


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    w, h = img.size
    if SCAN_SKEW:
        bg = 255 if img.mode == "L" else (255, 255, 255)
        img = img.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC,
                         expand=True, fillcolor=bg)
        w, h = img.size
    if SCAN_NOISE:
        px = img.load()
        dark = 0 if img.mode == "L" else (0, 0, 0)
        for _ in range(int(w * h * 0.0004)):
            px[rng.randrange(w), rng.randrange(h)] = dark
    if SCAN_BLUR:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    if SCAN_JPEG:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        buf.seek(0)
        img = Image.open(buf)
        img.load()
    return img


def images_to_image_pdf(imgs: list[Image.Image], dest: Path) -> None:
    """Write an image-only PDF (no text layer)."""
    pdf = pdfium.PdfDocument.new()
    try:
        for img in imgs:
            pimg = pdfium.PdfImage.new(pdf)
            if SCAN_JPEG:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=JPEG_QUALITY)
                buf.seek(0)
                pimg.load_jpeg(buf)
            else:
                pimg.set_bitmap(pdfium.PdfBitmap.from_pil(img))
            w_pt, h_pt = img.size[0] * 72 / 96, img.size[1] * 72 / 96
            pimg.set_matrix(pdfium.PdfMatrix().scale(w_pt, h_pt))
            page = pdf.new_page(w_pt, h_pt)
            page.insert_obj(pimg)
            page.gen_content()
            pimg.close()
            page.close()
        pdf.save(str(dest))
    finally:
        pdf.close()


def write_jpegs(imgs: list[Image.Image], dest_dir: Path) -> list[str]:
    names = []
    for i, img in enumerate(imgs, start=1):
        name = f"page_{i}.jpg"
        img.convert("RGB").save(dest_dir / name, format="JPEG", quality=JPEG_QUALITY)
        names.append(name)
    return names


def to_scanned(pdf: Path, rng: random.Random) -> str:
    imgs = [degrade(i, rng) for i in render_pages(pdf, GRAYSCALE)]
    tmp = pdf.parent / "_resume_scanned.tmp.pdf"
    images_to_image_pdf(imgs, tmp)
    tmp.replace(pdf)
    return f"scanned pdf ({len(imgs)}p)"


def to_image(pdf: Path, rng: random.Random) -> str:
    imgs = [degrade(i, rng) for i in render_pages(pdf, GRAYSCALE)]
    names = write_jpegs(imgs, pdf.parent)
    pdf.unlink()
    return f"image ({', '.join(names)})"


def update_meta(updates: dict[str, dict]) -> None:
    mp = DATASET / "metadata.json"
    if not mp.is_file() or not updates:
        return
    doc = json.loads(mp.read_text(encoding="utf-8"))
    for c in doc["cvs"]:
        if c["cv_id"] in updates:
            c.update(updates[c["cv_id"]])
    doc["input_type_distribution"] = dict(
        sorted(Counter(c.get("input_type") for c in doc["cvs"]).items()))
    mp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                  encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> int:
    assert abs(sum(TARGET.values()) - 1.0) < 1e-6, "TARGET must sum to 1.0"
    rng = random.Random(SEED)

    # ---- 1. classify the current state of every resume ------------------- #
    dirs = sorted(d for d in RESUMES.iterdir() if d.is_dir())
    state: dict[str, str] = {}          # cid -> text|scanned|image
    for d in dirs:
        pdf = d / "resume.pdf"
        if pdf.is_file():
            state[d.name] = "scanned" if pdf_text_len(pdf) < MIN_TEXT_CHARS else "text"
        elif any(d.glob("page_*.jpg")):
            state[d.name] = "image"

    n = len(state)
    text_ids = [cv for cv, s in state.items() if s == "text"]
    fixed_scanned = sum(1 for s in state.values() if s == "scanned")
    fixed_image = sum(1 for s in state.values() if s == "image")

    print(f"\n{'='*60}")
    print(f"  make_inputs  seed={SEED}  resumes={n}  dpi={DPI}")
    print(f"  currently: text={len(text_ids)}  scanned={fixed_scanned}  image={fixed_image}")
    print(f"{'='*60}")

    # ---- 2. how many of the remaining text PDFs go where ----------------- #
    # final target counts, then subtract what is already fixed
    want_scanned = round(TARGET["scanned_pdf"] * n) - fixed_scanned
    want_image = round(TARGET["image_jpg"] * n) - fixed_image
    want_scanned = max(0, min(want_scanned, len(text_ids)))
    want_image = max(0, min(want_image, len(text_ids) - want_scanned))
    want_keep = len(text_ids) - want_scanned - want_image

    print(f"  split {len(text_ids)} text PDFs -> keep={want_keep}  "
          f"scanned={want_scanned}  image={want_image}")

    picks = (["keep"] * want_keep + ["scanned"] * want_scanned
             + ["image"] * want_image)
    rng.shuffle(picks)
    plan = dict(zip(text_ids, picks))

    # ---- 3. apply --------------------------------------------------------- #
    updates: dict[str, dict] = {}
    for cid in sorted(state):
        d = RESUMES / cid
        decision = plan.get(cid, "keep")
        pdf = d / "resume.pdf"

        if state[cid] == "scanned":
            print(f"  {cid:10} keep: scanned (already)")
            updates[cid] = {"input_type": "scanned_pdf", "text_layer": False}
            continue
        if state[cid] == "image":
            print(f"  {cid:10} keep: image (already)")
            updates[cid] = {"input_type": "image_jpg", "text_layer": False}
            continue
        if decision == "keep":
            print(f"  {cid:10} keep: text pdf")
            updates[cid] = {"input_type": "text_pdf", "text_layer": True}
        elif decision == "scanned":
            print(f"  {cid:10} {to_scanned(pdf, rng)}")
            updates[cid] = {"input_type": "scanned_pdf", "text_layer": False}
        else:
            res = to_image(pdf, rng)
            print(f"  {cid:10} {res}")
            updates[cid] = {"input_type": "image_jpg", "text_layer": False,
                            "pages": len(list(d.glob("page_*.jpg")))}

    update_meta(updates)

    # ---- 4. summary ------------------------------------------------------- #
    final = Counter(u["input_type"] for u in updates.values())
    print(f"\n{'='*60}\n  final input types")
    print(f"{'='*60}")
    for k in ("text_pdf", "scanned_pdf", "image_jpg"):
        v = final.get(k, 0)
        print(f"  {k:12} {v:>3}  ({v / max(n, 1):.0%})")
    print(f"\n✓ dataset/metadata.json updated")
    print("  re-run the notebook to restore text PDFs, or restore from backup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
