#!/usr/bin/env python3
"""generate_benchmark.py — run the generator notebook without Jupyter.

The notebook (`dataset/cvs-eramatch_generate-dataset-v3.ipynb`) is the source of
truth for the synthetic corpus, but re-running it needs Jupyter and hard-codes
its output folder. This runner executes the same cells in one namespace, points
them at `--out`, and reports any CV that failed to render.

The generator is fully offline and deterministic (`Faker.seed(42)` +
`random.seed(42)` inside the notebook), so the same input always produces the
same corpus.

Usage
-----
    venv/bin/python dataset/generate_benchmark.py --out dataset/eramatch_benchmark_v4
    venv/bin/python dataset/generate_benchmark.py --out /tmp/oc/smoke --tiers T1 --per-tier 2

Output layout (same as the notebook):
    <out>/pdfs/cv_00001.pdf
    <out>/ground_truth/cv_00001.json
    <out>/layout_annotations/cv_00001_layout.json
    <out>/ocr_ground_truth/cv_00031_ocr_gt.txt   (T4 only)
    <out>/page_images/                            (empty; make_inputs.py fills it)
    <out>/splits/{train,val,test}.json
    <out>/metadata.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import types
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "dataset" / "cvs-eramatch_generate-dataset-v3.ipynb"

# index 0 of the code-cell list is the dependency-installation cell; skip it
FIRST_CELL = 1


def notebook_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK)
    ap.add_argument("--out", type=Path, required=True, help="bundle output directory")
    ap.add_argument("--tiers", nargs="*", default=None, help="subset of tiers, e.g. T1 T3 (smoke tests)")
    ap.add_argument("--per-tier", type=int, default=None, help="override the number of CVs per tier")
    args = ap.parse_args(argv)

    out = args.out.resolve()
    if (out / "pdfs").exists() and any((out / "pdfs").glob("*.pdf")):
        print(f"error: {out} already contains a bundle; pick a fresh directory", file=sys.stderr)
        return 2

    cells = notebook_cells(args.notebook)
    # Execute the cells inside a real module so pydantic can resolve forward
    # references (`Optional`, ...) from the module namespace when it builds
    # CVSchema / ContactInfo.
    module = types.ModuleType("cv_generator")
    sys.modules[module.__name__] = module
    ns: dict = module.__dict__
    t0 = time.time()

    for idx in range(FIRST_CELL, len(cells)):
        src = cells[idx]
        if "OUT = Path(" in src:
            src = re.sub(r'OUT = Path\("[^"]*"\)', f"OUT = Path({str(out)!r})", src, count=1)
            if args.tiers:
                tpl = "TIER_COUNTS = {" + ", ".join(f'"{t}": 1' for t in args.tiers) + "}"
                src = re.sub(r"TIER_COUNTS = \{[^}]*\}", tpl, src, count=1)
            if args.per_tier is not None:
                src = re.sub(
                    r"TIER_COUNTS = \{[^}]*\}",
                    "TIER_COUNTS = {" + ", ".join(f'"{t}": {args.per_tier}' for t in (args.tiers or ["T1", "T2", "T3", "T4", "T5"])) + "}",
                    src,
                    count=1,
                )
        print(f"--- cell {idx} ({len(src)} chars)")
        exec(compile(src, f"<cell {idx}>", "exec"), ns)  # noqa: S102 - the notebook is the program

    failed = ns.get("failed") or []
    all_meta = ns.get("all_meta") or []
    print(f"\ngenerated in {time.time() - t0:.1f}s -> {out}")
    print(f"  pdfs: {len(list((out / 'pdfs').glob('*.pdf')))}")
    print(f"  ground_truth: {len(list((out / 'ground_truth').glob('*.json')))}")
    if failed:
        print(f"  FAILED renders: {len(failed)} -> {failed[:10]}", file=sys.stderr)
        for item in failed[:5]:
            print(f"    {item}", file=sys.stderr)
        return 1
    if all_meta:
        print(f"  metadata entries: {len(all_meta)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
