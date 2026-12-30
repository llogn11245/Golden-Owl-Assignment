#!/usr/bin/env python3
"""
make_ie_gold.py — build `labels/ie_gold.json`: the ground-truth fields
used for information-extraction (IE) evaluation, for EVERY resume in the
dataset (no sampling / limit).

Output
------
    labels/ie_gold.json
    {
        "cv_00001": { ...ground_truth.json... },
        "cv_00002": { ...ground_truth.json... },
        ...
    }

Usage
-----
    python make_ie_gold.py                 # all resumes -> labels/ie_gold.json
    python make_ie_gold.py --check         # validate the existing file
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DATASET = Path(__file__).resolve().parent        # this file lives in dataset/
RESUMES = DATASET / "resumes"
OUTPUT_PATH = DATASET.parent / "labels"   # labels/ lives at the repo root
OUT = OUTPUT_PATH / "ie_gold.json"

TOP_KEYS = {"name", "email", "phone", "location", "education",
            "experience", "skills", "projects", "certifications"}


def all_ids() -> list[str]:
    """Every resume folder that has a ground_truth.json, sorted by cv_id."""
    return sorted(d.name for d in RESUMES.iterdir()
                  if d.is_dir() and (d / "ground_truth.json").is_file())


def gt(cv: str) -> dict:
    return json.loads((RESUMES / cv / "ground_truth.json").read_text(encoding="utf-8"))


def build() -> dict:
    return {cv: gt(cv) for cv in all_ids()}


def check(doc: dict) -> int:
    errs = 0
    ids = sorted(doc)
    if not ids:
        print("✗ no resumes in ie_gold.json"); errs += 1
    for cv in ids:
        g = doc[cv]
        if set(g) != TOP_KEYS:
            print(f"✗ {cv}: keys {sorted(g)} != expected {sorted(TOP_KEYS)}"); errs += 1
        if not all(isinstance(s, str) for s in g.get("skills", [])):
            print(f"✗ {cv}: skills must be a flat list of strings"); errs += 1
    print(f"ie_gold : {len(ids)} resumes -> {'OK ✓' if errs == 0 else str(errs) + ' error(s) ✗'}")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        if not OUT.is_file():
            print(f"✗ {OUT} not found"); return 1
        return 1 if check(json.loads(OUT.read_text(encoding="utf-8"))) else 0

    doc = build()

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"✓ wrote {OUT}")
    return 1 if check(doc) else 0


if __name__ == "__main__":
    sys.exit(main())
