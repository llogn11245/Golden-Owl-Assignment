"""Discover resume inputs and classify them by *what is on the page*.

A resume is a directory (`dataset/resumes/cv_00001/`) or, for a flat folder,
a set of files sharing a resume id. Classification follows the dataset rule:
JPG pages => image; PDF with fewer than `min_text_chars` characters of text
layer => scanned; otherwise text PDF.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .render import PAGE_RE, load_page_images, pdf_page_count, pdf_text_pages


class InputError(RuntimeError):
    """Unusable --input path -> exit code 2."""


@dataclass(frozen=True)
class ResumeInput:
    resume_id: str
    directory: Path
    input_type: str                      # text_pdf | scanned_pdf | image_jpg
    files: tuple[Path, ...]
    pages: int
    tier: str | None = None
    text_chars: int = 0

    @property
    def source(self) -> str:
        if self.input_type == "image_jpg":
            return ",".join(p.name for p in self.files)
        return self.files[0].name

    def as_dict(self) -> dict:
        return {
            "resume_id": self.resume_id,
            "input_type": self.input_type,
            "source": self.source,
            "pages": self.pages,
            "tier": self.tier,
            "text_chars": self.text_chars,
        }


_FLAT_PAGE_RE = re.compile(r"^(?P<prefix>.+?)[_-]page[_-]?(?P<page>\d+)$", re.IGNORECASE)


def _tier_of(directory: Path) -> str | None:
    layout = directory / "layout.json"
    if layout.is_file():
        try:
            return json.loads(layout.read_text(encoding="utf-8")).get("tier")
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _image_files(directory: Path, exts: tuple[str, ...]) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts)


def classify(directory: Path, cfg: Config) -> ResumeInput:
    """Classify one resume folder."""
    images = _image_files(directory, cfg.input.image_exts)
    if images:
        pages = len(load_page_images(images))
        return ResumeInput(
            resume_id=directory.name,
            directory=directory,
            input_type="image_jpg",
            files=tuple(images),
            pages=pages,
            tier=_tier_of(directory),
        )

    pdf = directory / "resume.pdf"
    if not pdf.is_file():
        pdfs = sorted(directory.glob("*.pdf"))
        if not pdfs:
            raise InputError(f"{directory}: no PDF and no page images")
        pdf = pdfs[0]

    page_texts = pdf_text_pages(pdf)
    chars = sum(len(t) for t in page_texts)
    kind = "scanned_pdf" if chars < cfg.input.min_text_chars else "text_pdf"
    return ResumeInput(
        resume_id=directory.name,
        directory=directory,
        input_type=kind,
        files=(pdf,),
        pages=max(1, pdf_page_count(pdf)),
        tier=_tier_of(directory),
        text_chars=chars,
    )


def _group_flat_files(root: Path, cfg: Config) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix != ".pdf" and suffix not in cfg.input.image_exts:
            continue
        match = _FLAT_PAGE_RE.match(path.stem)
        resume_id = match.group("prefix") if match else path.stem
        groups.setdefault(resume_id, []).append(path)
    return groups


def discover(input_path: Path, cfg: Config) -> list[ResumeInput]:
    """All resumes under `input_path`, sorted by id for determinism."""
    input_path = Path(input_path).expanduser()
    if not input_path.exists():
        raise InputError(f"--input does not exist: {input_path}")

    # 1) a single resume file
    if input_path.is_file():
        parent = input_path.parent
        match = _FLAT_PAGE_RE.match(input_path.stem)
        resume_id = match.group("prefix") if match else input_path.stem
        if input_path.suffix.lower() == ".pdf":
            text = pdf_text_pages(input_path)
            chars = sum(len(t) for t in text)
            kind = "scanned_pdf" if chars < cfg.input.min_text_chars else "text_pdf"
            return [ResumeInput(resume_id, parent, kind, (input_path,),
                                max(1, pdf_page_count(input_path)), None, chars)]
        images = []
        for candidate in sorted(parent.iterdir()):
            if candidate.suffix.lower() not in cfg.input.image_exts:
                continue
            match = _FLAT_PAGE_RE.match(candidate.stem)
            owner = match.group("prefix") if match else candidate.stem
            if owner == resume_id:
                images.append(candidate)
        return [ResumeInput(resume_id, parent, "image_jpg", tuple(images),
                            len(images), None)]

    # 2) a folder of resume folders
    subdirs = [d for d in sorted(input_path.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    candidates = [d for d in subdirs
                  if any(d.glob("*.pdf")) or any(
                      p.suffix.lower() in cfg.input.image_exts for p in d.iterdir() if p.is_file())]
    if candidates:
        return [classify(d, cfg) for d in candidates]

    # 3) a flat folder of documents
    groups = _group_flat_files(input_path, cfg)
    if not groups:
        raise InputError(f"no resumes found under {input_path}")

    resumes: list[ResumeInput] = []
    for resume_id, files in sorted(groups.items()):
        pdfs = [f for f in files if f.suffix.lower() == ".pdf"]
        if pdfs:
            text = pdf_text_pages(pdfs[0])
            chars = sum(len(t) for t in text)
            kind = "scanned_pdf" if chars < cfg.input.min_text_chars else "text_pdf"
            resumes.append(ResumeInput(resume_id, input_path, kind, (pdfs[0],),
                                       max(1, pdf_page_count(pdfs[0])), None, chars))
        else:
            images = [f for f in files if f.suffix.lower() in cfg.input.image_exts]
            resumes.append(ResumeInput(resume_id, input_path, "image_jpg",
                                       tuple(sorted(images)), len(images), None))
    return resumes
