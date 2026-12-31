"""Build the persistent retrieval index: raw page text + extracted candidates.

`out/index/index.json` holds the chunks and the BM25 tables; `_manifest.json` holds
the run's provenance (corpus fingerprint, chunker version, counts, time). The
extracted JSON is only used to list *who* is in the corpus — citations always come
from page text, so a missing or invalid extraction degrades the roster, never the
ability to index or cite the raw CV.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from resume_intelligence import __version__
from resume_intelligence.config import Settings
from resume_intelligence.ingestion import ResumeSource, discover, ingest
from resume_intelligence.rag.bm25 import BM25_VERSION, BM25Index
from resume_intelligence.rag.chunker import CHUNKER_VERSION, Chunk, chunk_document
from resume_intelligence.rag.dense import DENSE_FILE, DENSE_VERSION, DenseIndex
from resume_intelligence.rag.embedder import EmbeddingModel
from resume_intelligence.utils import get_logger, read_json, write_json

LOGGER = get_logger("rag.index")

INDEX_VERSION = 2
INDEX_FILE = "index.json"


@dataclass
class IndexReport:
    input_dir: str = ""
    index_path: str = ""
    manifest_path: str = ""
    built_at: str = ""
    seconds: float = 0.0
    cached: bool = False
    resumes: int = 0
    pages: int = 0
    chunks: int = 0
    roster_entries: int = 0
    fingerprint: str = ""
    retrieval: str = "bm25"
    embedding: dict = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run": {
                "built_at": self.built_at,
                "seconds": round(self.seconds, 2),
                "cached": self.cached,
                "extractor_version": __version__,
                "chunker_version": CHUNKER_VERSION,
                "bm25_version": BM25_VERSION,
                "index_version": INDEX_VERSION,
                "input_dir": self.input_dir,
                "index_path": self.index_path,
                "corpus_fingerprint": self.fingerprint,
                "retrieval": self.retrieval,
                "embedding": self.embedding or None,
                "cost_usd": 0.0,
                "cost_basis": "indexing is local: no model call, no OCR when the page cache is warm",
            },
            "counts": {
                "resumes": self.resumes,
                "pages": self.pages,
                "chunks": self.chunks,
                "roster_entries": self.roster_entries,
            },
            "failures": self.failures,
        }


def corpus_fingerprint(sources: list[ResumeSource], settings: Settings) -> str:
    """Identity of the indexed corpus: files, sizes, mtimes and chunk settings."""
    digest = hashlib.sha1()
    digest.update(f"chunker={CHUNKER_VERSION}".encode())
    digest.update(f"bm25={BM25_VERSION}".encode())
    digest.update(f"window={settings.rag.window_blocks}+{settings.rag.overlap_blocks}".encode())
    for source in sorted(sources, key=lambda item: item.resume_id):
        digest.update(f"\n{source.resume_id}|{source.input_type}|{source.pages}".encode())
        for path in source.files:
            try:
                stat = path.stat()
            except OSError:
                digest.update(f"|{path.name}|missing".encode())
                continue
            digest.update(f"|{path.name}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def load_roster(extracted_dir: Path) -> list[dict]:
    """Candidate identities from `run.py extract` output; missing files are skipped."""
    directory = Path(extracted_dir)
    if not directory.is_dir():
        return []
    roster: list[dict] = []
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            payload = read_json(path)
        except ValueError as exc:
            LOGGER.warning("ignoring unreadable extraction %s (%s)", path.name, exc)
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        roster.append({
            "resume_id": path.stem,
            "name": str(name) if name else None,
            "email": payload.get("email") or None,
        })
    return roster


def _build_payload(sources: list[ResumeSource], settings: Settings,
                   roster: list[dict]) -> tuple[dict, list[str]]:
    chunks: list[Chunk] = []
    pages = 0
    failures: list[str] = []
    for source in sources:
        try:
            ingested = ingest(source, settings)
        except Exception as exc:  # one unreadable document never aborts the index
            LOGGER.warning("skipping %s: %s: %s", source.resume_id, type(exc).__name__, exc)
            failures.append(f"{source.resume_id}: {type(exc).__name__}: {exc}")
            continue
        pages += len(ingested.document.pages)
        chunks.extend(chunk_document(ingested.document, settings.rag))

    bm25 = BM25Index.build(chunks)
    payload = {
        "version": INDEX_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "chunker_version": CHUNKER_VERSION,
        "fingerprint": corpus_fingerprint(sources, settings),
        "chunks": [chunk.to_dict() for chunk in chunks],
        "roster": roster,
        "bm25": bm25.to_dict(),
    }
    return payload, failures


def _reusable(index_path: Path, fingerprint: str) -> bool:
    if not index_path.is_file():
        return False
    try:
        payload = read_json(index_path)
    except ValueError:
        return False
    return (int(payload.get("version", 0)) == INDEX_VERSION
            and int(payload.get("chunker_version", 0)) == CHUNKER_VERSION
            and str(payload.get("fingerprint", "")) == fingerprint)


def _dense_index(chunk_objects: list[Chunk], settings: Settings, *,
                 refresh: bool, embedder: EmbeddingModel | None = None
                 ) -> tuple[DenseIndex, dict]:
    """Embed the chunks once; reuse the vector file while corpus and model match.

    The dense index *is* the embedding cache: it is keyed by the pinned model
    identity and the exact chunk-id list, so a rebuild only happens when the text
    or the model changed.
    """
    path = settings.paths.index / DENSE_FILE
    embedder = embedder or EmbeddingModel(settings.rag.embedding, settings.paths.cache)
    existing: DenseIndex | None = None
    if not refresh and path.is_file():
        try:
            candidate = DenseIndex.from_dict(read_json(path))
        except ValueError as exc:
            LOGGER.warning("ignoring unusable dense index %s (%s)", path, exc)
        else:
            reason = candidate.matches(chunk_objects, settings.rag.embedding)
            if reason:
                LOGGER.info("dense index will be rebuilt: %s", reason)
            else:
                existing = candidate

    started = time.monotonic()
    if existing is None:
        dense = DenseIndex.build(chunk_objects, embedder)
        write_json(path, dense.to_dict())
    else:
        dense = existing
    info = {
        **embedder.describe(),
        "vectors": len(dense.chunk_ids),
        "dense_version": DENSE_VERSION,
        "seconds": round(time.monotonic() - started, 2),
        "reused": existing is not None,
        "path": str(path),
    }
    return dense, info


def run_index(input_dir: Path, settings: Settings, *, refresh: bool = False,
              embedder: EmbeddingModel | None = None) -> IndexReport:
    """Ingest the corpus (page cache first), chunk it and write the index."""
    started = time.monotonic()
    skipped: list[str] = []
    sources = discover(Path(input_dir), settings, tolerant=True, skipped=skipped)

    index_path = settings.paths.index / INDEX_FILE
    manifest_path = settings.paths.index / "_manifest.json"
    fingerprint = corpus_fingerprint(sources, settings)
    report = IndexReport(
        input_dir=str(input_dir),
        index_path=str(index_path),
        manifest_path=str(manifest_path),
        built_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        fingerprint=fingerprint,
        retrieval=settings.rag.retrieval,
        failures=list(skipped),
    )

    if not refresh and _reusable(index_path, fingerprint):
        payload = read_json(index_path)
        report.cached = True
        report.resumes = len({chunk.get("resume_id") for chunk in payload.get("chunks", [])})
        report.pages = len({(chunk.get("resume_id"), chunk.get("page"))
                            for chunk in payload.get("chunks", [])})
        report.chunks = len(payload.get("chunks", []))
        report.roster_entries = len(payload.get("roster", []))
    else:
        roster = load_roster(settings.paths.extracted)
        if not roster:
            LOGGER.warning("no extracted resumes in %s: the index has no candidate roster",
                           settings.paths.extracted)
        payload, failures = _build_payload(sources, settings, roster)
        report.failures = list(skipped) + failures
        write_json(index_path, payload)
        report.resumes = len({chunk.resume_id for chunk in
                              (Chunk.from_dict(item) for item in payload["chunks"])})
        report.pages = len({(chunk.resume_id, chunk.page) for chunk in
                            (Chunk.from_dict(item) for item in payload["chunks"])})
        report.chunks = len(payload["chunks"])
        report.roster_entries = len(payload["roster"])

    if settings.rag.retrieval in ("dense", "hybrid"):
        chunk_objects = [Chunk.from_dict(item) for item in payload.get("chunks", [])]
        _, report.embedding = _dense_index(chunk_objects, settings, refresh=refresh,
                                           embedder=embedder)

    report.seconds = time.monotonic() - started
    write_json(manifest_path, report.to_dict())
    LOGGER.info("index %s: %d resumes, %d chunks, %.2fs%s", index_path,
                report.resumes, report.chunks, report.seconds,
                " (cached)" if report.cached else "")
    return report


__all__ = ["INDEX_FILE", "INDEX_VERSION", "IndexReport", "corpus_fingerprint",
           "load_roster", "run_index"]
