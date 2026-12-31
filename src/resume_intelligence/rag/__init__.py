"""Retrieval-augmented answering over the resume corpus.

The pipeline never imports `resume_intelligence.evaluation`: the answer path must
not be able to see the labels. `run.py ask` is the only entry point.

Modules
-------
chunker     page text -> provenance-preserving chunks (geometry only)
bm25        lexical baseline (Okapi BM25, stdlib)
indexer     corpus -> out/index/index.json (+ manifest)
retriever   query -> ranked pages with their chunks
answerer    pages + question -> validated answer with citations
pipeline    orchestration of `ask`, caches, manifests and the retrieval sidecar
"""
from __future__ import annotations

from resume_intelligence.rag.chunker import Chunk, chunk_document
from resume_intelligence.rag.indexer import IndexReport, run_index
from resume_intelligence.rag.retriever import PageGroup, Retriever

__all__ = [
    "Chunk",
    "IndexReport",
    "PageGroup",
    "Retriever",
    "chunk_document",
    "run_index",
]
