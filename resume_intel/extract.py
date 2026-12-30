"""Extraction pipeline: document -> media -> LLM -> post-process -> JSON."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ocr, prompt, schema as schema_mod
from .config import Config, ConfigError
from .discovery import ResumeInput
from .llm import ChatResult, FatalSetupError, OllamaClient, extract_json
from .postprocess import postprocess
from .render import load_page_images, page_marker_pages, pdf_text_pages, rasterize_pdf


@dataclass
class ExtractResult:
    resume_id: str
    input_type: str
    tier: str | None
    status: str = "ok"                     # ok | repaired | failed
    pages: int = 0
    chars: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    error: str | None = None
    source: str = ""
    postprocess: dict = field(default_factory=dict)
    resume: dict = field(default_factory=schema_mod.empty_resume)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "input_type": self.input_type,
            "source": self.source,
            "pages": self.pages,
            "chars": self.chars,
            "tier": self.tier,
            "llm": {
                "prompt_tokens": self.tokens_in,
                "completion_tokens": self.tokens_out,
                "seconds": round(self.seconds, 2),
            },
            "postprocess": self.postprocess,
            "error": self.error,
        }


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "-" for ch in text)


def read_pages(inp: ResumeInput, cfg: Config, refresh: bool = False) -> tuple[list[str], str]:
    """Per-page text for one resume, cached on disk (OCR is the expensive part)."""
    cache_dir = cfg.paths.cache / "pages"
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = f"{inp.resume_id}-{inp.input_type}"
    if inp.input_type != "text_pdf":
        name += f"-d{cfg.ocr.dpi}"
    cache_file = cache_dir / f"{_slug(name)}.json"

    if cache_file.is_file() and not refresh:
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            return list(payload["pages"]), str(payload.get("source", "cache"))
        except (json.JSONDecodeError, KeyError, OSError):
            pass  # corrupt cache -> recompute

    if inp.input_type == "text_pdf":
        pages = pdf_text_pages(inp.files[0])
        source = "pdfminer-text-layer"
    elif inp.input_type == "scanned_pdf":
        pages = ocr.ocr_images(rasterize_pdf(inp.files[0], cfg.ocr.dpi))
        source = f"{ocr.engine_name()}@{cfg.ocr.dpi}dpi"
    else:
        pages = ocr.ocr_images(load_page_images(list(inp.files)))
        source = f"{ocr.engine_name()}@{cfg.ocr.dpi}dpi"

    cache_file.write_text(
        json.dumps({"pages": pages, "source": source}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return pages, source


def _llm_cached(client: OllamaClient, cfg: Config, resume_id: str, system: str,
                user: str, output_schema: dict, refresh: bool) -> tuple[ChatResult, bool]:
    cache_dir = cfg.paths.cache / "llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / (_slug(f"{resume_id}-{cfg.llm.model}-{prompt.PROMPT_VERSION}") + ".json")
    if cache_file.is_file() and not refresh:
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            return ChatResult(
                content=payload["content"],
                prompt_tokens=int(payload.get("prompt_tokens", 0)),
                completion_tokens=int(payload.get("completion_tokens", 0)),
                seconds=float(payload.get("seconds", 0.0)),
                model=payload.get("model", client.model),
            ), True
        except (json.JSONDecodeError, KeyError, OSError):
            pass

    result = client.chat(system, user, output_schema=output_schema)
    cache_file.write_text(json.dumps({
        "content": result.content,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": result.seconds,
        "model": result.model,
    }, ensure_ascii=False), encoding="utf-8")
    return result, False


def extract_one(inp: ResumeInput, cfg: Config, client: OllamaClient,
                refresh: bool = False) -> ExtractResult:
    result = ExtractResult(
        resume_id=inp.resume_id,
        input_type=inp.input_type,
        tier=inp.tier,
        pages=inp.pages,
        source=inp.source,
    )
    try:
        pages, source = read_pages(inp, cfg, refresh=refresh)
        result.pages = len(pages) or inp.pages
        result.source = source
        original_text = "\n\n".join(pages)
        result.chars = len(original_text)
        if not original_text.strip():
            raise RuntimeError("no text could be recovered from the document")

        text_file = cfg.paths.text / f"{inp.resume_id}.txt"
        text_file.parent.mkdir(parents=True, exist_ok=True)
        text_file.write_text(page_marker_pages(pages), encoding="utf-8")

        output_schema = prompt.output_schema()
        started = time.monotonic()
        chat, _ = _llm_cached(
            client, cfg, inp.resume_id, prompt.SYSTEM, prompt.build_user(original_text),
            output_schema, refresh,
        )
        result.tokens_in += chat.prompt_tokens
        result.tokens_out += chat.completion_tokens

        parsed = extract_json(chat.content)
        resume = schema_mod.coerce(parsed) if parsed is not None else schema_mod.empty_resume()
        wrong_shape = parsed is None or all(
            resume[key] in (None, []) for key in schema_mod.TOP_KEYS
        )

        errors = schema_mod.validate(resume)
        if wrong_shape or errors:
            # One repair round-trip: the schema is already enforced by the
            # decoder, so this only fires on truncated / empty answers.
            repair_errors = errors or ["the answer contained no usable JSON object"]
            repair_chat, _ = _llm_cached(
                client, cfg, inp.resume_id + "-repair", prompt.SYSTEM,
                prompt.build_repair(repair_errors, chat.content),
                output_schema, refresh,
            )
            result.tokens_in += repair_chat.prompt_tokens
            result.tokens_out += repair_chat.completion_tokens
            repaired = extract_json(repair_chat.content)
            if repaired is not None:
                resume = schema_mod.coerce(repaired)
                result.status = "repaired"

        resume, report = postprocess(resume, original_text, cfg)
        result.resume = resume
        result.postprocess = report
        result.seconds = time.monotonic() - started

        errors = schema_mod.validate(resume)
        if errors:
            # Coercion should make this unreachable; fail loudly if it is not.
            raise RuntimeError("post-processed output violates the schema: " + "; ".join(errors[:3]))

        out_file = cfg.paths.extracted / f"{inp.resume_id}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    except FatalSetupError:
        raise
    except Exception as exc:  # per-resume failure: keep the run going
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}"
        result.resume = schema_mod.empty_resume()
        out_file = cfg.paths.extracted / f"{inp.resume_id}.json"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(result.resume, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


def run_extract(inputs: list[ResumeInput], cfg: Config, client: OllamaClient,
                refresh: bool = False, progress=None) -> dict:
    """Extract every resume, write JSON + `_manifest.json`, return the manifest."""
    out_dir = cfg.paths.extracted
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.text.mkdir(parents=True, exist_ok=True)

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    wall_start = time.monotonic()
    results: list[ExtractResult] = []

    for index, inp in enumerate(inputs, start=1):
        if progress:
            progress(index, len(inputs), inp.resume_id)
        results.append(extract_one(inp, cfg, client, refresh=refresh))

    manifest = {
        "run": {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "wall_seconds": round(time.monotonic() - wall_start, 2),
            "extractor_version": cfg.extractor_version,
            "prompt_version": prompt.PROMPT_VERSION,
            "llm": {
                "provider": cfg.llm.provider,
                "model": cfg.llm.model,
                "base_url": cfg.llm.base_url,
                "temperature": cfg.llm.temperature,
                "seed": cfg.llm.seed,
                "think": cfg.llm.think,
                "format_mode": cfg.llm.format_mode,
            },
            "ocr": {"engine": ocr.engine_name(), "dpi": cfg.ocr.dpi},
            "total": len(results),
            "ok": sum(1 for r in results if r.status == "ok"),
            "repaired": sum(1 for r in results if r.status == "repaired"),
            "failed": sum(1 for r in results if r.status == "failed"),
            "tokens_in": sum(r.tokens_in for r in results),
            "tokens_out": sum(r.tokens_out for r in results),
            "cost_usd": 0.0,  # local model: no paid API calls
        },
        "resumes": {r.resume_id: r.as_dict() for r in results},
    }
    (out_dir / "_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
