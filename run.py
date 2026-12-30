#!/usr/bin/env python3
"""Resume Intelligence System — command line interface.

    python run.py extract --input <dir> --output <dir>
    python run.py index   --input <dir>
    python run.py ask     --questions <file.jsonl> --output <answers.jsonl>
    python run.py eval    --labels labels/ --output metrics.json

Exit codes
    0  success
    1  the run completed but at least one resume failed (output still written)
    2  setup problem: bad arguments/input, Ollama or model missing, bad config
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from resume_intel import __version__, evaluator, prompt, schema as schema_mod
from resume_intel.config import Config, ConfigError, load_config
from resume_intel.discovery import InputError, discover
from resume_intel.extract import run_extract
from resume_intel.llm import FatalSetupError, OllamaClient, preflight

EXIT_OK, EXIT_PARTIAL, EXIT_SETUP = 0, 1, 2


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_SETUP


def _progress(index: int, total: int, resume_id: str) -> None:
    print(f"[{index:>3}/{total}] {resume_id}", file=sys.stderr, flush=True)


def _table(rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    out = [line, "  ".join("-" * w for w in widths)]
    for row in rows:
        out.append("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(out)


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "  -  "
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


# --------------------------------------------------------------------------- #
# extract
# --------------------------------------------------------------------------- #
def cmd_extract(args: argparse.Namespace, cfg: Config) -> int:
    try:
        inputs = discover(Path(args.input), cfg)
    except InputError as exc:
        return _fail(str(exc))
    if not inputs:
        return _fail(f"no resumes found under {args.input}")

    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        inputs = [i for i in inputs if i.resume_id in wanted]
        unknown = wanted - {i.resume_id for i in inputs}
        if unknown:
            return _fail(f"unknown resume id(s): {', '.join(sorted(unknown))}")
    inputs = inputs[: args.limit] if args.limit else inputs

    out_dir = Path(args.output)
    cfg = Config(
        extractor_version=cfg.extractor_version, llm=cfg.llm, ocr=cfg.ocr,
        input=cfg.input,
        paths=type(cfg.paths)(extracted=out_dir,
                              text=Path(args.text_dir) if args.text_dir else cfg.paths.text,
                              cache=Path(args.cache_dir) if args.cache_dir else cfg.paths.cache),
        postprocess=cfg.postprocess, eval=cfg.eval, source=cfg.source,
    )

    if not args.no_preflight:
        try:
            info = preflight(cfg)
        except FatalSetupError as exc:
            return _fail(str(exc))
        print(f"model   : {info['model']} @ {info['base_url']}", file=sys.stderr)

    print(f"input   : {args.input} ({len(inputs)} resumes)", file=sys.stderr)
    print(f"output  : {out_dir}", file=sys.stderr)
    kinds: dict[str, int] = {}
    for item in inputs:
        kinds[item.input_type] = kinds.get(item.input_type, 0) + 1
    print("types   : " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())), file=sys.stderr)

    client = OllamaClient(cfg)
    started = time.monotonic()
    try:
        manifest = run_extract(inputs, cfg, client, refresh=args.refresh, progress=_progress)
    except FatalSetupError as exc:
        return _fail(str(exc))
    elapsed = time.monotonic() - started

    run = manifest["run"]
    print(
        f"\ndone in {elapsed:.1f}s — ok={run['ok']} repaired={run['repaired']} "
        f"failed={run['failed']} | tokens in/out = {run['tokens_in']}/{run['tokens_out']} "
        f"| cost = ${run['cost_usd']:.2f}",
        file=sys.stderr,
    )
    print(f"manifest: {out_dir / '_manifest.json'}", file=sys.stderr)
    if run["failed"]:
        for resume_id, record in manifest["resumes"].items():
            if record["status"] == "failed":
                print(f"  failed: {resume_id} — {record['error']}", file=sys.stderr)
        return EXIT_PARTIAL
    return EXIT_OK


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
def cmd_eval(args: argparse.Namespace, cfg: Config) -> int:
    extracted = Path(args.extracted) if args.extracted else cfg.paths.extracted
    if not extracted.is_dir():
        return _fail(f"no extraction output at {extracted} (run `run.py extract` first)")
    manifest = None
    manifest_path = extracted / "_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    labels = Path(args.labels)
    if not labels.is_dir() and not labels.is_file():
        return _fail(f"labels not found: {labels}")

    metrics = evaluator.evaluate(extracted, labels, cfg, manifest)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    ie = metrics["ie"]
    micro, macro = ie["overall"]["micro"], ie["overall"]["macro"]
    rows = [(field,
             _fmt(stats["precision"]), _fmt(stats["recall"]),
             _fmt(stats["f1"]), str(stats["support"]))
            for field, stats in ie["overall"]["per_field"].items()]
    print(_table(rows, ("field", "P", "R", "F1", "support")))
    print()
    print(f"micro  P={_fmt(micro['precision'])} R={_fmt(micro['recall'])} "
          f"F1={_fmt(micro['f1'])} (tp={micro['tp']} fp={micro['fp']} fn={micro['fn']})")
    print(f"macro  P={_fmt(macro['precision'])} R={_fmt(macro['recall'])} F1={_fmt(macro['f1'])} "
          f"over {macro['fields']} fields")
    print()
    for name, block in ie["by_input_type"].items():
        stats = block["micro"]
        print(f"  {name:<12} F1={_fmt(stats['f1'])} P={_fmt(stats['precision'])} "
              f"R={_fmt(stats['recall'])} "
              f"(tp={stats['tp']} fp={stats['fp']} fn={stats['fn']})")
    print()
    scored = metrics["resumes"]["scored"]
    print(f"scored {scored}/{metrics['resumes']['in_labels']} resumes "
          f"(failed: {len(metrics['resumes']['failed_extraction'])}, "
          f"missing: {len(metrics['resumes']['missing_output'])})")
    print(f"metrics: {out_path}")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# stubs (Sprint 3/4 - QA / RAG)
# --------------------------------------------------------------------------- #
def cmd_index(args: argparse.Namespace, cfg: Config) -> int:
    print("error: `index` is not implemented yet — it belongs to the QA/RAG sprint "
          "(section-aware chunks with resume_id/page/offsets).", file=sys.stderr)
    return EXIT_SETUP


def cmd_ask(args: argparse.Namespace, cfg: Config) -> int:
    print("error: `ask` is not implemented yet — it belongs to the QA/RAG sprint "
          "(retrieval + grounded answer + citations).", file=sys.stderr)
    return EXIT_SETUP


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
def cmd_selftest(args: argparse.Namespace, cfg: Config) -> int:
    from resume_intel import ocr

    problems = 0
    print(f"resume-intel {__version__}  (config: {cfg.source})")
    try:
        schema = schema_mod.load_schema()
        print(f"  schema          : {len(schema['properties'])} top-level keys")
        print(f"  prompt version  : {prompt.PROMPT_VERSION}")
    except ConfigError as exc:
        print(f"  schema          : FAILED ({exc})")
        problems += 1

    try:
        info = preflight(cfg)
        print(f"  ollama          : {info['model']} @ {info['base_url']}")
    except FatalSetupError as exc:
        print(f"  ollama          : FAILED ({exc})")
        problems += 1

    try:
        name = ocr.warm_up()
        print(f"  ocr             : {name} @ {cfg.ocr.dpi} dpi")
    except ConfigError as exc:
        print(f"  ocr             : FAILED ({exc})")
        problems += 1

    if args.input:
        try:
            inputs = discover(Path(args.input), cfg)
            kinds: dict[str, int] = {}
            for item in inputs:
                kinds[item.input_type] = kinds.get(item.input_type, 0) + 1
            print(f"  inputs          : {len(inputs)} resumes "
                  + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
        except InputError as exc:
            print(f"  inputs          : FAILED ({exc})")
            problems += 1

    print("selftest:", "OK" if problems == 0 else f"{problems} problem(s)")
    return EXIT_OK if problems == 0 else EXIT_SETUP


# --------------------------------------------------------------------------- #
# argparse
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Resume Intelligence System (extraction, indexing, QA, evaluation).",
    )
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="extract structured fields from resumes")
    p_extract.add_argument("--input", required=True, help="resume directory (folders or files)")
    p_extract.add_argument("--output", required=True, help="output directory for JSON")
    p_extract.add_argument("--limit", type=int, default=None, help="only the first N resumes")
    p_extract.add_argument("--only", default=None, help="comma-separated resume ids")
    p_extract.add_argument("--refresh", action="store_true", help="ignore cached OCR/LLM output")
    p_extract.add_argument("--text-dir", default=None, help="where to write per-resume text")
    p_extract.add_argument("--cache-dir", default=None, help="cache directory")
    p_extract.add_argument("--no-preflight", action="store_true", help="skip the Ollama check")
    p_extract.set_defaults(func=cmd_extract)

    p_index = sub.add_parser("index", help="index extracted + raw documents (Sprint 3)")
    p_index.add_argument("--input", required=True)
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="answer questions with citations (Sprint 4)")
    p_ask.add_argument("--questions", required=True)
    p_ask.add_argument("--output", required=True)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="score an extraction run against the labels")
    p_eval.add_argument("--labels", required=True, help="labels directory or ie_gold.json")
    p_eval.add_argument("--output", required=True, help="path to metrics.json")
    p_eval.add_argument("--extracted", default=None, help="extraction output directory")
    p_eval.set_defaults(func=cmd_eval)

    p_self = sub.add_parser("selftest", help="check config, Ollama, OCR and input discovery")
    p_self.add_argument("--input", default="dataset/resumes")
    p_self.set_defaults(func=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(Path(args.config) if args.config else None)
    except ConfigError as exc:
        return _fail(str(exc))
    try:
        return int(args.func(args, cfg))
    except FatalSetupError as exc:
        return _fail(str(exc))
    except ConfigError as exc:
        return _fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
