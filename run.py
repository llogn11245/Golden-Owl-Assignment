#!/usr/bin/env python
"""Resume Intelligence System command line.

    python run.py extract  --input <dir> --output <dir>
    python run.py eval     --labels labels/ --output metrics.json
    python run.py selftest [--offline]

Exit codes: 0 success, 1 partial failure (some resumes failed), 2 configuration
or usage error. The mandatory interface is `extract` and `eval`; `selftest`
checks the environment without touching the corpus.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from resume_intelligence.config import api_key, load_settings  # noqa: E402
from resume_intelligence.errors import (  # noqa: E402
    ConfigurationError,
    InputError,
    ResumeIntelligenceError,
)
from resume_intelligence.utils import configure_logging  # noqa: E402

EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_CONFIG = 2


# --------------------------------------------------------------------------- #
# extract
# --------------------------------------------------------------------------- #
def _progress(index: int, total: int, resume_id: str) -> None:
    print(f"[{index:>2}/{total}] {resume_id} ...", file=sys.stderr, flush=True)


def _result(report) -> None:
    tokens = report.prompt_tokens + report.output_tokens + report.thought_tokens
    print(
        f"         {report.status:<8} {report.pages} page(s) "
        f"{report.chars:>5} chars {report.seconds:>5.1f}s "
        f"{tokens:>6} tokens",
        file=sys.stderr, flush=True,
    )
    for error in report.errors[:2]:
        print(f"         ! {error}", file=sys.stderr, flush=True)


def cmd_extract(args, settings) -> int:
    from resume_intelligence.pipeline import run_extract

    api_key(settings.llm)  # fail fast, before any OCR work
    input_dir = Path(args.input).expanduser()
    output_dir = Path(args.output).expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    settings = _with_output(settings, output_dir)

    only = None
    if args.only:
        only = {item.strip() for item in args.only.split(",") if item.strip()}

    print(f"extracting from {input_dir}\n           to {settings.paths.extracted}",
          file=sys.stderr, flush=True)
    report = run_extract(
        input_dir, settings,
        limit=args.limit, only=only, refresh=args.refresh,
        progress=_progress, on_result=_result,
    )

    counts = report.counts
    tokens = report.tokens
    print("")
    print(f"extracted {len(report.resumes)} resume(s) -> {settings.paths.extracted}")
    print(f"  ok {counts.get('ok', 0)}, repaired {counts.get('repaired', 0)}, "
          f"failed {counts.get('failed', 0)}")
    print(f"  wall {report.wall_seconds:.1f}s | model {report.model} | "
          f"prompt {report.prompt_version}")
    print(f"  tokens prompt={tokens['prompt']} (cache hit {tokens['cache_hit']}) "
          f"output={tokens['output']} thought={tokens['thought']}")
    if report.cost_usd is None:
        print("  cost USD unknown: llm.pricing is not configured (tokens recorded)")
    else:
        print(f"  cost USD {report.cost_usd:.4f} | {report.cost_basis}")
    if report.degradations:
        print(f"  degradations: {'; '.join(report.degradations)}")
    return EXIT_OK if counts.get("failed", 0) == 0 else EXIT_PARTIAL


def _with_output(settings, output_dir: Path):
    """`--output` is the directory that receives `<resume_id>.json` (+ manifest)."""
    from dataclasses import replace

    paths = replace(settings.paths, extracted=output_dir)
    return replace(settings, paths=paths)


# --------------------------------------------------------------------------- #
# eval
# --------------------------------------------------------------------------- #
def cmd_eval(args, settings) -> int:
    # Imported here, never at module level: the inference path must not see labels.
    from resume_intelligence.evaluation import evaluator

    labels_path = Path(args.labels).expanduser()
    predictions_dir = Path(args.predictions or settings.paths.extracted).expanduser()
    input_dir = Path(args.input or (ROOT / "dataset" / "resumes")).expanduser()
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()

    gold = evaluator.load_gold(labels_path)
    predictions = evaluator.load_predictions(predictions_dir)
    metrics = evaluator.evaluate(
        gold, predictions,
        input_types=evaluator.load_input_types(predictions_dir),
        tiers=evaluator.load_tiers(input_dir),
        settings=settings.evaluation,
        labels_path=labels_path,
        predictions_path=predictions_dir,
    )
    evaluator.relative_paths(metrics, ROOT)
    evaluator.write_metrics(metrics, output_path)

    mirror = settings.paths.metrics / "metrics.json"
    if mirror.resolve() != output_path.resolve():
        evaluator.write_metrics(metrics, mirror)

    print(evaluator.summary_table(metrics))
    print(f"\nmetrics -> {output_path}")
    if metrics["meta"]["missing_predictions"]:
        print(f"missing predictions: {len(metrics['meta']['missing_predictions'])} "
              "(counted as empty resumes)")
        return EXIT_PARTIAL
    return EXIT_OK


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #
def cmd_selftest(args, settings) -> int:
    from dataclasses import replace

    from resume_intelligence.extraction.prompt_builder import PromptBuilder
    from resume_intelligence.extraction.schema_validator import (
        load_schema,
        validate,
        validate_and_normalize,
    )
    from resume_intelligence.ingestion import discover, warm_up
    from resume_intelligence.ingestion.layout_reconstructor import (
        TextBlock,
        build_page,
    )

    failures: list[str] = []

    def check(name: str, action):
        try:
            detail = action()
        except Exception as exc:  # a broken check is a failed check
            failures.append(name)
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
            return None
        print(f"ok    {name}{f': {detail}' if detail else ''}")
        return detail

    check("config", lambda: f"{settings.llm.model} (pinned), "
                            f"ocr.dpi={settings.ocr.dpi}, out={settings.paths.out}")

    def _schema() -> str:
        schema = load_schema(str(settings.paths.schema))
        empty = validate_and_normalize({}, settings.paths.schema)[0]
        errors = validate(empty, settings.paths.schema)
        if errors:
            raise AssertionError(errors[0])
        return f"{len(schema.get('properties', {}))} fields, empty value is valid"

    check("resume schema", _schema)

    def _prompt() -> str:
        builder = PromptBuilder(settings.paths.prompt, settings.paths.schema)
        prompt = builder.build("[[page 1]]\nJane Doe\njane@example.com")
        if "Jane Doe" not in prompt.user:
            raise AssertionError("document text is not in the rendered prompt")
        gemini = builder.response_schema()
        if any(isinstance(value, list) for value in _walk_types(gemini)):
            raise AssertionError("response schema still contains union types")
        return f"version {builder.version}, {len(prompt.system)} chars of rules"

    check("prompt + response schema", _prompt)

    def _layout() -> str:
        blocks = [
            ("Gina Carter", (40, 30, 380, 50), None),
            ("CONTACT", (40, 120, 90, 135), None),
            ("gina@example.com", (40, 140, 160, 155), None),
            ("SKILLS", (40, 180, 80, 195), None),
            ("Python, Go, SQL", (40, 200, 170, 215), None),
            ("Profile", (250, 120, 300, 135), None),
            ("Backend engineer with ten years of experience.", (250, 140, 520, 155), None),
            ("Experience", (250, 180, 320, 195), None),
        ]
        page = build_page(1, 595.0, 842.0, "pdfium", blocks, settings.layout)
        if page.columns != 2:
            raise AssertionError(f"expected 2 columns, got {page.columns}")
        if page.blocks[1].text != "CONTACT":
            raise AssertionError("left column should be read first")
        return f"{page.columns} columns detected, {len(page.blocks)} blocks"

    check("layout reconstruction", _layout)

    def _discover() -> str:
        directory = ROOT / "dataset" / "resumes"
        if not directory.is_dir():
            return "dataset/resumes not present, skipped"
        sources = discover(directory, settings)
        counts: dict[str, int] = {}
        for source in sources:
            counts[source.input_type] = counts.get(source.input_type, 0) + 1
        return f"{len(sources)} resumes {counts}"

    check("corpus discovery", _discover)
    check("ocr engine", lambda: warm_up(settings))

    if args.offline:
        print("skip  llm model (offline)")
    else:
        from resume_intelligence.extraction.llm_client import LLMClient

        def _model() -> str:
            client = LLMClient(settings.llm)
            client.verify_model()
            return f"{client.model} ({client.provider}, pinned, key accepted)"

        check("llm model", _model)

    print("")
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return EXIT_CONFIG
    print("selftest passed")
    return EXIT_OK


def _walk_types(node):
    """Every `type` value found inside a response schema."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "type":
                yield value
            else:
                yield from _walk_types(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_types(item)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Resume Intelligence System: extract structured resumes, "
                    "then evaluate them against labels/ie_gold.json.",
    )
    parser.add_argument("--version", action="version", version="resume-intelligence 1.0.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="extract resumes from a directory")
    extract.add_argument("--input", required=True, help="directory with resume folders or files")
    extract.add_argument("--output", required=True, help="output directory for extracted JSON")
    extract.add_argument("--only", default="", help="comma-separated resume ids")
    extract.add_argument("--limit", type=int, default=None, help="stop after N resumes")
    extract.add_argument("--refresh", action="store_true",
                         help="ignore the page and answer caches")
    extract.add_argument("--config", default=None, help="path to config.yaml")
    extract.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    evaluate = subparsers.add_parser("eval", help="score predictions against labels")
    evaluate.add_argument("--labels", required=True, help="labels/ directory or ie_gold.json")
    evaluate.add_argument("--output", required=True, help="path of the metrics JSON file")
    evaluate.add_argument("--predictions", default=None, help="default: out/extracted")
    evaluate.add_argument("--input", default=None, help="default: dataset/resumes (layout tiers)")
    evaluate.add_argument("--config", default=None, help="path to config.yaml")
    evaluate.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    selftest = subparsers.add_parser("selftest", help="check config, schema, OCR and model")
    selftest.add_argument("--offline", action="store_true", help="skip the Gemini API check")
    selftest.add_argument("--config", default=None, help="path to config.yaml")
    selftest.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = load_settings(Path(args.config) if args.config else None)
        configure_logging(
            "DEBUG" if getattr(args, "verbose", False) else settings.logging.level,
            settings.paths.logs,
        )
        if args.command == "extract":
            return cmd_extract(args, settings)
        if args.command == "eval":
            return cmd_eval(args, settings)
        if args.command == "selftest":
            return cmd_selftest(args, settings)
        parser.error(f"unknown command: {args.command}")
        return EXIT_CONFIG
    except ConfigurationError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except ResumeIntelligenceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_PARTIAL
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    started = time.monotonic()
    raise SystemExit(main())
