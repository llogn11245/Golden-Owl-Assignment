"""Logging setup: one line-oriented logger to stderr and to `logs/run.log`.

The console stays readable for a human watching a run; the file keeps the same
records plus timestamps so a failure can be inspected afterwards.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_CONSOLE_FORMAT = "%(message)s"
_configured: set[str] = set()


def configure_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Attach handlers once per process."""
    root = logging.getLogger("resume_intelligence")
    if getattr(root, "_configured_by_us", False):
        root.setLevel(level)
        return

    root.setLevel(level)
    root.propagate = False

    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    root.addHandler(console)

    if log_dir is not None:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(Path(log_dir) / "run.log", encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(_FORMAT))
            root.addHandler(file_handler)
        except OSError:  # a read-only checkout must not stop an extraction
            pass

    root._configured_by_us = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"resume_intelligence.{name}")


__all__ = ["configure_logging", "get_logger"]
