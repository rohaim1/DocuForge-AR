"""Logging: human-readable console output + per-project log files.

* ``logs/engine.log``  – everything (DEBUG), including every FFmpeg command line.
* ``logs/errors.log``  – warnings and errors only, for a quick post-mortem.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT_LOGGER = "docuforge"
_FMT_FILE = "%(asctime)s | %(levelname)-7s | %(threadName)-12s | %(name)s | %(message)s"
_FMT_CONSOLE = "%(asctime)s %(levelname)-7s %(message)s"


def _make_console_safe() -> None:
    # Arabic text must never crash logging on legacy Windows code pages.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def setup_console_logging(verbose: bool = False) -> logging.Logger:
    _make_console_safe()
    logger = logging.getLogger(ROOT_LOGGER)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if not any(getattr(h, "_docuforge_console", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FMT_CONSOLE, datefmt="%H:%M:%S"))
        handler._docuforge_console = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    for handler in logger.handlers:
        if getattr(handler, "_docuforge_console", False):
            handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    return logger


def attach_project_logs(log_dir: Path) -> list[logging.Handler]:
    """Add file handlers for one project run; returns them so the caller can detach later."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(ROOT_LOGGER)
    logger.setLevel(logging.DEBUG)
    handlers: list[logging.Handler] = []
    for name, level in (("engine.log", logging.DEBUG), ("errors.log", logging.WARNING)):
        handler = RotatingFileHandler(
            log_dir / name, maxBytes=5_000_000, backupCount=3, encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(_FMT_FILE))
        logger.addHandler(handler)
        handlers.append(handler)
    return handlers


def detach_handlers(handlers: list[logging.Handler]) -> None:
    logger = logging.getLogger(ROOT_LOGGER)
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()
