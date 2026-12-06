"""Minimal ``.env`` loader (no third-party dependency).

Only ``KEY=VALUE`` lines are read; ``#`` comments, blank lines and an optional ``export``
prefix are accepted, and values may be single- or double-quoted. Existing environment
variables win unless ``override`` is set, so CI secrets always take precedence.
Values are never logged.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

log = logging.getLogger(__name__)

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def parse_dotenv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        values[key] = value
    return values


def default_dotenv_paths() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[2]
    paths = [Path.cwd() / ".env"]
    if (repo_root / ".env").resolve() != paths[0].resolve():
        paths.append(repo_root / ".env")
    return paths


def load_dotenv(paths: list[Path] | None = None, override: bool = False) -> list[str]:
    """Load every existing file in ``paths`` (default: ./.env then <repo>/.env).
    Returns the names of the variables that were set."""
    loaded: list[str] = []
    for path in paths if paths is not None else default_dotenv_paths():
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            continue
        except OSError as exc:
            log.warning("Could not read %s: %s", path, exc)
            continue
        for key, value in parse_dotenv(text).items():
            if override or key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
        log.debug("Loaded %s (%d variable(s))", path, len(loaded))
    return loaded
