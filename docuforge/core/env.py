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


SECRET_KEYS = ("GEMINI_API_KEY", "PEXELS_API_KEY", "HF_TOKEN", "POLLINATIONS_API_KEY")


def save_dotenv_values(values: dict[str, str], path: Path | None = None) -> Path:
    """Set keys in a ``.env`` file (created with owner-only permissions), keeping other lines.
    An empty value removes the key. The process environment is updated too."""
    path = Path(path) if path else default_dotenv_paths()[-1]
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    pending = {k: v for k, v in values.items()}
    out = []
    for line in lines:
        match = _LINE.match(line.strip())
        key = match.group(1) if match else None
        if key in pending:
            value = pending.pop(key)
            if value:
                out.append(f"{key}={_quote(value)}")
            continue
        out.append(line)
    out += [f"{k}={_quote(v)}" for k, v in pending.items() if v]
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    for key, value in values.items():
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    return path


def _quote(value: str) -> str:
    if any(c in value for c in "\r\n"):
        raise ValueError("a key cannot contain line breaks")
    return f'"{value}"' if any(c.isspace() or c in "#'\"" for c in value) else value


def key_status(keys=SECRET_KEYS) -> dict[str, str | None]:
    """Masked view of the keys (never the values): 'set ...ab12' or None."""
    return {k: (f"…{os.environ[k][-4:]}" if len(os.environ.get(k, "")) >= 8 else "set") if os.environ.get(k)
            else None for k in keys}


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
