"""Small filesystem helpers: atomic writes and hashing (portable across Linux/Windows)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so readers never observe a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.chmod(tmp, 0o644)  # mkstemp creates 0600; outputs should be normally readable
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    atomic_write_bytes(Path(path), (text + "\n").encode("utf-8"))


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    """Stable hash of a JSON-serialisable object (used for checkpoint fingerprints)."""
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def temp_path_for(path: Path) -> Path:
    """Sibling temp path with the same extension (FFmpeg infers formats from extensions)."""
    path = Path(path)
    return path.with_name(f"{path.stem}.tmp{os.getpid()}{path.suffix}")


def remove_quietly(path: Path, attempts: int = 10, delay: float = 0.1) -> bool:
    """Delete a file without ever raising (used in cleanup paths, where an error must not mask
    the original exception). Retries briefly because on Windows a process that has just been
    killed, or an antivirus scan, can keep a new file open for a moment. True if it is gone."""
    for attempt in range(attempts):
        try:
            Path(path).unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if attempt == attempts - 1:
                return False
            time.sleep(delay * (attempt + 1))
    return False


def replace_with_retry(src: Path, dst: Path, attempts: int = 10, delay: float = 0.1) -> None:
    """``os.replace`` that tolerates the short-lived sharing violations Windows reports
    (PermissionError) right after a file was written by another process."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))
