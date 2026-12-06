"""Checkpoint store (``state.json``).

Every finished scene is recorded with a fingerprint of everything that determines its
audio (text, voice, provider, processing settings). On resume, a scene is reused only if the
fingerprint matches *and* its files still pass integrity checks, so an interrupted
200-scene documentary restarts where it stopped and never re-renders finished scenes.
"""

from __future__ import annotations

import datetime as _dt
import logging
import threading
from pathlib import Path

from docuforge.core.fsutil import atomic_write_json, read_json

log = logging.getLogger(__name__)

STATE_VERSION = 1


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class StateStore:
    def __init__(self, path: Path, sections: tuple[str, ...] = ("scenes", "alignment", "external")):
        self.path = Path(path)
        self.sections = sections
        self._lock = threading.RLock()
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                data = read_json(self.path)
                if isinstance(data, dict) and data.get("version") == STATE_VERSION:
                    for section in self.sections:
                        data.setdefault(section, {})
                    data.setdefault("runs", [])
                    return data
                log.warning("Checkpoint %s has an unknown format; starting fresh", self.path)
            except ValueError as exc:
                # A corrupt checkpoint must not block production: keep a copy, start fresh.
                backup = self.path.with_suffix(".corrupt.json")
                self.path.replace(backup)
                log.error("Checkpoint was corrupt (%s); moved to %s and starting fresh", exc, backup)
        return {"version": STATE_VERSION, "created_at": utc_now(), **{k: {} for k in self.sections}, "runs": []}

    def save(self) -> None:
        with self._lock:
            self.data["updated_at"] = utc_now()
            atomic_write_json(self.path, self.data)

    def get(self, section: str, key: str) -> dict | None:
        with self._lock:
            value = self.data[section].get(key)
            return dict(value) if isinstance(value, dict) else None

    def put(self, section: str, key: str, record: dict, save: bool = True) -> None:
        with self._lock:
            record = dict(record)
            record["updated_at"] = utc_now()
            self.data[section][key] = record
            if save:
                self.save()

    def drop(self, section: str, key: str) -> None:
        with self._lock:
            self.data[section].pop(key, None)

    def add_run(self, summary: dict) -> None:
        with self._lock:
            self.data["runs"] = (self.data["runs"] + [summary])[-50:]
            self.save()
