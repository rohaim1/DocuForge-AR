"""Local images and video clips supplied by the user.

Lookup for a scene ``s01`` (first match wins):

1. ``visual.file`` / ``visual.files`` in the script (absolute, or relative to the script's
   folder, the working directory or the project folder);
2. ``<dir>/s01.jpg``, ``<dir>/s01_2.mp4``... and every file inside ``<dir>/s01/`` for each
   search folder: ``--visuals`` folders, ``projects/<name>/visuals/``, ``assets/visuals/``.

Every file is validated before use (decodable, non-empty); a broken file is reported and
skipped, never fatal.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from docuforge.core.ffmpeg import FFmpegError, probe_json
from docuforge.core.fsutil import sha256_file

from .base import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, ProviderContext, Shot, VisualProvider, register_visual_provider

log = logging.getLogger(__name__)

MIN_SIDE = 64


def media_kind(path: Path) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return None


def inspect_media(path: Path, origin: str) -> Shot:
    """Validate a still or a clip. Raises ValueError with a readable reason when unusable."""
    path = Path(path)
    kind = media_kind(path)
    if kind is None:
        raise ValueError(f"unsupported file type {path.suffix or '(none)'}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("file is missing or empty")
    if kind == "image":
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:  # verify() leaves the image unusable: reopen and decode
                im.load()
                width, height = im.size
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise ValueError(f"image cannot be decoded ({exc})") from exc
        duration = None
    else:
        try:
            info = probe_json(path, "-select_streams", "v:0", "-show_entries",
                              "stream=width,height,duration,nb_frames:format=duration")
        except FFmpegError as exc:
            raise ValueError(f"video cannot be read ({str(exc).splitlines()[0]})") from exc
        streams = info.get("streams") or []
        if not streams:
            raise ValueError("file has no video stream")
        width, height = int(streams[0].get("width") or 0), int(streams[0].get("height") or 0)
        duration = _float(streams[0].get("duration")) or _float((info.get("format") or {}).get("duration"))
        if path.suffix.lower() != ".gif" and (not duration or duration <= 0.05):
            raise ValueError("video has no measurable duration")
    if min(width, height) < MIN_SIDE:
        raise ValueError(f"resolution {width}x{height} is too small")
    return Shot(kind=kind, origin=origin, path=path.resolve(), width=width, height=height,
                duration=duration, identity=sha256_file(path))


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _natural_key(path: Path) -> tuple:
    return tuple(int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name))


def scene_files(directory: Path, scene_id: str) -> list[Path]:
    """``s01.jpg``, ``s01_2.mp4``, ``s01-3.png`` and everything inside ``s01/``, in natural order."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    pattern = re.compile(rf"^{re.escape(scene_id)}(?:[_-](\d+))?$", re.IGNORECASE)
    found: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        if path.is_file() and media_kind(path):
            match = pattern.match(path.stem)
            if match:
                found.append((int(match.group(1) or 0), path))
    files = [p for _, p in sorted(found, key=lambda item: (item[0], _natural_key(item[1])))]
    folder = directory / scene_id
    if folder.is_dir():
        files += sorted((p for p in folder.iterdir() if p.is_file() and media_kind(p)), key=_natural_key)
    return files


@register_visual_provider
class LocalProvider(VisualProvider):
    name = "local"

    def find(self, scene, ctx: ProviderContext) -> list[Shot]:
        shots: list[Shot] = []
        for ref in scene.visual.files:
            path = self._resolve(ref, ctx.base_dirs)
            if path is None:
                ctx.degradations.append(f"[{scene.id}] visual file not found: {ref}")
                log.warning("[%s] visual file not found: %s", scene.id, ref)
                continue
            shot = self._load(path, "local:script", scene.id, ctx)
            if shot:
                shots.append(shot)
        if shots:
            return self._with_start(shots, scene)
        for directory in ctx.search_dirs:
            for path in scene_files(directory, scene.id):
                shot = self._load(path, f"local:{directory.name or directory}", scene.id, ctx)
                if shot:
                    shots.append(shot)
            if shots:
                break
        return self._with_start(shots, scene)

    @staticmethod
    def _with_start(shots: list[Shot], scene) -> list[Shot]:
        for shot in shots:
            if shot.kind == "video":
                shot.start = scene.visual.start
        return shots

    @staticmethod
    def _resolve(ref: str, base_dirs: list[Path]) -> Path | None:
        candidate = Path(ref).expanduser()
        if candidate.is_absolute():
            return candidate if candidate.is_file() else None
        for base in base_dirs:
            path = Path(base) / candidate
            if path.is_file():
                return path
        return None

    @staticmethod
    def _load(path: Path, origin: str, scene_id: str, ctx: ProviderContext) -> Shot | None:
        try:
            return inspect_media(path, origin)
        except (ValueError, OSError) as exc:
            ctx.degradations.append(f"[{scene_id}] skipped unusable visual {path.name}: {exc}")
            log.warning("[%s] skipped unusable visual %s: %s", scene_id, path, exc)
            return None
