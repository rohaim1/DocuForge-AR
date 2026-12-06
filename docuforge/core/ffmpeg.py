"""Portable wrappers around the ``ffmpeg`` / ``ffprobe`` executables.

Everything goes through ``subprocess`` with argument lists (never a shell), so the same
code runs on Linux, Windows and GitHub Actions. Binaries are found on PATH or through the
``DOCUFORGE_FFMPEG`` / ``DOCUFORGE_FFPROBE`` environment variables.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 1800.0  # seconds; long documentaries can take a while to master


class FFmpegError(RuntimeError):
    def __init__(self, message: str, cmd: Sequence[str] | None = None, stderr: str = ""):
        super().__init__(message)
        self.cmd = list(cmd or [])
        self.stderr = stderr

    def __str__(self) -> str:  # include the useful tail of stderr in logs
        base = super().__str__()
        tail = "\n".join(self.stderr.strip().splitlines()[-12:])
        return f"{base}\n{tail}" if tail else base


@lru_cache(maxsize=None)
def ffmpeg_bin() -> str:
    return _find_binary("ffmpeg", "DOCUFORGE_FFMPEG")


@lru_cache(maxsize=None)
def ffprobe_bin() -> str:
    return _find_binary("ffprobe", "DOCUFORGE_FFPROBE")


def _find_binary(name: str, env_var: str) -> str:
    override = os.environ.get(env_var)
    if override:
        if Path(override).is_file():
            return override
        raise FFmpegError(f"{env_var} points to a missing file: {override}")
    found = shutil.which(name)
    if not found:
        raise FFmpegError(
            f"'{name}' was not found on PATH. Install FFmpeg (Linux: apt install ffmpeg, "
            f"Windows: winget install Gyan.FFmpeg) or set {env_var}."
        )
    return found


@lru_cache(maxsize=None)
def ffmpeg_version() -> tuple[int, int] | None:
    """(major, minor) of the FFmpeg build, or None for date/git builds we cannot parse."""
    try:
        out = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-version"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(r"ffmpeg version [nN]?(\d+)\.(\d+)", out)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def filter_script_variants(script_path: Path) -> list[list[str]]:
    """Ways to load a ``-filter_complex`` graph from a file, most likely first.

    Graphs are written to files (not the command line) because ducking envelopes for long
    documentaries are long, and Windows caps command lines at ~32k characters.
    FFmpeg >= 7 reads ``-/filter_complex <file>``; older builds need ``-filter_complex_script``
    (deprecated in 7, dropped later). Both are returned so a mis-detected version still works.
    """
    modern = ["-/filter_complex", str(script_path)]
    legacy = ["-filter_complex_script", str(script_path)]
    version = ffmpeg_version()
    return [modern, legacy] if version is None or version >= (7, 0) else [legacy, modern]


def is_option_error(exc: FFmpegError) -> bool:
    """True when FFmpeg rejected the command line itself (unknown option), not the media."""
    text = exc.stderr.lower()
    return any(s in text for s in ("unrecognized option", "option not found", "error splitting the argument list"))


def run_ffmpeg(
    args: Sequence[str],
    *,
    desc: str = "ffmpeg",
    loglevel: str = "error",
    timeout: float | None = DEFAULT_TIMEOUT,
    cwd: Path | str | None = None,
) -> subprocess.CompletedProcess:
    """Run ffmpeg. ``cwd`` lets filters such as ``ass`` take short relative paths, which avoids
    escaping Windows drive letters (``C:``) inside filter arguments."""
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-loglevel", loglevel, *args]
    log.debug("[%s] %s%s", desc, subprocess.list2cmdline(cmd), f"  (cwd={cwd})" if cwd else "")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            cwd=str(cwd) if cwd else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"{desc}: timed out after {timeout}s", cmd) from exc
    except OSError as exc:
        raise FFmpegError(f"{desc}: could not start ffmpeg ({exc})", cmd) from exc
    if proc.returncode != 0:
        raise FFmpegError(f"{desc}: ffmpeg exited with code {proc.returncode}", cmd, proc.stderr)
    return proc


def decode_pcm(path: Path, sample_rate: int, channels: int = 1, fmt: str = "f32le") -> bytes:
    """Decode any audio file to raw interleaved PCM bytes."""
    cmd = [
        ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(path), "-vn", "-ac", str(channels), "-ar", str(sample_rate), "-f", fmt, "-",
    ]
    log.debug("[decode] %s", subprocess.list2cmdline(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=DEFAULT_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FFmpegError(f"decode {path}: {exc}", cmd) from exc
    if proc.returncode != 0:
        raise FFmpegError(
            f"decode {path}: ffmpeg exited with code {proc.returncode}", cmd,
            proc.stderr.decode("utf-8", "replace"),
        )
    return proc.stdout


@dataclass
class AudioInfo:
    path: str
    duration: float
    sample_rate: int
    channels: int
    codec: str
    format: str
    size_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def probe_audio(path: Path) -> AudioInfo:
    path = Path(path)
    if not path.is_file():
        raise FFmpegError(f"probe: file not found: {path}")
    cmd = [
        ffprobe_bin(), "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels,duration:format=duration,format_name",
        "-of", "json", str(path),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FFmpegError(f"probe {path}: {exc}", cmd) from exc
    if proc.returncode != 0:
        raise FFmpegError(f"probe {path}: ffprobe exited with code {proc.returncode}", cmd, proc.stderr)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError(f"probe {path}: no audio stream", cmd, proc.stderr)
    stream, fmt = streams[0], data.get("format") or {}
    duration = _to_float(stream.get("duration")) or _to_float(fmt.get("duration")) or 0.0
    return AudioInfo(
        path=str(path),
        duration=duration,
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        codec=str(stream.get("codec_name") or ""),
        format=str(fmt.get("format_name") or ""),
        size_bytes=path.stat().st_size,
    )


def probe_json(path: Path, *extra: str, timeout: float = 300) -> dict:
    """Raw ``ffprobe -of json`` output (streams + format unless ``extra`` says otherwise)."""
    path = Path(path)
    if not path.is_file():
        raise FFmpegError(f"probe: file not found: {path}")
    args = list(extra) or ["-show_streams", "-show_format"]
    cmd = [ffprobe_bin(), "-v", "error", *args, "-of", "json", str(path)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FFmpegError(f"probe {path}: {exc}", cmd) from exc
    if proc.returncode != 0:
        raise FFmpegError(f"probe {path}: ffprobe exited with code {proc.returncode}", cmd, proc.stderr)
    return json.loads(proc.stdout or "{}")


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class LoudnessStats:
    integrated_lufs: float
    true_peak_dbtp: float
    lra: float
    sample_peak_db: float
    mean_volume_db: float

    def to_dict(self) -> dict:
        return {k: round(v, 2) for k, v in asdict(self).items()}


def measure_loudness(path: Path) -> LoudnessStats:
    """EBU R128 integrated loudness / true peak (loudnorm analysis) + sample peak (volumedetect)."""
    proc = run_ffmpeg(
        # volumedetect is a pass-through analyser, so it must come first to see the original signal.
        ["-i", str(path), "-af", "volumedetect,loudnorm=print_format=json", "-f", "null", "-"],
        desc="measure loudness", loglevel="info",
    )
    err = proc.stderr
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", err, flags=re.S)
    if not blocks:
        raise FFmpegError("measure loudness: loudnorm summary not found", stderr=err)
    summary = json.loads(blocks[-1])
    max_vol = re.findall(r"max_volume:\s*(-?[\d.]+|-inf) dB", err)
    mean_vol = re.findall(r"mean_volume:\s*(-?[\d.]+|-inf) dB", err)
    return LoudnessStats(
        integrated_lufs=_db(summary.get("input_i")),
        true_peak_dbtp=_db(summary.get("input_tp")),
        lra=_db(summary.get("input_lra")),
        sample_peak_db=_db(max_vol[-1] if max_vol else None),
        mean_volume_db=_db(mean_vol[-1] if mean_vol else None),
    )


def _db(value) -> float:
    """Parse a dB/LUFS figure; silence ('-inf') becomes a finite floor so JSON stays valid."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return -120.0
    if val != val or val < -120.0:  # NaN or -inf
        return -120.0
    return min(val, 120.0)
