"""Final assembly: stream-copy the scene segments, add the master audio as AAC, make a preview."""

from __future__ import annotations

import logging
from fractions import Fraction
from pathlib import Path

from docuforge import __version__
from docuforge.core.ffmpeg import run_ffmpeg
from docuforge.core.fsutil import temp_path_for

from .config import VideoConfig
from .render import BT709_FRAMES, COLOR_TAGS, encoder_args, movie_timescale_args

log = logging.getLogger(__name__)


def audio_args(cfg: VideoConfig, total_frames: int, fps: Fraction, samples: int, sample_rate: int) -> list[str]:
    args = ["-c:a", "aac", "-b:a", cfg.encoder.audio_bitrate, "-ar", str(sample_rate), "-ac", "2"]
    target = Fraction(total_frames) / fps * sample_rate
    if target.denominator == 1 and int(target) != samples:
        # master not frame-aligned (older audio build): pad/trim by < 1 frame so A/V end together
        args += ["-af", f"apad=whole_len={int(target)},atrim=end_sample={int(target)}"]
    return args


def write_concat_list(segment_paths: list[Path], list_path: Path) -> None:
    lines = ["ffconcat version 1.0"]
    for path in segment_paths:
        rel = Path(path).resolve().relative_to(list_path.parent.resolve()).as_posix()
        lines.append(f"file '{rel}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def assemble(segment_paths: list[Path], list_path: Path, audio_path: Path, out_path: Path, cfg: VideoConfig,
             *, total_frames: int, fps: Fraction, samples: int, sample_rate: int, title: str,
             reencode: str | None = None, size: tuple[int, int] | None = None) -> Path:
    """Concatenate segments (stream copy; ``reencode=<codec>`` re-encodes as a fallback) and
    mux the master audio. Written atomically."""
    write_concat_list(segment_paths, list_path)
    tmp = temp_path_for(out_path)
    video = ["-c:v", "copy"] if not reencode else [*encoder_args(cfg, reencode, *size, fps), *COLOR_TAGS]
    try:
        run_ffmpeg([
            "-f", "concat", "-safe", "0", "-i", str(list_path), "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0", *video,
            *audio_args(cfg, total_frames, fps, samples, sample_rate),
            "-frames:v", str(total_frames),
            "-metadata", f"title={title}", "-metadata", f"comment=DocuForge-AR {__version__}",
            "-metadata:s:a:0", "language=ara", *movie_timescale_args(sample_rate, fps),
            "-movflags", "+faststart", str(tmp),
        ], desc="assemble" + (" (re-encode)" if reencode else ""))
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


def make_preview(src: Path, out_path: Path, cfg: VideoConfig, fmt: str, *, audio_path: Path | None = None,
                 samples: int | None = None, sample_rate: int = 48000, fps: Fraction = Fraction(30)) -> Path:
    """Small H.264/AAC copy for quick review and sharing.

    The audio is encoded from the lossless master (not from the final's AAC, which would add a
    second generation of loss and lose the exact end trim), padded/trimmed to ``samples``.
    """
    p = cfg.preview
    scale = f"scale=-2:{p.height}" if fmt == "landscape" else f"scale={p.height}:-2"
    tmp = temp_path_for(out_path)
    if audio_path is not None:
        inputs = ["-i", str(src), "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        inputs = ["-i", str(src), "-map", "0:v:0", "-map", "0:a:0"]
    trim = ["-af", f"apad=whole_len={samples},atrim=end_sample={samples}"] if samples else []
    try:
        run_ffmpeg([
            *inputs,
            "-vf", ",".join([f"{scale}:flags=lanczos", "format=yuv420p", *BT709_FRAMES]),
            "-c:v", "libx264", "-preset", p.preset, "-crf", str(p.crf), "-profile:v", "high", *COLOR_TAGS,
            "-c:a", "aac", "-b:a", p.audio_bitrate, "-ar", str(sample_rate), "-ac", "2", *trim,
            *movie_timescale_args(sample_rate, fps), "-movflags", "+faststart", str(tmp),
        ], desc=f"preview {fmt}")
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path
