"""Verification of a finished video with ffprobe/ffmpeg: codecs, geometry, frame rate, exact
frame count, A/V duration against the master audio, full decode, unexpected black frames."""

from __future__ import annotations

import logging
import re
from fractions import Fraction
from pathlib import Path

from docuforge.audio.qa import Check
from docuforge.core.ffmpeg import FFmpegError, probe_json, run_ffmpeg

log = logging.getLogger(__name__)


def _fraction(value: str | None) -> Fraction | None:
    try:
        return Fraction(value) if value and value != "0/0" else None
    except (ValueError, ZeroDivisionError):
        return None


def probe_video(path: Path) -> dict:
    info = probe_json(path, "-show_streams", "-show_format")
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {"video": video or {}, "audio": audio or {}, "format": info.get("format") or {}}


def count_frames(path: Path) -> int:
    """Decodes the whole video stream (also proves it decodes)."""
    info = probe_json(path, "-v", "error", "-count_frames", "-select_streams", "v:0",
                      "-show_entries", "stream=nb_read_frames", timeout=3600)
    return int((info.get("streams") or [{}])[0].get("nb_read_frames") or 0)


def decode_errors(path: Path) -> str:
    proc = run_ffmpeg(["-i", str(path), "-map", "0", "-f", "null", "-"], desc="decode check", loglevel="error",
                      timeout=3600)
    return proc.stderr.strip()


def black_intervals(path: Path, min_seconds: float = 0.5) -> list[tuple[float, float]]:
    proc = run_ffmpeg(["-i", str(path), "-map", "0:v:0", "-vf", f"blackdetect=d={min_seconds}:pic_th=0.97:pix_th=0.06",
                       "-an", "-f", "null", "-"], desc="black detect", loglevel="info", timeout=3600)
    found = re.findall(r"black_start:([\d.]+)\s+black_end:([\d.]+)", proc.stderr)
    return [(float(a), float(b)) for a, b in found]


def check_video(path: Path, *, width: int, height: int, fps: Fraction, total_frames: int,
                audio_duration: float, sample_rate: int, fade_in: float = 0.0, fade_out: float = 0.0,
                full: bool = True, exact_master: bool = True) -> tuple[list[Check], dict]:
    """``exact_master``: the master lasts a whole number of frames, so the AAC track must match
    it exactly; otherwise (a legacy, unaligned master) the < 1 frame of padding is only a warning."""
    checks: list[Check] = []
    stats: dict = {}
    try:
        p = probe_video(path)
    except FFmpegError as exc:
        return [Check("probe", False, str(exc).splitlines()[0])], stats
    v, a, f = p["video"], p["audio"], p["format"]
    expected_video = float(Fraction(total_frames) / fps)
    stats.update({
        "size_mb": round(int(f.get("size") or 0) / 1e6, 2),
        "format_duration": float(f.get("duration") or 0),
        "video": {k: v.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "r_frame_rate",
                                         "avg_frame_rate", "nb_frames", "duration", "color_space",
                                         "color_primaries", "color_transfer", "color_range", "bit_rate")},
        "audio": {k: a.get(k) for k in ("codec_name", "profile", "sample_rate", "channels", "duration",
                                         "bit_rate", "nb_frames")},
    })
    checks.append(Check("video_codec", v.get("codec_name") == "h264" and v.get("pix_fmt") == "yuv420p",
                        f"{v.get('codec_name')} {v.get('profile')} {v.get('pix_fmt')}"))
    checks.append(Check("audio_codec", a.get("codec_name") == "aac" and int(a.get("sample_rate") or 0) == sample_rate
                        and int(a.get("channels") or 0) == 2,
                        f"{a.get('codec_name')} {a.get('profile')} {a.get('sample_rate')} Hz {a.get('channels')} ch"))
    checks.append(Check("dimensions", (v.get("width"), v.get("height")) == (width, height),
                        f"{v.get('width')}x{v.get('height')} (expected {width}x{height})"))
    rate = _fraction(v.get("r_frame_rate"))
    checks.append(Check("frame_rate", rate == fps, f"{v.get('r_frame_rate')} (expected {fps})"))
    checks.append(Check("bt709", v.get("color_space") == "bt709" and v.get("color_primaries") == "bt709",
                        f"{v.get('color_space')}/{v.get('color_primaries')}/{v.get('color_transfer')} "
                        f"{v.get('color_range')}", fatal=False))
    nb = int(v.get("nb_frames") or 0)
    checks.append(Check("frame_count", nb == total_frames, f"{nb} frames in the container (expected {total_frames})"))

    v_dur = float(v.get("duration") or 0.0)
    a_dur = float(a.get("duration") or 0.0)
    fmt_dur = float(f.get("duration") or 0.0)
    tol = 0.5 / sample_rate + 1e-6     # ffprobe prints 6 decimals
    checks.append(Check("video_duration", abs(v_dur - expected_video) <= 1e-3,
                        f"{v_dur:.6f}s = {nb} frames / {fps} fps (expected {expected_video:.6f}s)"))
    checks.append(Check("audio_matches_master", abs(a_dur - audio_duration) <= max(tol, 1e-6),
                        f"AAC {a_dur:.6f}s vs master_audio.wav {audio_duration:.6f}s "
                        f"(diff {(a_dur - audio_duration) * 1000:+.3f} ms)", fatal=exact_master))
    checks.append(Check("av_sync", abs(v_dur - a_dur) <= 1e-3 and abs(fmt_dur - v_dur) <= 1e-3,
                        f"video {v_dur:.6f}s, audio {a_dur:.6f}s, container {fmt_dur:.6f}s"))
    if full:
        try:
            decoded = count_frames(path)
            errors = decode_errors(path)
            checks.append(Check("full_decode", decoded == total_frames and not errors,
                                f"{decoded} frames decoded" + (f"; errors: {errors.splitlines()[0]}" if errors else
                                                               ", no decoder errors")))
            stats["decoded_frames"] = decoded
        except FFmpegError as exc:
            checks.append(Check("full_decode", False, str(exc).splitlines()[0]))
        try:
            black = black_intervals(path)
            allowed_end = fmt_dur - fade_out - 0.05
            unexpected = [(s, e) for s, e in black if not (e <= fade_in + 0.6 or s >= allowed_end)]
            stats["black_intervals"] = black
            checks.append(Check("no_black_gaps", not unexpected,
                                "only the programme fades" if not unexpected else f"black at {unexpected}",
                                fatal=False))
        except FFmpegError as exc:
            checks.append(Check("no_black_gaps", False, str(exc).splitlines()[0], fatal=False))
    return checks, stats
