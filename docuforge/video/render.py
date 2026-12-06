"""Track planning, frame compositing and per-scene segment encoding.

Every scene becomes one H.264 segment covering exactly its frames ``[frame_start, frame_end)``.
Inside a segment, frames are composited in Python (Ken Burns stills, decoded clips,
procedural plates, dissolves) and piped as raw RGB into FFmpeg, which applies, in order:

1. the unified colour grade (RGB: colour balance, contrast curve, saturation, optional LUT),
2. the vignette,
3. the ASS overlays (captions, cards, HUD) at programme time,
4. programme fades, BT.709 conversion to 4:2:0 and film grain,
5. libx264.

Scenes are independent, so they render in parallel and are checkpointed one by one; the
final file is a stream copy of the segments plus the AAC-encoded master audio.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from PIL import Image

from docuforge.core.ffmpeg import FFmpegError, ffmpeg_bin
from docuforge.core.fsutil import remove_quietly, replace_with_retry, sha256_json

from .config import VideoConfig
from .motion import FrameSource, PlateSource, SourceError, VideoSource, load_still, plan_move
from .procedural import PLATE_VERSION, cached_plate
from .providers.base import Shot
from .timeline import VideoTimeline

log = logging.getLogger(__name__)

RENDER_VERSION = 2
COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
# Recent FFmpeg (7.1+) encoders take colour metadata from the frames, not only from the options
# above: raw RGB input has no primaries/transfer, so they would be written as "unknown".
BT709_FRAMES = ["setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"]


# --------------------------------------------------------------------------- capabilities

@lru_cache(maxsize=None)
def ffmpeg_capabilities() -> tuple[frozenset, frozenset]:
    """(filters, encoders) compiled into the FFmpeg build."""
    def names(flag: str, col: int) -> frozenset:
        try:
            out = subprocess.run([ffmpeg_bin(), "-hide_banner", flag], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return frozenset()
        found = set()
        for line in out.splitlines():
            parts = line.split()
            if len(parts) > col and not line.startswith(" ="):
                found.add(parts[col])
        return frozenset(found)
    return names("-filters", 1), names("-encoders", 1)


def has_filter(name: str) -> bool:
    return name in ffmpeg_capabilities()[0]


@lru_cache(maxsize=None)
def mp4_muxer_options() -> frozenset:
    """Private options of FFmpeg's mp4 muxer (e.g. ``movie_timescale``, FFmpeg >= 4.3)."""
    try:
        out = subprocess.run([ffmpeg_bin(), "-hide_banner", "-h", "muxer=mp4"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    return frozenset(line.split()[0].lstrip("-") for line in out.splitlines() if line.strip().startswith("-"))


def movie_timescale_args(sample_rate: int, fps: Fraction) -> list[str]:
    """MP4 edit lists are written in the movie timescale (FFmpeg default: 1/1000 s), which
    truncates an AAC track whose exact length is not a whole number of milliseconds (e.g. 458
    frames = 15.266667 s -> 15.266 s). A timescale that divides both one audio sample and one
    video frame keeps the AAC duration sample-exact."""
    if "movie_timescale" not in mp4_muxer_options():
        return []
    return ["-movie_timescale", str(math.lcm(int(sample_rate), Fraction(fps).numerator))]


def h264_encoder(preferred: str) -> str:
    encoders = ffmpeg_capabilities()[1]
    for name in (preferred, "libx264", "libopenh264"):
        if name in encoders:
            return name
    raise FFmpegError("No H.264 encoder (libx264 / libopenh264) in this FFmpeg build")


def encoder_args(cfg: VideoConfig, codec: str, width: int, height: int, fps: Fraction) -> list[str]:
    e = cfg.encoder
    gop = max(1, int(round(float(fps) * e.gop_seconds)))
    if codec == "libopenh264":
        bitrate = int(width * height * float(fps) * 0.12)
        return ["-c:v", codec, "-b:v", str(bitrate), "-g", str(gop), "-pix_fmt", "yuv420p"]
    args = ["-c:v", codec, "-preset", e.preset, "-crf", str(e.crf), "-profile:v", e.profile,
            "-g", str(gop), "-pix_fmt", "yuv420p"]
    if e.tune:
        args += ["-tune", e.tune]
    if e.threads:
        args += ["-threads", str(e.threads)]
    return args


# --------------------------------------------------------------------------- grade

def _saturation(s: float) -> str:
    r, g, b = 0.2126, 0.7152, 0.0722   # BT.709 luma weights keep brightness while desaturating
    m = [[r + (1 - r) * s, g * (1 - s), b * (1 - s)],
         [r * (1 - s), g + (1 - g) * s, b * (1 - s)],
         [r * (1 - s), g * (1 - s), b + (1 - b) * s]]
    return _mixer(m)


def _mixer(m) -> str:
    keys = (("rr", "rg", "rb"), ("gr", "gg", "gb"), ("br", "bg", "bb"))
    return "colorchannelmixer=" + ":".join(f"{keys[i][j]}={m[i][j]:.4f}" for i in range(3) for j in range(3))


def _sepia(amount: float, saturation: float) -> str:
    sepia = [[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]]
    r, g, b = 0.2126, 0.7152, 0.0722
    sat = [[r + (1 - r) * saturation, g * (1 - saturation), b * (1 - saturation)],
           [r * (1 - saturation), g + (1 - g) * saturation, b * (1 - saturation)],
           [r * (1 - saturation), g * (1 - saturation), b + (1 - b) * saturation]]
    m = [[(1 - amount) * sat[i][j] + amount * sepia[i][j] for j in range(3)] for i in range(3)]
    return _mixer(m)


GRADE_PRESETS: dict[str, list[str]] = {
    # teal shadows / warm highlights, gentle S-curve with lifted blacks, slightly muted colour
    "documentary": [
        "colorbalance=rs=-0.035:gs=0.005:bs=0.045:rm=-0.01:bm=0.01:rh=0.045:gh=0.012:bh=-0.035",
        "curves=master='0/0.025 0.25/0.215 0.5/0.5 0.75/0.79 1/0.975'",
        _saturation(0.88),
    ],
    "warm_archive": [
        _sepia(0.32, 0.75),
        "colorbalance=rs=0.03:bs=-0.04:rh=0.04:bh=-0.05",
        "curves=master='0/0.05 0.3/0.27 0.7/0.74 1/0.95'",
    ],
    "cold_mystery": [
        "colorbalance=rs=-0.06:gs=0.01:bs=0.07:rm=-0.03:bm=0.04:rh=-0.01:bh=0.03",
        "curves=master='0/0.02 0.3/0.24 0.6/0.6 1/0.94'",
        _saturation(0.78),
    ],
    "neutral": ["curves=master='0/0.01 0.25/0.23 0.75/0.77 1/0.99'"],
    "none": [],
}


def grade_filters(cfg: VideoConfig, lut_name: str | None) -> list[str]:
    g = cfg.grade
    if g.preset not in GRADE_PRESETS:
        raise ValueError(f"grade.preset must be one of {', '.join(GRADE_PRESETS)}")
    chain = list(GRADE_PRESETS[g.preset])
    if lut_name:
        chain.append(f"lut3d=file={lut_name}")
    if g.vignette > 0:
        chain.append(f"vignette=a={0.12 + 0.6 * g.vignette:.3f}")
    return chain


# --------------------------------------------------------------------------- track

@dataclass
class TrackEntry:
    key: str                 # scene_id#shot
    scene_id: str
    shot: Shot
    g0: int                  # first global frame (incl. the incoming transition)
    g1: int                  # end (exclusive)
    t_in: int                # transition frames overlapping the previous entry
    kind_in: str             # dissolve | dip | cut
    motion: str
    focus: tuple[float, float]
    index: int               # running shot counter (deterministic motion variety)

    def identity(self, cfg: VideoConfig) -> dict:
        m = cfg.motion
        scrim = caption_scrim(cfg) if self.shot.kind in PHOTOGRAPHIC else 0.0
        return {
            "shot": self.shot.identity, "kind": self.shot.kind, "style": self.shot.style, "seed": self.shot.seed,
            "start": self.shot.start, "g": [self.g0, self.g1, self.t_in], "in": self.kind_in,
            "motion": self.motion if m.enabled else "off", "focus": list(self.focus), "i": self.index,
            "m": [m.zoom, m.pan, m.easing, m.video_push], "scrim": scrim,
        }


PHOTOGRAPHIC = ("image", "video")


def caption_scrim(cfg: VideoConfig) -> float:
    """Strength of the gradient laid under captions on photos and footage (0 when unused)."""
    c = cfg.captions
    return float(c.scrim) if c.enabled and c.mode != "off" and not c.box else 0.0


def scrim_mask(cfg: VideoConfig, fmt: str, canvas: tuple[int, int]) -> Image.Image | None:
    """Vertical gradient mask ("L") that darkens the caption area of a photographic layer.

    Opaque procedural plates are designed with dark lower thirds already; photos and footage
    are not, so a light scrim keeps captions readable without a hard box.
    """
    strength = caption_scrim(cfg)
    if strength <= 0:
        return None
    c = cfg.captions
    W, H = canvas
    vertical = fmt == "vertical"
    margin = c.vertical_margin if vertical else c.margin
    size = c.vertical_size if vertical else c.size
    full = H * (1.0 - margin) - c.max_lines * size * H * 1.35 - 0.03 * H   # top of the caption block
    feather = 0.20 * H
    column = []
    for y in range(H):
        t = min(1.0, max(0.0, (y - (full - feather)) / feather))
        column.append(round(255 * strength * t * t * (3 - 2 * t)))
    mask = Image.new("L", (1, H))
    mask.putdata(column)
    return mask.resize((W, H), Image.NEAREST)


def _split_points(scene, n: int, fps: Fraction, min_len: int) -> list[int]:
    b, e = scene.frame_start, scene.frame_end
    points = [b]
    gaps = []
    for w1, w2 in zip(scene.words, scene.words[1:]):
        if w2.start >= w1.end:
            gaps.append(int(round((w1.end + w2.start) / 2 * fps)))
    part = (e - b) / n
    for k in range(1, n):
        ideal = b + part * k
        near = [g for g in gaps if abs(g - ideal) <= part * 0.25 and g - points[-1] >= min_len]
        cut = min(near, key=lambda g: abs(g - ideal)) if near else int(round(ideal))
        points.append(max(points[-1] + min_len, cut))
    points.append(e)
    return points


def plan_track(tl: VideoTimeline, shots: dict[str, list[Shot]], cfg: VideoConfig) -> list[TrackEntry]:
    fps = tl.fps
    T = int(round(cfg.transition.duration * fps))
    Ts = int(round(cfg.transition.shot_duration * fps))
    min_shot = int(round(2.5 * fps))
    entries: list[TrackEntry] = []
    counter = 0
    for i, scene in enumerate(tl.scenes):
        kind = scene.visual.transition or cfg.transition.kind
        if i == 0 or kind == "cut":
            t_in, kind = 0, "cut"
        else:
            t_in = min(T, tl.scenes[i - 1].frames // 2, scene.frames // 2)
        scene_shots = list(shots[scene.id])
        seconds = scene.frames / float(fps)
        if (cfg.max_shot_seconds > 0 and len(scene_shots) == 1 and scene_shots[0].kind == "image"
                and seconds > cfg.max_shot_seconds):
            scene_shots = scene_shots * int(math.ceil(seconds / cfg.max_shot_seconds))
        n = max(1, min(len(scene_shots), scene.frames // max(1, min_shot)))
        points = _split_points(scene, n, fps, min_shot) if n > 1 else [scene.frame_start, scene.frame_end]
        for j in range(n):
            shot = scene_shots[j]
            if j == 0:
                lead, k_in = t_in, kind
            else:
                lead = min(Ts, (points[j + 1] - points[j]) // 2, (points[j] - points[j - 1]) // 2)
                k_in = "dissolve" if lead else "cut"
            if shot.kind == "procedural":
                motion = "static" if shot.style == "radar" else "drift"
            else:
                motion = scene.visual.motion
            entries.append(TrackEntry(
                key=f"{scene.id}#{j}", scene_id=scene.id, shot=shot, g0=points[j] - lead, g1=points[j + 1],
                t_in=lead, kind_in=k_in, motion=motion if cfg.motion.enabled else "static",
                focus=scene.visual.focus, index=counter,
            ))
            counter += 1
    return entries


# --------------------------------------------------------------------------- compositor

@dataclass
class RenderContext:
    cfg: VideoConfig
    fmt: str
    canvas: tuple[int, int]
    fps: Fraction
    plate_dir: Path
    stats: dict = field(default_factory=dict)


class Compositor:
    def __init__(self, entries: list[TrackEntry], ctx: RenderContext):
        self.entries = sorted(entries, key=lambda e: (e.g0, e.index))
        self.ctx = ctx
        self.sources: dict[str, FrameSource] = {}
        self.black = Image.new("RGB", ctx.canvas, (0, 0, 0))
        self.scrim = scrim_mask(ctx.cfg, ctx.fmt, ctx.canvas)

    def _open(self, entry: TrackEntry, first: int) -> FrameSource:
        ctx, cfg, shot = self.ctx, self.ctx.cfg, entry.shot
        W, H = ctx.canvas
        n = entry.g1 - entry.g0
        zoom = cfg.motion.zoom if cfg.motion.enabled else 0.0
        pan = cfg.motion.pan if cfg.motion.enabled else 0.0
        try:
            if shot.kind == "video":
                return VideoSource(shot.path, ctx.canvas, ctx.fps, n, first=first, start=shot.start,
                                   focus=entry.focus, push=cfg.motion.video_push if cfg.motion.enabled else 0.0,
                                   duration=shot.duration, easing=cfg.motion.easing)
            if shot.kind == "procedural":
                image = cached_plate(ctx.plate_dir, W, H, shot.style or "grid", shot.seed,
                                     cfg.background_color, cfg.accent_color)
                focus = (0.5, 0.5)
            else:
                image = load_still(shot.path)
                focus = entry.focus
            start, end, _ = plan_move(entry.motion, image.width, image.height, W, H, zoom, pan, focus, entry.index)
            return PlateSource(image, ctx.canvas, start, end, n, cfg.motion.easing)
        except (OSError, ValueError, FFmpegError) as exc:
            raise SourceError(f"cannot open {shot.path or shot.style}: {exc}") from exc

    def frames(self, g_start: int, g_end: int) -> Iterator[Image.Image]:
        relevant = [e for e in self.entries if e.g1 > g_start and e.g0 < g_end]
        try:
            for g in range(g_start, g_end):
                active = [e for e in relevant if e.g0 <= g < e.g1]
                for e in relevant:
                    if g >= e.g1 and e.key in self.sources:
                        self.sources.pop(e.key).close()
                if not active:
                    yield self.black
                    continue
                layers = []
                for e in active[-2:]:
                    try:
                        src = self.sources.get(e.key)
                        if src is None:
                            src = self.sources[e.key] = self._open(e, g - e.g0)
                        frame = src.frame(g - e.g0)
                    except SourceError as exc:
                        raise SourceError(f"{e.key}: {exc}") from exc   # key lets the engine swap the shot
                    if self.scrim is not None and e.shot.kind in PHOTOGRAPHIC:
                        frame = Image.composite(self.black, frame, self.scrim)
                    layers.append(frame)
                if len(layers) == 1:
                    yield layers[0]
                    continue
                top = active[-1]
                a = (g - top.g0 + 1) / (top.t_in + 1)
                a = a * a * (3 - 2 * a)
                if top.kind_in == "dip":
                    yield (Image.blend(layers[0], self.black, min(1.0, 2 * a)) if a < 0.5
                           else Image.blend(self.black, layers[1], min(1.0, 2 * a - 1)))
                else:
                    yield Image.blend(layers[0], layers[1], a)
        finally:
            for src in self.sources.values():
                src.close()
            self.sources.clear()


# --------------------------------------------------------------------------- segment

@dataclass
class Segment:
    index: int
    scene_id: str
    g0: int
    g1: int
    path: Path
    first: bool
    last: bool
    fingerprint: str = ""

    @property
    def frames(self) -> int:
        return self.g1 - self.g0


def segment_fingerprint(seg: Segment, entries: list[TrackEntry], ctx: RenderContext, overlay_digest: str | None,
                        lut_sha: str | None, codec: str) -> str:
    cfg = ctx.cfg
    used = [e.identity(cfg) for e in entries if e.g1 > seg.g0 and e.g0 < seg.g1]
    return sha256_json({
        "v": RENDER_VERSION, "plate": PLATE_VERSION, "fmt": ctx.fmt, "canvas": list(ctx.canvas),
        "fps": str(ctx.fps), "range": [seg.g0, seg.g1], "first": seg.first, "last": seg.last,
        "fade": [cfg.transition.fade_in if seg.first else 0, cfg.transition.fade_out if seg.last else 0],
        "entries": used, "grade": cfg.grade.__dict__, "lut": lut_sha, "overlay": overlay_digest,
        "enc": [codec, cfg.encoder.preset, cfg.encoder.crf, cfg.encoder.profile, cfg.encoder.tune,
                cfg.encoder.gop_seconds],
        "colors": [cfg.background_color, cfg.accent_color],
    })


def segment_filter(seg: Segment, ctx: RenderContext, overlay_rel: str | None, lut_name: str | None) -> str:
    cfg = ctx.cfg
    offset = float(Fraction(seg.g0) / ctx.fps)
    duration = float(Fraction(seg.frames) / ctx.fps)
    chain = [f"setpts=PTS-STARTPTS+{offset:.6f}/TB", *grade_filters(cfg, lut_name)]
    if overlay_rel:
        chain.append(f"ass={overlay_rel}:fontsdir=fonts:shaping=complex")
    chain.append("setpts=PTS-STARTPTS")
    t = cfg.transition
    if seg.first and t.fade_in > 0:
        chain.append(f"fade=t=in:st=0:d={min(t.fade_in, duration):.3f}")
    if seg.last and t.fade_out > 0:
        d = min(t.fade_out, duration)
        chain.append(f"fade=t=out:st={duration - d:.3f}:d={d:.3f}")
    chain.append("scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int")
    chain.append("format=yuv420p")
    if cfg.grade.grain > 0:
        chain.append(f"noise=c0s={int(cfg.grade.grain)}:c0f=t")
    chain += BT709_FRAMES
    return ",".join(chain)


def encode_segment(seg: Segment, frames: Iterator[Image.Image], ctx: RenderContext, work_root: Path,
                   overlay_rel: str | None, lut_name: str | None, codec: str) -> float:
    """Pipe frames into FFmpeg; returns the render speed in frames per second."""
    W, H = ctx.canvas
    vf = segment_filter(seg, ctx, overlay_rel, lut_name)
    # unique per attempt: a killed encoder's file can stay locked for a moment on Windows
    tmp = seg.path.with_name(f"{seg.path.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.part.mp4")
    seg.path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(ctx.fps), "-i", "pipe:0",
           "-vf", vf, *encoder_args(ctx.cfg, codec, W, H, ctx.fps), *COLOR_TAGS, "-an",
           "-frames:v", str(seg.frames), str(tmp.relative_to(work_root)).replace("\\", "/")]
    log.debug("[segment %s/%s] %s  (cwd=%s)", ctx.fmt, seg.scene_id, subprocess.list2cmdline(cmd), work_root)
    started = time.monotonic()
    written = 0
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err, cwd=work_root)
        try:
            for img in frames:
                if img.size != (W, H) or img.mode != "RGB":
                    img = img.convert("RGB").resize((W, H))
                proc.stdin.write(img.tobytes())
                written += 1
            proc.stdin.close()
            code = proc.wait()
        except BrokenPipeError:
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            try:
                proc.stdin.close()
            except OSError:
                pass
            remove_quietly(tmp)          # never let cleanup hide the real error
            raise
        if code != 0 or written != seg.frames:
            err.seek(0)
            text = err.read().decode("utf-8", "replace")
            remove_quietly(tmp)
            raise FFmpegError(f"segment {seg.scene_id} ({ctx.fmt}): ffmpeg exited with code {code} "
                              f"after {written}/{seg.frames} frames", cmd, text)
    replace_with_retry(tmp, seg.path)
    elapsed = max(1e-6, time.monotonic() - started)
    return seg.frames / elapsed


def copy_if_changed(src: Path, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
