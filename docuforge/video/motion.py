"""Frame sources: Ken Burns camera moves on stills, conformed video clips, procedural plates.

Ken Burns is computed with sub-pixel precision: each frame is an affine resample (Pillow,
bilinear) of a work image prepared once per shot at exactly the resolution the closest
zoom needs. FFmpeg's ``zoompan`` rounds the crop window to whole pixels, which makes slow
pans visibly judder; resampling with float coordinates keeps even a 4 px/s drift smooth.
The frames are then piped into FFmpeg for grading, overlays and H.264 encoding.
"""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from docuforge.core.ffmpeg import FFmpegError, ffmpeg_bin, probe_json

log = logging.getLogger(__name__)

RESAMPLE = Image.Resampling.BILINEAR


class SourceError(RuntimeError):
    """A visual could not be decoded while rendering (the engine swaps in a fallback)."""


@dataclass(frozen=True)
class Camera:
    cx: float   # window centre, in pixels of the cover-fitted image
    cy: float
    z: float    # 1.0 = the window is exactly the canvas cover size


def ease(p: float, kind: str) -> float:
    p = min(max(p, 0.0), 1.0)
    smooth = p * p * (3.0 - 2.0 * p)
    if kind == "linear":
        return p
    if kind == "ease_in_out":
        return 0.5 - 0.5 * math.cos(math.pi * p)
    return 0.6 * p + 0.4 * smooth   # gentle: keeps moving through dissolves, softly settles


def auto_motion(index: int, cover_w: float, cover_h: float, W: int, H: int) -> str:
    """Deterministic variety: pans across very wide/tall images, else alternate zooms and pans."""
    if cover_w > W * 1.35:
        return "pan_left" if index % 2 == 0 else "pan_right"
    if cover_h > H * 1.35:
        return "pan_down" if index % 2 == 0 else "pan_up"
    return ("zoom_in", "pan_left", "zoom_out", "pan_right")[index % 4]


def plan_move(motion: str, iw: int, ih: int, W: int, H: int, zoom: float, pan: float,
              focus: tuple[float, float], index: int = 0) -> tuple[Camera, Camera, str]:
    """Start and end cameras for a shot, kept inside the image at every frame."""
    s = max(W / iw, H / ih)
    cw, ch = iw * s, ih * s
    if motion == "auto":
        motion = auto_motion(index, cw, ch, W, H)
    fx, fy = focus[0] * cw, focus[1] * ch

    def clamp(cx: float, cy: float, z: float) -> Camera:
        hw, hh = W / (2 * z), H / (2 * z)
        return Camera(min(max(cx, hw), cw - hw), min(max(cy, hh), ch - hh), z)

    z_hi = 1.0 + zoom
    if motion == "zoom_in":
        return clamp(fx, fy, 1.0), clamp(fx, fy, z_hi), motion
    if motion == "zoom_out":
        return clamp(fx, fy, z_hi), clamp(fx, fy, 1.0), motion
    if motion == "static":
        return clamp(fx, fy, 1.02), clamp(fx, fy, 1.02 + zoom * 0.15), motion
    if motion == "drift":   # procedural plates: slow diagonal float with a touch of zoom
        d = pan * 0.5
        z0, z1 = 1.0 + zoom * 0.25, 1.0 + zoom * 0.6
        sign = 1 if index % 2 == 0 else -1
        return (clamp(fx - sign * d * W / 2, fy - d * H / 3, z0),
                clamp(fx + sign * d * W / 2, fy + d * H / 3, z1), motion)

    z0, z1 = 1.0 + zoom * 0.45, 1.0 + zoom * 0.7   # pans: zoomed in a little, slowly pushing
    horizontal = motion in ("pan_left", "pan_right")
    size, window = (cw, W / z1) if horizontal else (ch, H / z1)
    room = max(0.0, size - window)
    base = pan * size
    travel = min(room, base + 0.3 * max(0.0, room - base))
    direction = 1 if motion in ("pan_right", "pan_down") else -1
    if horizontal:
        start = clamp(fx - direction * travel / 2, fy, z0)
        end = clamp(start.cx + direction * travel, fy, z1)
        start = clamp(end.cx - direction * travel, fy, z0)       # re-anchor after clamping the end
    else:
        start = clamp(fx, fy - direction * travel / 2, z0)
        end = clamp(fx, start.cy + direction * travel, z1)
        start = clamp(fx, end.cy - direction * travel, z0)
    return start, end, motion


def load_still(path: Path, background: tuple[int, int, int] = (6, 44, 41)) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            canvas = Image.new("RGBA", im.size, background + (255,))
            canvas.alpha_composite(im)
            return canvas.convert("RGB")
        return im.convert("RGB")


class FrameSource:
    def frame(self, k: int) -> Image.Image:  # k is non-decreasing for a given source
        raise NotImplementedError

    def close(self) -> None:
        pass


class PlateSource(FrameSource):
    """Ken Burns over a still image: ``n_frames`` frames from ``start`` to ``end`` camera."""

    def __init__(self, image: Image.Image, canvas: tuple[int, int], start: Camera, end: Camera,
                 n_frames: int, easing: str = "gentle"):
        W, H = canvas
        self.W, self.H = W, H
        self.start, self.end, self.n, self.easing = start, end, max(1, n_frames), easing
        iw, ih = image.size
        cover = max(W / iw, H / ih)
        self.k = max(start.z, end.z)                       # work pixels per cover pixel
        size = (max(W, round(iw * cover * self.k)), max(H, round(ih * cover * self.k)))
        self.work = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0) \
            if size != image.size else image.copy()
        enlarge = size[0] / iw
        if enlarge > 1.3:          # small sources (e.g. 1024 px AI images): restore some edge crispness
            self.work = self.work.filter(ImageFilter.UnsharpMask(radius=0.7 * enlarge, percent=45, threshold=3))
        self.sx = size[0] / (iw * cover)                   # actual scale (after rounding)
        self.sy = size[1] / (ih * cover)

    def camera(self, k: int) -> Camera:
        p = ease(k / (self.n - 1) if self.n > 1 else 0.0, self.easing)
        a, b = self.start, self.end
        z = math.exp(math.log(a.z) + (math.log(b.z) - math.log(a.z)) * p)   # perceptually even zoom
        return Camera(a.cx + (b.cx - a.cx) * p, a.cy + (b.cy - a.cy) * p, z)

    def frame(self, k: int) -> Image.Image:
        cam = self.camera(k)
        ww, wh = self.W / cam.z * self.sx, self.H / cam.z * self.sy
        x0, y0 = cam.cx * self.sx - ww / 2, cam.cy * self.sy - wh / 2
        return self.work.transform((self.W, self.H), Image.Transform.AFFINE,
                                   (ww / self.W, 0.0, x0, 0.0, wh / self.H, y0), resample=RESAMPLE)


class VideoSource(FrameSource):
    """A clip scaled/cropped to cover the canvas at the programme frame rate.

    Clips shorter than the shot loop; ``push`` adds a slow push-in so footage matches the
    stills' camera language. Frames are streamed from an FFmpeg decoder (rgb24 pipe)."""

    def __init__(self, path: Path, canvas: tuple[int, int], fps: Fraction, n_frames: int,
                 first: int = 0, start: float = 0.0, focus: tuple[float, float] = (0.5, 0.5),
                 push: float = 0.0, duration: float | None = None, easing: str = "gentle"):
        self.path, self.W, self.H = Path(path), canvas[0], canvas[1]
        self.n, self.next_index, self.push, self.easing = max(1, n_frames), 0, push, easing
        dw = self.W if push <= 0 else int(math.ceil(self.W * (1 + push) / 2) * 2)
        dh = self.H if push <= 0 else int(math.ceil(self.H * (1 + push) / 2) * 2)
        self.dw, self.dh = dw, dh
        self.frame_bytes = dw * dh * 3
        needed = n_frames / float(fps) + start          # n_frames = the whole shot; first = resume point
        loop = duration is not None and duration < needed + 0.1
        matrix = _input_matrix(self.path)
        vf = (f"fps={fps},scale={dw}:{dh}:force_original_aspect_ratio=increase:flags=bicubic"
              f"{matrix},crop={dw}:{dh}:(iw-ow)*{focus[0]:.4f}:(ih-oh)*{focus[1]:.4f},setsar=1,format=rgb24")
        cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error"]
        if loop:
            cmd += ["-stream_loop", "-1"]
        if start > 0:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += ["-i", str(self.path), "-an", "-sn", "-dn", "-vf", vf,
                "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        log.debug("[decode] %s", subprocess.list2cmdline(cmd))
        self._stderr = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=self._stderr, bufsize=self.frame_bytes)
        except OSError as exc:
            self._stderr.close()
            raise SourceError(f"cannot start ffmpeg to decode {self.path.name}: {exc}") from exc
        self.last: Image.Image | None = None
        self.decoded = 0
        for _ in range(first):          # continue a shot that started in the previous segment
            self._read()
        self.offset = first

    def _read(self) -> Image.Image | None:
        data = self.proc.stdout.read(self.frame_bytes) if self.proc.stdout else b""
        if len(data) < self.frame_bytes:
            return None
        self.decoded += 1
        self.last = Image.frombuffer("RGB", (self.dw, self.dh), data, "raw", "RGB", 0, 1)
        return self.last

    def _stderr_text(self) -> str:
        try:
            self._stderr.seek(0)
            return self._stderr.read().decode("utf-8", "replace")[-2000:]
        except (OSError, ValueError):
            return ""

    def frame(self, k: int) -> Image.Image:
        local = k - self.offset
        while self.next_index <= local:
            img = self._read()
            self.next_index += 1
            if img is None:
                if self.last is None:
                    self.close()
                    raise SourceError(f"{self.path.name} produced no frames: {self._stderr_text().strip()}")
                log.debug("%s ended early; holding the last frame", self.path.name)
                break
        if self.last is None:
            raise SourceError(f"{self.path.name}: no frame decoded")
        if self.push <= 0:
            return self.last
        p = ease(k / (self.n - 1) if self.n > 1 else 0.0, self.easing)
        z = 1.0 + self.push * p          # the window shrinks from the whole decoded frame to 1:1
        ww, wh = self.dw / z, self.dh / z
        x0, y0 = (self.dw - ww) / 2, (self.dh - wh) / 2
        return self.last.transform((self.W, self.H), Image.Transform.AFFINE,
                                   (ww / self.W, 0.0, x0, 0.0, wh / self.H, y0), resample=RESAMPLE)

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if proc.stdout:
                proc.stdout.close()
        try:
            self._stderr.close()
        except (OSError, AttributeError):
            pass


def _input_matrix(path: Path) -> str:
    """Untagged HD footage is BT.709; swscale would otherwise assume BT.601 and shift colours."""
    try:
        info = probe_json(path, "-select_streams", "v:0", "-show_entries", "stream=color_space,height")
        stream = (info.get("streams") or [{}])[0]
    except FFmpegError:
        return ""
    space = str(stream.get("color_space") or "unknown")
    if space in ("unknown", "reserved", "") and int(stream.get("height") or 0) >= 720:
        return ":in_color_matrix=bt709"
    return ""
