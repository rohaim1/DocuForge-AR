"""Procedural "Dark Technical Grid" backgrounds (offline, deterministic, no assets needed).

A plate is a still image larger than the canvas; the motion stage drifts the camera over it
and the overlay stage animates scan lines, radar sweeps and pulses on top. Three styles:

* ``grid``    - fine + major grid, lime crosshair nodes joined like a data network
* ``contour`` - topographic contour lines (every fifth line highlighted in lime)
* ``radar``   - polar grid (the sweep itself is animated in the overlay)

The same seed always gives the same plate, so checkpoints stay valid across runs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from docuforge.core.fsutil import replace_with_retry

log = logging.getLogger(__name__)

PLATE_SCALE = 1.2           # plate size relative to the canvas
PLATE_VERSION = 1           # bump when the drawing changes (invalidates cached plates)

MOOD_STYLES = {
    "mysterious": "contour", "sad": "contour", "calm": "contour", "inspiring": "contour",
    "dramatic": "radar", "tense": "radar", "epic": "grid",
    "informative": "grid", "neutral": "grid", "hopeful": "grid",
}


def style_for(mood: str, requested: str = "auto") -> str:
    if requested and requested != "auto":
        return requested
    return MOOD_STYLES.get((mood or "neutral").lower(), "grid")


def seed_for(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def hex_rgb(value: str) -> np.ndarray:
    v = value.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cells: int) -> np.ndarray:
    """Low-frequency noise in [0, 1]: a small random grid upscaled with bicubic filtering."""
    gh, gw = max(2, cells * h // max(h, w) + 2), max(2, cells * w // max(h, w) + 2)
    small = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray(small, "F").resize((w, h), Image.Resampling.BICUBIC)  # float: no banding
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)


def _base(rng, h, w, bg: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * (0.45 + 0.1 * rng.random()), h * (0.4 + 0.15 * rng.random())
    r = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2) / 0.75
    light = 1.25 - 0.75 * np.clip(r, 0, 1) ** 1.4                       # soft key light
    haze = 0.92 + 0.16 * _smooth_noise(rng, h, w, 7)                    # uneven atmosphere
    img = bg[None, None, :] * (light * haze)[..., None]
    return img


def _blend(img: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: float) -> None:
    a = np.clip(mask, 0.0, 1.0)[..., None] * alpha
    img *= 1.0 - a
    img += color[None, None, :] * a


def _grid_mask(h: int, w: int, step: float, width: float, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
    """Anti-aliased grid lines (1 inside a line, falling to 0 within one pixel)."""
    ys = np.arange(h, dtype=np.float32) + oy
    xs = np.arange(w, dtype=np.float32) + ox
    dy = np.abs(((ys + step / 2) % step) - step / 2)
    dx = np.abs(((xs + step / 2) % step) - step / 2)
    ly = np.clip(width / 2 + 0.5 - dy, 0, 1)
    lx = np.clip(width / 2 + 0.5 - dx, 0, 1)
    return np.maximum(ly[:, None], lx[None, :])


def _grid_layers(img, rng, h, w, unit, grid_color, accent, strength=1.0):
    step = unit * 2.0
    ox, oy = rng.random() * step, rng.random() * step
    _blend(img, _grid_mask(h, w, step, max(1.0, unit / 22), ox, oy), grid_color, 0.16 * strength)
    _blend(img, _grid_mask(h, w, step * 5, max(1.6, unit / 12), ox, oy), grid_color, 0.32 * strength)
    return step, ox, oy


def _draw_overlay(h: int, w: int, draw_fn) -> np.ndarray:
    layer = Image.new("L", (w, h), 0)
    draw_fn(ImageDraw.Draw(layer))
    return np.asarray(layer, dtype=np.float32) / 255.0


def _network(img, rng, h, w, step, ox, oy, unit, accent):
    """Lime crosshair nodes on major intersections, joined by thin dotted links."""
    major = step * 5
    xs = [x for x in np.arange(-ox % major, w, major)]
    ys = [y for y in np.arange(-oy % major, h, major)]
    cand = [(x, y) for x in xs for y in ys if 0.06 * w < x < 0.94 * w and 0.08 * h < y < 0.92 * h]
    rng.shuffle(cand)
    nodes = cand[: max(5, len(cand) // 3)]
    arm, dot = unit * 0.55, max(2.0, unit * 0.09)

    def draw(d: ImageDraw.ImageDraw) -> None:
        lw = max(1, round(unit / 16))
        for (x0, y0), (x1, y1) in zip(nodes, nodes[1:]):
            if rng.random() < 0.75:
                n = int(max(abs(x1 - x0), abs(y1 - y0)) / (unit * 0.35))
                for k in range(0, n, 2):
                    a, b = k / max(n, 1), (k + 1) / max(n, 1)
                    d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                            (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=110, width=lw)
        for x, y in nodes:
            d.line([(x - arm, y), (x + arm, y)], fill=255, width=lw + 1)
            d.line([(x, y - arm), (x, y + arm)], fill=255, width=lw + 1)
            d.ellipse([x - dot, y - dot, x + dot, y + dot], outline=255, width=lw)
        for _ in range(2):  # framing brackets around a region of interest
            x, y = rng.uniform(0.15, 0.6) * w, rng.uniform(0.15, 0.55) * h
            bw, bh, c = rng.uniform(0.18, 0.3) * w, rng.uniform(0.18, 0.3) * h, unit * 0.8
            for sx, sy in ((x, y), (x + bw, y), (x, y + bh), (x + bw, y + bh)):
                dx = c if sx == x else -c
                dy = c if sy == y else -c
                d.line([(sx, sy), (sx + dx, sy)], fill=170, width=lw + 1)
                d.line([(sx, sy), (sx, sy + dy)], fill=170, width=lw + 1)

    mask = _draw_overlay(h, w, draw)
    glow = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(unit * 0.25)), dtype=np.float32) / 255.0
    _blend(img, glow, accent, 0.35)
    _blend(img, mask, accent, 0.8)


def _contours(img, rng, h, w, unit, line_color, accent):
    field = _smooth_noise(rng, h, w, 5) * 0.65 + _smooth_noise(rng, h, w, 11) * 0.35
    levels = 18.0
    v = field * levels
    gy, gx = np.gradient(v)
    grad = np.sqrt(gx * gx + gy * gy) + 1e-4
    dist = np.abs(v - np.round(v)) / grad                 # distance to the nearest contour, in px
    width = max(1.0, unit / 20)
    lines = np.clip(width / 2 + 0.6 - dist, 0, 1)
    major = (np.round(v).astype(np.int32) % 5 == 0)
    _blend(img, lines * ~major, line_color, 0.30)
    _blend(img, lines * major, accent, 0.55)


def _radar(img, rng, h, w, unit, line_color, accent):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring = min(w, h) * 0.074
    width = max(1.2, unit / 18)
    d = np.abs(((r + ring / 2) % ring) - ring / 2)
    rings = np.clip(width / 2 + 0.5 - d, 0, 1) * (r < ring * 6.2)
    _blend(img, rings, line_color, 0.30)
    ang = np.degrees(np.arctan2(yy - cy, xx - cx))
    spoke = np.abs(((ang + 15) % 30) - 15) * np.pi / 180 * r     # px distance to the nearest spoke
    spokes = np.clip(width / 2 + 0.5 - spoke, 0, 1) * (r < ring * 6.2) * (r > ring * 0.5)
    _blend(img, spokes, line_color, 0.18)
    edge = np.clip(width + 0.5 - np.abs(r - ring * 6.0), 0, 1)
    _blend(img, edge, accent, 0.45)


def render_plate(width: int, height: int, style: str, seed: int, background: str, accent: str) -> Image.Image:
    """A ``PLATE_SCALE``-times-larger-than-canvas background still for one scene."""
    w, h = int(round(width * PLATE_SCALE)) // 2 * 2, int(round(height * PLATE_SCALE)) // 2 * 2
    rng = np.random.default_rng(seed)
    unit = min(w, h) / 27.0                      # ~ 48 px cells at 1080p
    bg, acc = hex_rgb(background), hex_rgb(accent)
    line = np.clip(bg * 2.2 + 18, 0, 255)       # lighter teal for grid lines
    img = _base(rng, h, w, bg)
    if style == "contour":
        _grid_layers(img, rng, h, w, unit, line, acc, strength=0.45)
        _contours(img, rng, h, w, unit, line, acc)
    elif style == "radar":
        _grid_layers(img, rng, h, w, unit, line, acc, strength=0.6)
        _radar(img, rng, h, w, unit, line, acc)
    else:
        step, ox, oy = _grid_layers(img, rng, h, w, unit, line, acc)
        _network(img, rng, h, w, step, ox, oy, unit, acc)
    grain = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)   # break up gradient banding
    img += grain[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


_PLATE_LOCK = threading.Lock()


def cached_plate(cache_dir: Path, width: int, height: int, style: str, seed: int,
                 background: str, accent: str) -> Image.Image:
    """Render a plate once and reuse it from ``cache_dir``. Thread-safe: neighbouring scene
    segments rendered in parallel open the same plate (a transition belongs to the previous
    segment), so creation is serialised and written under a process-unique temp name."""
    name = f"plate_v{PLATE_VERSION}_{style}_{seed}_{width}x{height}_{background.strip('#')}_{accent.strip('#')}.png"
    path = Path(cache_dir) / name
    with _PLATE_LOCK:
        if path.is_file():
            try:
                with Image.open(path) as im:
                    return im.convert("RGB")
            except OSError:
                log.warning("cached plate %s is unreadable; regenerating", path.name)
        plate = render_plate(width, height, style, seed, background, accent)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.part.png")
        plate.save(tmp, compress_level=1)
        replace_with_retry(tmp, path)
    return plate
