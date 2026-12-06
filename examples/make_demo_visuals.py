"""Generate the demo's "local" visuals (no internet, no third-party media).

    python examples/make_demo_visuals.py            # writes examples/visuals/s02.jpg and s03.mp4

* ``s02.jpg`` - an antique-style map of the harbour of Alexandria (still: Ken Burns in the video)
* ``s03.mp4`` - rising embers over a fire glow (clip: conformed, looped and pushed in)

They stand in for the photos and footage you would normally drop into ``assets/visuals/``
or a ``--visuals`` folder, named after the scene id. Everything is drawn procedurally with
numpy/Pillow and encoded with FFmpeg, so the files carry no third-party rights.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "visuals"
FONT = ROOT.parent / "assets" / "fonts" / "NotoKufiArabic-Bold.ttf"


def smooth_noise(rng, h, w, cells):
    small = rng.random((max(2, cells * h // max(h, w) + 2), max(2, cells * w // max(h, w) + 2))).astype(np.float32)
    return np.asarray(Image.fromarray(small, "F").resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32)


# ----------------------------------------------------------------------------- map still

def antique_map(path: Path, w: int = 2400, h: int = 1500, seed: int = 288) -> None:
    rng = np.random.default_rng(seed)
    paper = np.array([226, 205, 165], np.float32)
    mottling = (smooth_noise(rng, h, w, 9) * 0.6 + smooth_noise(rng, h, w, 40) * 0.4 - 0.5) * 26
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    edge = np.clip(np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)) - 0.55, 0, 1) ** 1.6 * 120
    img = paper[None, None, :] + mottling[..., None] - edge[..., None] * np.array([0.55, 0.75, 1.0], np.float32)

    # coastline: sea to the north (top), land to the south
    xs = np.linspace(0, w, 160)
    coast = h * 0.50 + 70 * np.sin(xs / w * 5.3 + 0.6) + 28 * np.sin(xs / w * 17 + 2.0) \
        + np.convolve(rng.normal(0, 14, 160), np.ones(5) / 5, "same")
    coast_y = np.interp(np.arange(w), xs, coast)
    sea = yy < coast_y[None, :]
    img[sea] = img[sea] * np.array([0.86, 0.90, 0.92], np.float32) + np.array([0, 4, 10], np.float32)

    layer = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(layer, "RGBA")
    ink = (70, 45, 25)
    # wave hatching parallel to the coast, fading out to sea
    for k in range(1, 9):
        pts = [(x, coast_y[min(w - 1, int(x))] - k * 15) for x in range(0, w, 8)]
        draw.line(pts, fill=ink + (int(120 - k * 12),), width=2)
    draw.line([(x, coast_y[min(w - 1, int(x))]) for x in range(0, w, 4)], fill=ink + (255,), width=5)

    # Pharos island and the Heptastadion causeway
    ix, iy = w * 0.47, float(coast_y[int(w * 0.47)]) - 190
    island = [(ix - 210 + 420 * t, iy + 26 * math.sin(t * math.pi * 3) - 30 * math.sin(t * math.pi)) for t in np.linspace(0, 1, 40)]
    island += [(ix + 210 - 420 * t, iy + 32 + 14 * math.sin(t * math.pi * 2)) for t in np.linspace(0, 1, 40)]
    draw.polygon(island, fill=(214, 190, 148, 255), outline=ink + (255,), width=4)
    draw.line([(ix - 15, iy + 30), (ix - 25, coast_y[int(ix)])], fill=ink + (255,), width=9)
    draw.line([(ix + 15, iy + 30), (ix + 25, coast_y[int(ix)])], fill=ink + (255,), width=9)
    lx, ly = ix + 150, iy - 10           # the lighthouse
    draw.polygon([(lx - 16, ly + 20), (lx + 16, ly + 20), (lx + 9, ly - 70), (lx - 9, ly - 70)], fill=ink + (255,))
    draw.ellipse([lx - 22, ly - 105, lx + 22, ly - 61], outline=(160, 70, 20, 255), width=5)

    # Lake Mareotis to the south
    lake = [(w * 0.30 + 560 * math.cos(a) * (1 + 0.12 * math.sin(3 * a)), h * 0.83 + 120 * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 90)]
    draw.polygon(lake, fill=(196, 196, 178, 255), outline=ink + (255,), width=4)

    # city grid (the Hippodamian plan) and the library marker
    cx0, cx1 = w * 0.36, w * 0.62
    for k in range(9):
        x = cx0 + (cx1 - cx0) * k / 8
        draw.line([(x, coast_y[int(x)] + 40), (x, h * 0.70)], fill=ink + (90,), width=2)
    for k in range(5):
        y = h * 0.56 + k * 40
        draw.line([(cx0, y), (cx1, y)], fill=ink + (90,), width=2)
    bx, by = w * 0.53, h * 0.62
    draw.ellipse([bx - 26, by - 26, bx + 26, by + 26], outline=(150, 40, 20, 255), width=6)
    draw.ellipse([bx - 8, by - 8, bx + 8, by + 8], fill=(150, 40, 20, 255))

    # ships in the harbours
    for sx, sy, s in ((w * 0.36, coast_y[int(w * 0.36)] - 70, 1.0), (w * 0.57, coast_y[int(w * 0.57)] - 95, 0.8),
                      (w * 0.22, coast_y[int(w * 0.22)] - 160, 0.9), (w * 0.70, coast_y[int(w * 0.70)] - 230, 1.1)):
        draw.polygon([(sx - 40 * s, sy), (sx + 40 * s, sy), (sx + 26 * s, sy + 16 * s), (sx - 26 * s, sy + 16 * s)],
                     fill=ink + (230,))
        draw.line([(sx, sy), (sx, sy - 70 * s)], fill=ink + (230,), width=3)
        draw.polygon([(sx + 3, sy - 66 * s), (sx + 34 * s, sy - 30 * s), (sx + 3, sy - 14 * s)], fill=(236, 222, 190, 230),
                     outline=ink + (230,))

    # graticule, frame and compass rose
    for k in range(1, 6):
        draw.line([(w * k / 6, 60), (w * k / 6, h - 60)], fill=ink + (45,), width=2)
    for k in range(1, 4):
        draw.line([(60, h * k / 4), (w - 60, h * k / 4)], fill=ink + (45,), width=2)
    draw.rectangle([40, 40, w - 40, h - 40], outline=ink + (255,), width=6)
    draw.rectangle([58, 58, w - 58, h - 58], outline=ink + (200,), width=2)
    for x in range(58, w - 58, 60):
        draw.rectangle([x, 40, x + 30, 58], fill=ink + (200,))
    rx, ry, rr = w - 300, 280, 150
    for a in range(16):
        ang = a * math.pi / 8
        r = rr if a % 4 == 0 else (rr * 0.62 if a % 2 == 0 else rr * 0.4)
        left, right = ang - 0.13, ang + 0.13
        draw.polygon([(rx, ry), (rx + r * math.sin(left) * 0.25, ry - r * math.cos(left) * 0.25),
                      (rx + r * math.sin(ang), ry - r * math.cos(ang)),
                      (rx + r * math.sin(right) * 0.25, ry - r * math.cos(right) * 0.25)],
                     fill=ink + (220 if a % 2 == 0 else 150,))
    draw.ellipse([rx - rr * 0.2, ry - rr * 0.2, rx + rr * 0.2, ry + rr * 0.2], outline=ink + (255,), width=3)

    if features.check("raqm") and FONT.is_file():
        def label(text, x, y, size, alpha=230):
            font = ImageFont.truetype(str(FONT), size)
            draw.text((x, y), text, font=font, fill=ink + (alpha,), anchor="mm", direction="rtl",
                      features=["liga", "calt"], language="ar")
        label("البحر المتوسط", w * 0.30, h * 0.18, 92, 200)
        label("الإسكندرية", w * 0.49, h * 0.74, 78)
        label("فاروس", ix - 60, iy - 70, 54)
        label("بحيرة مريوط", w * 0.30, h * 0.83, 58, 210)
        label("المكتبة", bx + 120, by - 50, 46)
        label("ش", rx, ry - rr - 40, 44)
    else:
        print("Pillow has no raqm layout engine: map labels skipped", file=sys.stderr)

    # stains and ageing
    out = np.asarray(layer, dtype=np.float32)
    stains = np.clip(smooth_noise(rng, h, w, 6) - 0.72, 0, 1) * 90
    out -= stains[..., None] * np.array([0.5, 0.7, 1.0], np.float32)
    out += rng.normal(0, 5, (h, w, 1)).astype(np.float32)
    final = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(0.7))
    final.save(path, quality=88, optimize=True, progressive=True)


# ----------------------------------------------------------------------------- embers clip

def embers_clip(path: Path, w: int = 960, h: int = 540, seconds: float = 11.0, fps: int = 30, seed: int = 48) -> None:
    rng = np.random.default_rng(seed)
    n = 900
    pos = np.column_stack([rng.uniform(0, w, n), rng.uniform(0, h, n)]).astype(np.float32)
    vel = np.column_stack([rng.normal(0, 0.4, n), -rng.uniform(0.6, 2.6, n)]).astype(np.float32)
    life = rng.uniform(0, 1, n).astype(np.float32)
    size = rng.choice([1, 1, 1, 2, 2, 3], n)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base_glow = np.exp(-((yy - h * 1.05) / (h * 0.42)) ** 2)
    frames = int(seconds * fps)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "pipe:0",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    flicker = smooth_noise(rng, 1, frames, max(8, frames // 12))[0]
    for f in range(frames):
        t = f / fps
        img = np.zeros((h, w, 3), np.float32)
        glow = base_glow * (0.75 + 0.5 * flicker[f]) * (0.85 + 0.15 * np.sin(xx / w * 9 + t * 1.7))
        img += glow[..., None] * np.array([150, 52, 12], np.float32)
        swirl = np.sin(pos[:, 1] / 60 + t * 1.3) * 0.6
        pos += vel + np.column_stack([swirl, np.zeros(n, np.float32)])
        life -= 0.004
        dead = (life <= 0) | (pos[:, 1] < -10)
        k = int(dead.sum())
        if k:
            pos[dead] = np.column_stack([rng.uniform(0, w, k), rng.uniform(h * 0.85, h + 20, k)])
            life[dead] = rng.uniform(0.6, 1.0, k)
        heat = np.clip(life, 0, 1)
        color = np.column_stack([255 * np.ones(n), 120 + 120 * heat, 30 + 140 * heat ** 3]).astype(np.float32)
        bright = (0.35 + 0.65 * heat)[:, None] * color
        dots = np.zeros((h, w, 3), np.float32)
        for s in (1, 2, 3):
            sel = size == s
            px, py = pos[sel, 0].astype(int), pos[sel, 1].astype(int)
            for dx in range(s):
                for dy in range(s):
                    ok = (px + dx >= 0) & (px + dx < w) & (py + dy >= 0) & (py + dy < h)
                    np.add.at(dots, (py[ok] + dy, px[ok] + dx), bright[sel][ok])
        halo = Image.fromarray(np.clip(dots, 0, 255).astype(np.uint8)).resize((w // 4, h // 4), Image.Resampling.BILINEAR)
        halo = halo.filter(ImageFilter.GaussianBlur(3)).resize((w, h), Image.Resampling.BILINEAR)
        img += dots + np.asarray(halo, np.float32) * 2.2
        proc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding the embers clip")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    antique_map(OUT / "s02.jpg")
    embers_clip(OUT / "s03.mp4")
    for p in sorted(OUT.iterdir()):
        print(f"{p}  {p.stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
