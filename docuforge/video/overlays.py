"""Advanced SubStation (.ass) overlays rendered by FFmpeg's libass filter.

One subtitle document per output format holds every graphic layer, in programme time:

* captions - phrases cut from the word timings in ``timestamps.json`` (optionally with the
  spoken word highlighted, or one word at a time);
* cards    - opening title, chapter titles, dates, labels/locations, quotes;
* HUD      - viewfinder corners, scene counter, progress line, and over procedural
  backgrounds a scan line, pulses and a radar sweep.

Arabic is shaped by HarfBuzz and ordered by FriBidi inside libass (``shaping=complex``).
Styles use ``Encoding -1`` (libass: detect the paragraph direction from the text) and every
Arabic line starts with U+200F RIGHT-TO-LEFT MARK, so punctuation and numbers sit on the
correct side. Colours in ASS are ``&HAABBGGRR`` (alpha 00 = opaque).
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .config import VideoConfig
from .timeline import CardSpec, VideoTimeline, VScene, Word

RLM = "‏"
ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
TRAILING_PUNCT = ".،,:؛;…-–—"
BREAK_AFTER = ("،", ",", "؛", ";", ":", ".", "؟", "?", "!")


def ass_color(hex_color: str, alpha: int = 0) -> str:
    v = hex_color.lstrip("#")
    r, g, b = v[0:2], v[2:4], v[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def inline_color(hex_color: str) -> str:
    v = hex_color.lstrip("#")
    return f"&H{v[4:6]}{v[2:4]}{v[0:2]}&".upper()


def ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def escape(text: str) -> str:
    """Text is literal in ASS except override braces and backslash sequences."""
    text = " ".join(str(text).split())
    return text.replace("\\", "∖").replace("{", "(").replace("}", ")")


def rect(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"m {x0:.1f} {y0:.1f} l {x1:.1f} {y0:.1f} {x1:.1f} {y1:.1f} {x0:.1f} {y1:.1f}"


def circle(r: float, cx: float = 0.0, cy: float = 0.0) -> str:
    k = 0.5523 * r
    return (f"m {cx:.1f} {cy - r:.1f} b {cx + k:.1f} {cy - r:.1f} {cx + r:.1f} {cy - k:.1f} {cx + r:.1f} {cy:.1f} "
            f"b {cx + r:.1f} {cy + k:.1f} {cx + k:.1f} {cy + r:.1f} {cx:.1f} {cy + r:.1f} "
            f"b {cx - k:.1f} {cy + r:.1f} {cx - r:.1f} {cy + k:.1f} {cx - r:.1f} {cy:.1f} "
            f"b {cx - r:.1f} {cy - k:.1f} {cx - k:.1f} {cy - r:.1f} {cx:.1f} {cy - r:.1f}")


@dataclass
class Event:
    layer: int
    start: float
    end: float
    style: str
    text: str

    def line(self) -> str:
        return f"Dialogue: {self.layer},{ass_time(self.start)},{ass_time(self.end)},{self.style},,0,0,0,,{self.text}"


@dataclass
class Caption:
    start: float
    end: float
    words: list[Word]
    lines: list[list[int]]          # word indices per line


# --------------------------------------------------------------------------- captions

def _clean(word: str) -> str:
    return escape(word)


def chunk_words(words: list[Word], line_chars: int, max_lines: int, max_duration: float,
                pause_break: float = 0.55) -> list[list[Word]]:
    """Group words into caption phrases: natural breaks at punctuation and pauses, never
    longer than ``max_lines`` lines or ``max_duration`` seconds."""
    limit = line_chars * max_lines
    chunks: list[list[Word]] = []
    current: list[Word] = []
    length = 0
    for i, word in enumerate(words):
        w_len = len(word.text) + (1 if current else 0)
        too_long = current and (length + w_len > limit or word.end - current[0].start > max_duration)
        paused = current and word.start - current[-1].end >= pause_break
        if too_long or paused:
            chunks.append(current)
            current, length = [], 0
            w_len = len(word.text)
        current.append(word)
        length += w_len
        is_last = i + 1 == len(words)
        if not is_last and word.text.endswith(BREAK_AFTER) and length >= 0.45 * limit:
            chunks.append(current)
            current, length = [], 0
    if current:
        chunks.append(current)
    # avoid a lonely last word: borrow from the previous phrase when it fits
    if len(chunks) >= 2 and len(chunks[-1]) == 1 and len(chunks[-2]) > 2:
        prev = chunks[-2]
        if not prev[-1].text.endswith(BREAK_AFTER):
            chunks[-1].insert(0, prev.pop())
    return chunks


def split_lines(words: list[Word], line_chars: int, max_lines: int) -> list[list[int]]:
    """Balanced line breaks (word indices), preferring breaks after punctuation."""
    total = sum(len(w.text) for w in words) + len(words) - 1
    if total <= line_chars or len(words) == 1 or max_lines == 1:
        return [list(range(len(words)))]
    best, best_score = None, None
    for cut in range(1, len(words)):
        a = sum(len(w.text) for w in words[:cut]) + cut - 1
        b = total - a - 1
        score = max(a, b) - (3 if words[cut - 1].text.endswith(BREAK_AFTER) else 0)
        if a > line_chars * 1.25 or b > line_chars * 1.25:
            score += 100
        if best_score is None or score < best_score:
            best, best_score = cut, score
    return [list(range(best)), list(range(best, len(words)))]


def build_captions(scenes: list[VScene], line_chars: int, max_lines: int, max_duration: float,
                   min_duration: float, programme_end: float) -> list[Caption]:
    captions: list[Caption] = []
    for scene in scenes:
        if not scene.words:
            continue
        chunks = chunk_words(scene.words, line_chars, max_lines, max_duration)
        for chunk in chunks:
            start = max(0.0, chunk[0].start - 0.08)
            end = chunk[-1].end + 0.30
            captions.append(Caption(start, end, chunk, split_lines(chunk, line_chars, max_lines)))
    for cap, nxt in zip(captions, captions[1:]):
        if nxt.start - cap.end < 0.35:          # short gap: hold the phrase until the next one
            cap.end = nxt.start
        cap.end = min(max(cap.end, cap.start + min_duration), nxt.start)
    if captions:
        captions[-1].end = min(max(captions[-1].end, captions[-1].start + min_duration), programme_end)
    return [c for c in captions if c.end - c.start >= 0.05]


def caption_text(cap: Caption, highlight: int | None, hl_color: str, base_color: str) -> str:
    lines = []
    last_line = len(cap.lines) - 1
    for n, idxs in enumerate(cap.lines):
        parts = []
        for k in idxs:
            word = _clean(cap.words[k].text)
            if n == last_line and k == idxs[-1]:
                word = word.rstrip(TRAILING_PUNCT) or word
            if k == highlight:
                word = f"{{\\c{inline_color(hl_color)}}}{word}{{\\c{inline_color(base_color)}}}"
            parts.append(word)
        lines.append(RLM + " ".join(parts))
    return "\\N".join(lines)


def write_srt(captions: list[Caption], path: Path) -> None:
    blocks = []
    for n, cap in enumerate(captions, 1):
        text = "\n".join(" ".join(cap.words[k].text for k in idxs) for idxs in cap.lines)
        text = text.rstrip(TRAILING_PUNCT + " ") or text
        blocks.append(f"{n}\n{srt_time(cap.start)} --> {srt_time(cap.end)}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")


# --------------------------------------------------------------------------- document

class OverlayBuilder:
    def __init__(self, timeline: VideoTimeline, cfg: VideoConfig, fmt: str, procedural: dict[str, str],
                 labels: list[tuple[float, float, str]] | None = None):
        """``procedural`` maps scene id -> procedural style for scenes drawn procedurally;
        ``labels`` are ``(start_s, end_s, text)`` source notes (see :func:`shot_labels`)."""
        self.tl, self.cfg, self.fmt = timeline, cfg, fmt
        self.labels = labels or []
        self.W, self.H = cfg.size(fmt)
        self.u = min(self.W, self.H) / 1080.0
        self.vertical = fmt == "vertical"
        self.procedural = procedural
        self.events: list[Event] = []
        self.captions: list[Caption] = []
        self.accent = cfg.accent_color
        self.bg = cfg.background_color

    # ------------------------------------------------------------------ helpers
    def add(self, layer: int, start: float, end: float, style: str, text: str) -> None:
        end = min(end, self.tl.duration)
        if end - start >= 0.04:
            self.events.append(Event(layer, max(0.0, start), end, style, text))

    def _styles(self) -> list[str]:
        c, cards, u, H = self.cfg.captions, self.cfg.cards, self.u, self.H
        size = (c.vertical_size if self.vertical else c.size) * H
        white = "#FFFFFF"
        border, outline, shadow = (3, 0.6 * u * 10, 0) if c.box else (1, c.outline * u, c.shadow * u)
        margin_h = int(self.W * (0.07 if self.vertical else 0.08))
        margin_v = int(H * (c.vertical_margin if self.vertical else c.margin))
        box_or_outline = ass_color(c.outline_color, 0x30 if c.box else 0x10)

        def style(name, font, fs, primary, outline_c, back, bold, bord, shad, align=5, ml=0, mr=0, mv=0, bs=1):
            return (f"Style: {name},{font},{fs:.0f},{primary},{primary},{outline_c},{back},"
                    f"{-1 if bold else 0},0,0,0,100,100,0,0,{bs},{bord:.1f},{shad:.1f},{align},{ml},{mr},{mv},-1")

        dark = ass_color("#000000", 0x70)
        title_size = 0.075 * min(self.W, self.H) * (0.85 if self.vertical else 1.0)
        return [
            style("Caption", c.font, size, ass_color(c.color), box_or_outline,
                  ass_color("#000000", round(255 * (1 - c.shadow_alpha))),
                  c.bold, outline, shadow, 2, margin_h, margin_h, margin_v, border),
            style("Title", cards.font, title_size, ass_color(white), dark, dark, True, 0, 2.5 * u,
                  ml=margin_h, mr=margin_h),
            style("Subtitle", cards.font, title_size * 0.45, ass_color(self.accent), dark, dark, False, 0, 1.5 * u,
                  ml=margin_h, mr=margin_h),
            style("CardBig", cards.font, 0.082 * min(self.W, self.H), ass_color(self.accent), dark, dark, True,
                  0, 2 * u),
            style("CardText", cards.font, 0.044 * min(self.W, self.H), ass_color(white), dark, dark, True, 0, 2 * u),
            style("CardSub", c.font, 0.034 * min(self.W, self.H), ass_color(white, 0x30), dark, dark, False,
                  0, 1.5 * u),
            style("Quote", c.font, 0.052 * min(self.W, self.H), ass_color(white), dark, dark, True, 0, 2 * u,
                  ml=margin_h, mr=margin_h),
            style("Hud", cards.font, 0.034 * min(self.W, self.H), ass_color(white, 0x50), dark, dark, True, 0, 0),
            style("Label", c.font, 0.022 * min(self.W, self.H), ass_color(white, 0x40), dark,
                  ass_color("#000000", 0x60), False, 0.8 * u, 1.2 * u),
            style("Shape", "Arial", 20, ass_color(self.accent), ass_color(self.accent), dark, False, 0, 0),
        ]

    def header(self) -> str:
        return "\n".join([
            "[Script Info]",
            "; Generated by DocuForge-AR (docuforge.video.overlays)",
            "ScriptType: v4.00+",
            f"PlayResX: {self.W}",
            f"PlayResY: {self.H}",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            "YCbCr Matrix: None",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            *self._styles(),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ])

    def document(self) -> str:
        events = sorted(self.events, key=lambda e: (e.start, e.layer))
        return self.header() + "\n" + "\n".join(e.line() for e in events) + "\n"

    def digest(self, start: float, end: float) -> str:
        """Fingerprint of everything visible in [start, end): header + overlapping events."""
        h = hashlib.sha256(self.header().encode("utf-8"))
        for e in sorted(self.events, key=lambda e: (e.start, e.layer, e.text)):
            if e.end > start and e.start < end:
                h.update(e.line().encode("utf-8"))
        return h.hexdigest()

    # ------------------------------------------------------------------ build
    def build(self) -> "OverlayBuilder":
        if self.cfg.hud.enabled:
            self._hud()
        if self.cfg.cards.enabled:
            self._cards()
        if self.cfg.captions.enabled and self.cfg.captions.mode != "off":
            self._captions()
        self._labels()
        return self

    def _labels(self) -> None:
        """Source notes ("AI-generated image · pollinations.ai") in the bottom-left corner,
        mirroring the scene counter; shown whether or not the HUD is on."""
        W, H, u = self.W, self.H, self.u
        m = 0.035 * min(W, H) + 2 * max(2.0, 2.6 * u) + 0.010 * min(W, H)
        for start, end, text in self.labels:
            self.add(3, start, end, "Label", f"{{\\an1\\pos({m:.0f},{H - m:.0f})\\fad(500,400)}}{RLM}{escape(text)}")

    def _hud(self) -> None:
        hud, u, W, H, D = self.cfg.hud, self.u, self.W, self.H, self.tl.duration
        th = max(2.0, 2.6 * u)
        mx, my = 0.035 * min(W, H), 0.035 * min(W, H)
        arm = 0.05 * min(W, H)
        acc = inline_color(self.accent)
        if hud.corners:
            shapes = []
            for x, y, sx, sy in ((mx, my, 1, 1), (W - mx, my, -1, 1), (mx, H - my, 1, -1), (W - mx, H - my, -1, -1)):
                shapes.append(rect(min(x, x + sx * arm), min(y, y + sy * th), max(x, x + sx * arm), max(y, y + sy * th)))
                shapes.append(rect(min(x, x + sx * th), min(y, y + sy * arm), max(x, x + sx * th), max(y, y + sy * arm)))
            self.add(1, 0.0, D, "Shape",
                     f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{acc}\\1a&H60&\\fad(1200,1800)\\p1}}{' '.join(shapes)}")
        if hud.progress:
            bar = rect(0, 0, W, th)          # anchored right: grows right-to-left like Arabic text
            self.add(1, 0.0, D, "Shape",
                     f"{{\\an9\\pos({W},{H - th:.1f})\\bord0\\shad0\\1c{acc}\\1a&H70&\\fscx0"
                     f"\\t(0,{int(D * 1000)},\\fscx100)\\fad(1200,1800)\\p1}}{bar}")
        if hud.scene_counter and len(self.tl.scenes) > 1:
            total = f"{len(self.tl.scenes):02d}".translate(ARABIC_DIGITS)
            for scene in self.tl.scenes:
                n = f"{scene.index + 1:02d}".translate(ARABIC_DIGITS)
                x, y = mx + th * 2 + 0.010 * min(W, H), my + th * 2 + 0.004 * min(W, H)
                self.add(2, scene.segment_start + 0.25, scene.segment_end - 0.1, "Hud",
                         f"{{\\an7\\pos({x:.0f},{y:.0f})\\fad(400,300)}}{RLM}{{\\c{acc}\\1a&H10&}}{n}"
                         f"{{\\c&HFFFFFF&\\1a&H60&}} / {total}")
        if hud.animate_procedural:
            for scene in self.tl.scenes:
                style = self.procedural.get(scene.id)
                if style:
                    self._procedural_fx(scene, style)

    def _procedural_fx(self, scene: VScene, style: str) -> None:
        u, W, H = self.u, self.W, self.H
        acc = inline_color(self.accent)
        start, end = scene.segment_start - 0.4, scene.segment_end
        dur_ms = int((end - start) * 1000)
        rng = random.Random(f"{scene.id}:{style}:{self.fmt}")
        th = max(1.5, 2.0 * u)
        # scan line drifting down the frame with a soft glow
        y0, y1 = 0.10 * H, 0.90 * H
        self.add(1, start, end, "Shape",
                 f"{{\\an7\\move(0,{y0:.0f},0,{y1:.0f},0,{dur_ms})\\bord0\\shad0\\1c{acc}\\1a&HB0&"
                 f"\\fad(600,600)\\p1}}{rect(0, 0, W, th)}")
        self.add(1, start, end, "Shape",
                 f"{{\\an7\\move(0,{y0 - 14 * u:.0f},0,{y1 - 14 * u:.0f},0,{dur_ms})\\bord0\\shad0\\blur{10 * u:.0f}"
                 f"\\1c{acc}\\1a&HF0&\\fad(600,600)\\p1}}{rect(0, 0, W, 30 * u)}")
        if style == "radar":
            cx, cy = W / 2, H / 2
            radius = 0.457 * min(W, H)
            period = 4.0
            turns = (end - start) / period
            for k in range(6):          # sweep with a fading tail (6 wedges)
                a0, a1 = -math.radians(9 * (k + 1)), -math.radians(9 * k)
                pts = " ".join(f"{cx + radius * math.cos(a0 + (a1 - a0) * t / 8):.1f} "
                               f"{cy + radius * math.sin(a0 + (a1 - a0) * t / 8):.1f}" for t in range(9))
                alpha = 0xC8 + k * 0x06
                self.add(1, start, end, "Shape",
                         f"{{\\an7\\pos(0,0)\\org({cx:.0f},{cy:.0f})\\bord0\\shad0\\1c{acc}\\1a&H{alpha:02X}&"
                         f"\\frz0\\t(0,{dur_ms},\\frz{-360 * turns:.1f})\\fad(700,500)\\p1}}m {cx:.1f} {cy:.1f} l {pts}")
            for _ in range(4):          # blips
                ang, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0.25, 0.9) * radius
                self._pulses(cx + rr * math.cos(ang), cy + rr * math.sin(ang), start, end, rng, 7 * u)
        else:
            for _ in range(3):
                x, y = rng.uniform(0.15, 0.85) * W, rng.uniform(0.18, 0.62) * H
                self._pulses(x, y, start, end, rng, 9 * u)

    def _pulses(self, x: float, y: float, start: float, end: float, rng: random.Random, dot: float) -> None:
        acc = inline_color(self.accent)
        period = rng.uniform(2.2, 3.2)
        t = start + rng.uniform(0.3, period)
        ring = 34 * self.u
        self.add(2, start + 0.3, end, "Shape",
                 f"{{\\an5\\pos({x:.0f},{y:.0f})\\bord0\\shad0\\1c{acc}\\1a&H30&\\fad(500,400)\\p1}}{circle(dot / 2)}")
        while t + 1.6 < end:
            self.add(2, t, t + 1.6, "Shape",
                     f"{{\\an5\\pos({x:.0f},{y:.0f})\\1a&HFF&\\3c{acc}\\3a&H20&\\bord{max(1.5, 2 * self.u):.1f}"
                     f"\\shad0\\fscx15\\fscy15\\t(0,1600,0.7,\\fscx100\\fscy100\\3a&HFF&)\\p1}}{circle(ring)}")
            t += period

    # ------------------------------------------------------------------ cards
    def _cards(self) -> None:
        tl, cards = self.tl, self.cfg.cards
        if cards.opening_title and tl.title:
            first = tl.scenes[0]
            end = min(max(first.speech_start + 3.0, 4.5), first.segment_end - 0.4)
            self._title_card(0.35, end, tl.title, tl.subtitle)
        for scene in tl.scenes:
            slot = 0
            for card in scene.visual.cards:
                offset = card.at if card.at is not None else 0.35 + 0.5 * slot
                start = scene.segment_start + offset
                end = min(start + (card.duration or cards.duration), scene.segment_end - 0.25)
                if end - start < 1.0:
                    continue
                if card.type in ("title", "quote"):
                    (self._title_card if card.type == "title" else self._quote_card)(start, end, card.text, card.subtitle)
                else:
                    self._side_card(start, end, card, slot)
                    slot += 1

    def _band(self, start: float, end: float, height: float) -> None:
        y = self.H / 2 - height / 2
        self.add(3, start, end, "Shape",
                 f"{{\\an7\\pos(0,0)\\bord0\\shad0\\blur{12 * self.u:.0f}\\1c{inline_color(self.bg)}\\1a&H50&"
                 f"\\fad(600,600)\\p1}}{rect(-20, y, self.W + 20, y + height)}")

    def _title_card(self, start: float, end: float, text: str, subtitle: str = "") -> None:
        W, H, u = self.W, self.H, self.u
        acc = inline_color(self.accent)
        size = 0.075 * min(W, H) * (0.85 if self.vertical else 1.0)
        band = size * (3.4 if subtitle else 2.6)
        self._band(start, end, band)
        cy = H / 2 - (size * 0.45 if subtitle else size * 0.1)
        self.add(4, start, end, "Title",
                 f"{{\\an2\\pos({W / 2:.0f},{cy:.0f})\\fad(700,600)\\blur0.6"
                 f"\\fscx104\\fscy104\\t(0,1400,0.5,\\fscx100\\fscy100)}}{RLM}{escape(text)}")
        line_w = min(W * 0.32, size * 6)
        self.add(4, start + 0.25, end, "Shape",
                 f"{{\\an8\\pos({W / 2:.0f},{cy + size * 0.28:.0f})\\bord0\\shad0\\1c{acc}\\fscx0"
                 f"\\t(0,900,0.6,\\fscx100)\\fad(300,600)\\p1}}{rect(0, 0, line_w, max(2.5, 3.5 * u))}")
        if subtitle:
            self.add(4, start + 0.45, end, "Subtitle",
                     f"{{\\an8\\pos({W / 2:.0f},{cy + size * 0.55:.0f})\\fad(600,600)}}{RLM}{escape(subtitle)}")

    def _quote_card(self, start: float, end: float, text: str, subtitle: str = "") -> None:
        W, H = self.W, self.H
        size = 0.052 * min(W, H)
        self._band(start, end, size * 4.2)
        self.add(4, start, end, "Quote",
                 f"{{\\an5\\pos({W / 2:.0f},{H / 2 - (size * 0.4 if subtitle else 0):.0f})\\fad(700,600)}}"
                 f"{RLM}«{escape(text)}»")
        if subtitle:
            self.add(4, start + 0.4, end, "Subtitle",
                     f"{{\\an8\\pos({W / 2:.0f},{H / 2 + size * 0.75:.0f})\\fad(600,600)}}{RLM}— {escape(subtitle)}")

    def _side_card(self, start: float, end: float, card: CardSpec, slot: int) -> None:
        """Date / label / location card, anchored top-right (the start of an Arabic line)."""
        W, H, u = self.W, self.H, self.u
        acc = inline_color(self.accent)
        m = min(W, H)
        xr = W - 0.035 * m - 0.03 * m
        big = card.type == "date"
        main_size = (0.082 if big else 0.044) * m
        sub_size = 0.030 * m
        block = main_size * 1.25 + (sub_size * 1.4 if card.subtitle else 0)
        y = 0.035 * m + 0.08 * m + slot * (block + 0.04 * m)
        if self.vertical:
            y += 0.06 * H
        bar_w = max(3.0, 5 * u)
        self.add(5, start, end, "Shape",
                 f"{{\\an9\\pos({xr:.0f},{y:.0f})\\bord0\\shad0\\1c{acc}\\fscy0\\t(0,500,0.6,\\fscy100)"
                 f"\\fad(200,500)\\p1}}{rect(0, 0, bar_w, block)}")
        tx = xr - bar_w - 0.022 * m
        slide = 40 * u
        text = escape(card.text)
        if card.type == "date":
            text = text.translate(ARABIC_DIGITS)
        prefix = "◆ " if card.type == "location" else ""
        self.add(5, start + 0.1, end, "CardBig" if big else "CardText",
                 f"{{\\an9\\move({tx + slide:.0f},{y:.0f},{tx:.0f},{y:.0f},0,600)\\fad(450,500)}}{RLM}{prefix}{text}")
        if card.subtitle:
            self.add(5, start + 0.4, end, "CardSub",
                     f"{{\\an9\\move({tx + slide:.0f},{y + main_size * 1.22:.0f},{tx:.0f},{y + main_size * 1.22:.0f},0,600)"
                     f"\\fad(450,500)}}{RLM}{escape(card.subtitle)}")

    # ------------------------------------------------------------------ captions
    def _captions(self) -> None:
        c = self.cfg.captions
        line_chars = c.vertical_line_chars if self.vertical else c.line_chars
        if c.mode == "word":
            self._word_captions()
            return
        self.captions = build_captions(self.tl.scenes, line_chars, c.max_lines, c.max_duration,
                                       c.min_duration, self.tl.duration)
        for cap in self.captions:
            if not c.highlight:
                self.add(10, cap.start, cap.end, "Caption",
                         f"{{\\fad(150,150)}}{caption_text(cap, None, c.highlight_color, c.color)}")
                continue
            n = len(cap.words)
            for k, word in enumerate(cap.words):
                s = cap.start if k == 0 else word.start
                e = cap.end if k + 1 == n else cap.words[k + 1].start
                if e - s < 0.02:
                    continue
                fade = "\\fad(150,0)" if k == 0 else ("\\fad(0,150)" if k + 1 == n else "")
                tag = f"{{{fade}}}" if fade else ""
                self.add(10, s, e, "Caption", tag + caption_text(cap, k, c.highlight_color, c.color))

    def _word_captions(self) -> None:
        c = self.cfg.captions
        words = [w for s in self.tl.scenes for w in s.words]
        acc = inline_color(c.highlight_color)
        for k, w in enumerate(words):
            nxt = words[k + 1].start if k + 1 < len(words) else self.tl.duration
            end = min(max(w.end + 0.15, w.start + 0.25), nxt)
            text = _clean(w.text).rstrip(TRAILING_PUNCT) or _clean(w.text)
            self.add(10, w.start, end, "Caption",
                     f"{{\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)\\c{acc}}}{RLM}{text}")
        self.captions = build_captions(self.tl.scenes, c.line_chars, c.max_lines, c.max_duration,
                                       c.min_duration, self.tl.duration)


def shot_labels(entries, timeline: VideoTimeline, cfg: VideoConfig) -> list[tuple[float, float, str]]:
    """When each AI-generated still is on screen, as ``(start_s, end_s, text)`` spans: from the
    middle of its incoming transition to the middle of the outgoing one, consecutive AI shots
    merged into one span."""
    text = (cfg.providers.ai.label or "").strip()
    if not text:
        return []
    spans: list[list] = []
    for i, entry in enumerate(entries):
        credit = entry.shot.credit or {}
        if credit.get("kind") != "ai-image":
            continue
        label = f"{text} · {credit['source']}" if credit.get("source") else text
        start = entry.g0 + entry.t_in / 2
        nxt = entries[i + 1] if i + 1 < len(entries) else None
        end = entry.g1 - (nxt.t_in / 2 if nxt is not None and nxt.g0 < entry.g1 else 0)
        if spans and spans[-1][2] == label and start - spans[-1][1] <= 1:
            spans[-1][1] = end
        else:
            spans.append([start, end, label])
    fps = float(timeline.fps)
    return [(s / fps, e / fps, label) for s, e, label in spans]


def strip_rlm(text: str) -> str:
    return re.sub("[‎‏]", "", text)
