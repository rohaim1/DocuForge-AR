"""Visual engine configuration.

Defaults give a 1920x1080 / 30 fps H.264 + AAC documentary with a unified grade, Ken Burns
motion, cross-dissolves, Arabic captions, cards and a light HUD. Override with a JSON file
(``--config``), the ``"video"`` section of the script, or CLI flags. Unknown keys are
rejected so typos surface immediately.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docuforge.core.fsutil import read_json

log = logging.getLogger(__name__)

FORMATS = ("landscape", "vertical")
TRANSITIONS = ("dissolve", "dip", "cut")
MOTIONS = ("auto", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "static")
EASINGS = ("linear", "gentle", "ease_in_out")
CAPTION_MODES = ("phrase", "word", "off")
PROCEDURAL_STYLES = ("auto", "grid", "radar", "contour")


@dataclass
class TransitionConfig:
    kind: str = "dissolve"        # between scenes: dissolve | dip (through black) | cut
    duration: float = 0.8         # seconds; ends exactly when the next scene's narration starts
    shot_duration: float = 0.6    # dissolve between shots inside one scene
    fade_in: float = 1.0          # programme fade from black
    fade_out: float = 2.0         # programme fade to black (matches the music fade-out)


@dataclass
class MotionConfig:
    enabled: bool = True
    zoom: float = 0.12            # Ken Burns zoom travel (0.12 = 12 %)
    pan: float = 0.10             # pan travel as a fraction of the frame
    easing: str = "gentle"        # linear | gentle | ease_in_out
    video_push: float = 0.04      # slow push-in applied to video clips (0 = off)


@dataclass
class GradeConfig:
    preset: str = "documentary"   # documentary | warm_archive | cold_mystery | neutral | none
    lut: str | None = None        # optional .cube file applied after the preset
    vignette: float = 0.35        # 0 = off, 1 = strong
    grain: int = 3                # 0 = off; film-grain strength (ffmpeg noise)


@dataclass
class CaptionConfig:
    enabled: bool = True
    mode: str = "phrase"          # phrase (lines synced to words) | word (one word at a time) | off
    highlight: bool = True        # colour the word being spoken
    font: str = "Noto Sans Arabic"
    bold: bool = True
    size: float = 0.050           # font size as a fraction of the canvas height (landscape)
    vertical_size: float = 0.036
    line_chars: int = 42          # soft limit per line (landscape)
    vertical_line_chars: int = 22
    max_lines: int = 2
    max_duration: float = 6.0     # a caption is split before it stays on screen longer than this
    min_duration: float = 0.8
    margin: float = 0.075         # distance from the bottom edge (fraction of height)
    vertical_margin: float = 0.25
    color: str = "#FFFFFF"
    highlight_color: str = "#C9E94D"
    outline_color: str = "#062C29"
    outline: float = 3.0          # px at 1080p
    box: bool = False             # opaque box behind the text instead of an outline
    scrim: float = 0.45           # soft dark gradient under captions on photos/footage (0 = off)
    export_srt: bool = True       # also write captions.srt / captions.ass next to the video


@dataclass
class CardConfig:
    enabled: bool = True
    font: str = "Noto Kufi Arabic"
    opening_title: bool = True    # show the script title over the opening
    duration: float = 4.5


@dataclass
class HudConfig:
    enabled: bool = True
    corners: bool = True          # viewfinder corner brackets
    scene_counter: bool = True
    progress: bool = True         # thin programme progress line
    animate_procedural: bool = True  # scan line, radar sweep, pulses over procedural backgrounds


@dataclass
class EncoderConfig:
    codec: str = "libx264"        # libopenh264 is tried automatically if libx264 is missing
    preset: str = "medium"
    crf: int = 18
    profile: str = "high"
    tune: str | None = None
    gop_seconds: float = 2.0
    audio_bitrate: str = "192k"
    threads: int = 0              # 0 = ffmpeg decides


@dataclass
class PreviewConfig:
    enabled: bool = True
    height: int = 540             # long side scales to keep the aspect ratio
    crf: int = 30
    preset: str = "slow"
    audio_bitrate: str = "96k"


@dataclass
class PexelsConfig:
    enabled: bool = True          # only used when PEXELS_API_KEY is set
    media: str = "auto"           # auto (video, then photo) | video | photo
    per_page: int = 10
    max_shots: int = 2            # B-roll shots per scene
    min_video_seconds: float = 4.0
    timeout: float = 30.0
    retries: int = 2


@dataclass
class ProviderConfig:
    order: list = field(default_factory=lambda: ["local", "pexels", "procedural"])
    visuals_dirs: list = field(default_factory=list)   # extra folders searched for <scene_id>.*
    pexels: PexelsConfig = field(default_factory=PexelsConfig)


@dataclass
class VideoConfig:
    fps: float = 30.0
    formats: list = field(default_factory=lambda: ["landscape"])
    landscape_size: list = field(default_factory=lambda: [1920, 1080])
    vertical_size: list = field(default_factory=lambda: [1080, 1920])
    background_color: str = "#062C29"   # "Dark Technical Grid"
    accent_color: str = "#C9E94D"       # gold/lime accents
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    grade: GradeConfig = field(default_factory=GradeConfig)
    captions: CaptionConfig = field(default_factory=CaptionConfig)
    cards: CardConfig = field(default_factory=CardConfig)
    hud: HudConfig = field(default_factory=HudConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    providers: ProviderConfig = field(default_factory=ProviderConfig)
    workers: int = 2                    # scenes rendered in parallel
    max_shot_seconds: float = 0.0       # >0: split long single-image scenes into several moves

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def size(self, fmt: str) -> tuple[int, int]:
        w, h = self.landscape_size if fmt == "landscape" else self.vertical_size
        return int(w), int(h)


def _merge_into(instance: Any, overrides: dict, path: str = "") -> Any:
    known = {f.name: f for f in dataclasses.fields(instance)}
    for key, value in overrides.items():
        if key not in known:
            raise ValueError(f"Unknown video config key: {path}{key}")
        current = getattr(instance, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge_into(current, value, f"{path}{key}.")
        else:
            setattr(instance, key, value)
    return instance


def build_video_config(*overrides: dict | None) -> VideoConfig:
    """Defaults, then each override dict in order (later wins)."""
    cfg = VideoConfig()
    for override in overrides:
        if override:
            _merge_into(cfg, override)
    validate(cfg)
    return cfg


def load_video_config_file(path: str | Path | None) -> dict:
    if not path:
        return {}
    data = read_json(Path(path))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")
    return data.get("video", data) if isinstance(data.get("video"), dict) else data


def _hex(value: str, name: str) -> None:
    v = str(value).lstrip("#")
    if len(v) != 6 or any(c not in "0123456789abcdefABCDEF" for c in v):
        raise ValueError(f"{name} must be a #RRGGBB colour, got {value!r}")


def validate(cfg: VideoConfig) -> None:
    if not 10.0 <= float(cfg.fps) <= 120.0:
        raise ValueError("fps must be between 10 and 120")
    if isinstance(cfg.formats, str):
        cfg.formats = [f.strip() for f in cfg.formats.split(",") if f.strip()]
    bad = [f for f in cfg.formats if f not in FORMATS]
    if bad or not cfg.formats:
        raise ValueError(f"formats must be a non-empty subset of {FORMATS}, got {cfg.formats}")
    for name in ("landscape_size", "vertical_size"):
        size = getattr(cfg, name)
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(int(v) < 64 or int(v) % 2 for v in size)):
            raise ValueError(f"{name} must be [width, height] with even values >= 64")
    for name in ("background_color", "accent_color"):
        _hex(getattr(cfg, name), name)
    c = cfg.captions
    for name in ("color", "highlight_color", "outline_color"):
        _hex(getattr(c, name), f"captions.{name}")
    if cfg.transition.kind not in TRANSITIONS:
        raise ValueError(f"transition.kind must be one of {TRANSITIONS}")
    for name in ("duration", "shot_duration", "fade_in", "fade_out"):
        if not 0.0 <= float(getattr(cfg.transition, name)) <= 5.0:
            raise ValueError(f"transition.{name} must be between 0 and 5 seconds")
    if cfg.motion.easing not in EASINGS:
        raise ValueError(f"motion.easing must be one of {EASINGS}")
    if not 0.0 <= cfg.motion.zoom <= 0.6 or not 0.0 <= cfg.motion.pan <= 0.5:
        raise ValueError("motion.zoom must be 0-0.6 and motion.pan 0-0.5")
    if not 0.0 <= cfg.motion.video_push <= 0.3:
        raise ValueError("motion.video_push must be 0-0.3")
    if c.mode not in CAPTION_MODES:
        raise ValueError(f"captions.mode must be one of {CAPTION_MODES}")
    if c.max_lines < 1 or c.line_chars < 8 or c.vertical_line_chars < 6:
        raise ValueError("captions: max_lines >= 1, line_chars >= 8, vertical_line_chars >= 6")
    if not 0.0 <= float(c.scrim) <= 0.9:
        raise ValueError("captions.scrim must be between 0 and 0.9")
    if not 0.0 <= cfg.grade.vignette <= 1.0 or not 0 <= int(cfg.grade.grain) <= 30:
        raise ValueError("grade.vignette must be 0-1 and grade.grain 0-30")
    if not 0 <= int(cfg.encoder.crf) <= 51 or not 0 <= int(cfg.preview.crf) <= 51:
        raise ValueError("crf must be between 0 and 51")
    if cfg.providers.pexels.media not in ("auto", "video", "photo"):
        raise ValueError("providers.pexels.media must be auto, video or photo")
    unknown = [p for p in cfg.providers.order if p not in ("local", "pexels", "procedural")]
    if unknown:
        log.debug("custom visual providers in order: %s", unknown)
    if "procedural" not in cfg.providers.order:
        cfg.providers.order = [*cfg.providers.order, "procedural"]  # the last resort is mandatory
    cfg.workers = max(1, int(cfg.workers))
