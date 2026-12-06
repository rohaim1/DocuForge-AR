"""Video timeline: Phase 1's ``timestamps.json`` + the script's visual hints -> frame-exact scenes.

Every scene owns the frames ``[frame_start, frame_end)``. Scene boundaries sit on the first
audible sample of each scene's narration (``segment_start``), so the picture changes in the
silence before a sentence and is fully in when the voice starts. The total frame count comes
from the master's sample count, so the video lasts exactly as long as the audio.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from docuforge.audio.voiceover import video_rate
from docuforge.core.ffmpeg import FFmpegError, probe_json
from docuforge.core.fsutil import read_json

from .config import MOTIONS, PROCEDURAL_STYLES, TRANSITIONS

log = logging.getLogger(__name__)

CARD_TYPES = ("title", "date", "label", "location", "quote")
SUPPORTED_TIMESTAMPS = (1, 2)


class TimelineError(ValueError):
    """Inputs from Phase 1 are missing or inconsistent."""


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class CardSpec:
    type: str
    text: str
    subtitle: str = ""
    at: float | None = None        # seconds after the scene's segment start (None = automatic)
    duration: float | None = None


@dataclass
class VisualHints:
    files: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    style: str = "auto"
    motion: str = "auto"
    focus: tuple[float, float] = (0.5, 0.5)
    cards: list[CardSpec] = field(default_factory=list)
    transition: str | None = None   # transition INTO this scene
    provider: str | None = None     # force one provider (local | ai | pexels | procedural)
    start: float = 0.0              # seconds skipped at the start of video files
    prompts: list[str] = field(default_factory=list)   # English AI image prompts (visual_prompt)

    def to_dict(self) -> dict:
        return {
            "files": self.files, "queries": self.queries, "style": self.style, "motion": self.motion,
            "focus": list(self.focus), "transition": self.transition, "provider": self.provider,
            "start": self.start, "cards": [c.__dict__ for c in self.cards], "prompts": self.prompts,
        }


@dataclass
class VScene:
    id: str
    index: int
    text: str
    mood: str
    segment_start: float
    segment_end: float
    speech_start: float
    speech_end: float
    words: list[Word]
    visual: VisualHints
    frame_start: int = 0
    frame_end: int = 0

    @property
    def frames(self) -> int:
        return self.frame_end - self.frame_start


@dataclass
class VideoTimeline:
    project_dir: Path
    title: str
    subtitle: str
    fps: Fraction
    duration: float              # seconds = master samples / sample rate
    samples: int
    sample_rate: int
    total_frames: int
    frame_aligned: bool          # master length is a whole number of frames
    audio_path: Path
    scenes: list[VScene]
    video_overrides: dict = field(default_factory=dict)
    script_path: Path | None = None

    def frame_of(self, seconds: float) -> int:
        return int(round(seconds * self.fps))

    def seconds(self, frame: int) -> float:
        return float(Fraction(frame) / self.fps)

    @property
    def video_duration(self) -> float:
        return self.seconds(self.total_frames)


def _num(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def parse_visual(raw: Any, where: str) -> tuple[VisualHints, list[str]]:
    """Validate a scene's ``visual`` object. Problems are returned as warnings, never fatal:
    a bad hint must not stop a render."""
    hints = VisualHints()
    problems: list[str] = []
    if raw is None:
        return hints, problems
    if not isinstance(raw, dict):
        return hints, [f"{where}: visual must be an object (ignored)"]
    known = {"file", "files", "query", "queries", "prompt", "prompts", "style", "motion", "focus", "card",
             "cards", "transition", "provider", "start"}
    for key in sorted(set(raw) - known):
        problems.append(f"{where}: unknown visual field '{key}' (ignored)")

    files = raw.get("files", raw.get("file"))
    if isinstance(files, str):
        files = [files]
    if files is not None:
        if isinstance(files, list) and all(isinstance(f, str) and f.strip() for f in files):
            hints.files = [f.strip() for f in files]
        else:
            problems.append(f"{where}: visual.file(s) must be a path or a list of paths")

    queries = raw.get("queries", raw.get("query"))
    if isinstance(queries, str):
        queries = [queries]
    if queries is not None:
        if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
            hints.queries = [q.strip() for q in queries if q.strip()]
        else:
            problems.append(f"{where}: visual.query must be text")

    prompts, err = _prompt_list(raw.get("prompts", raw.get("prompt")), f"{where}: visual.prompt")
    hints.prompts = prompts
    if err:
        problems.append(err)

    style = str(raw.get("style", "auto")).strip().lower()
    if style not in PROCEDURAL_STYLES:
        problems.append(f"{where}: visual.style '{style}' unknown (use {', '.join(PROCEDURAL_STYLES)})")
        style = "auto"
    hints.style = style

    motion = str(raw.get("motion", "auto")).strip().lower()
    if motion not in MOTIONS:
        problems.append(f"{where}: visual.motion '{motion}' unknown (use {', '.join(MOTIONS)})")
        motion = "auto"
    hints.motion = motion

    focus = raw.get("focus")
    if focus is not None:
        if (isinstance(focus, list) and len(focus) == 2
                and all(not isinstance(v, bool) and isinstance(v, (int, float)) for v in focus)):
            hints.focus = (min(max(float(focus[0]), 0.0), 1.0), min(max(float(focus[1]), 0.0), 1.0))
        else:
            problems.append(f"{where}: visual.focus must be [x, y] between 0 and 1")

    transition = raw.get("transition")
    if transition is not None:
        if transition in TRANSITIONS:
            hints.transition = transition
        else:
            problems.append(f"{where}: visual.transition must be one of {TRANSITIONS}")

    provider = raw.get("provider")
    if provider is not None:
        hints.provider = str(provider).strip().lower()

    hints.start = max(0.0, _num(raw.get("start"), 0.0))

    cards = raw.get("cards", raw.get("card"))
    if isinstance(cards, dict):
        cards = [cards]
    if cards is not None:
        if not isinstance(cards, list):
            problems.append(f"{where}: visual.card(s) must be an object or a list")
            cards = []
        for n, card in enumerate(cards):
            spec, err = _parse_card(card, f"{where}.card[{n}]")
            if err:
                problems.append(err)
            if spec:
                hints.cards.append(spec)
    return hints, problems


def _prompt_list(value: Any, where: str) -> tuple[list[str], str | None]:
    if value is None:
        return [], None
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return [" ".join(v.split()) for v in value if v.strip()], None
    return [], f"{where} must be text or a list of texts"


def _parse_card(card: Any, where: str) -> tuple[CardSpec | None, str | None]:
    if not isinstance(card, dict) or not isinstance(card.get("text"), str) or not card["text"].strip():
        return None, f"{where}: a card needs a non-empty 'text' (ignored)"
    ctype = str(card.get("type", "label")).strip().lower()
    err = None
    if ctype not in CARD_TYPES:
        err = f"{where}: card type '{ctype}' unknown, using 'label' ({', '.join(CARD_TYPES)})"
        ctype = "label"
    at = card.get("at")
    duration = card.get("duration")
    return CardSpec(
        type=ctype,
        text=" ".join(card["text"].split()),
        subtitle=" ".join(str(card.get("subtitle") or "").split()),
        at=None if at is None else max(0.0, _num(at, 0.0)),
        duration=None if duration is None else max(0.5, _num(duration, 4.0)),
    ), err


def _script_video_section(data: dict) -> dict:
    video = data.get("video")
    if video is None and isinstance(data.get("meta"), dict):
        video = data["meta"].get("video")
    return video if isinstance(video, dict) else {}


def read_script(project_dir: Path, script_path: Path | None = None) -> tuple[dict, Path]:
    script_file = Path(script_path) if script_path else Path(project_dir) / "script.json"
    if not script_file.is_file():
        if script_path:
            raise TimelineError(f"script not found: {script_path}")
        return {}, script_file
    data = read_json(script_file)
    return ({"scenes": data} if isinstance(data, list) else data if isinstance(data, dict) else {}), script_file


def script_video_section(project_dir: Path, script_path: Path | None = None) -> dict:
    """The script's ``"video"`` config overrides (top level, or under ``meta`` in a project copy)."""
    return _script_video_section(read_script(project_dir, script_path)[0])


def _master_samples(path: Path) -> tuple[int, int]:
    info = probe_json(path, "-select_streams", "a:0", "-show_entries", "stream=duration_ts,sample_rate,duration")
    streams = info.get("streams") or []
    if not streams:
        raise TimelineError(f"{path} has no audio stream")
    sr = int(streams[0].get("sample_rate") or 0)
    samples = streams[0].get("duration_ts")
    if samples is None:
        samples = round(float(streams[0].get("duration") or 0.0) * sr)
    return int(samples), sr


def load_timeline(project_dir: Path, fps: float, script_path: Path | None = None) -> tuple[VideoTimeline, list[str]]:
    """Returns the timeline and a list of warnings (bad hints, mismatched scenes...)."""
    project_dir = Path(project_dir)
    ts_path = project_dir / "output" / "timestamps.json"
    if not ts_path.is_file():
        raise TimelineError(f"{ts_path} not found: run 'python -m docuforge audio build' for this project first")
    ts = read_json(ts_path)
    if ts.get("version") not in SUPPORTED_TIMESTAMPS:
        raise TimelineError(f"timestamps.json version {ts.get('version')} is not supported")
    audio_path = project_dir / "output" / (ts.get("audio", {}).get("file") or "master_audio.wav")
    if not audio_path.is_file():
        raise TimelineError(f"{audio_path} not found: the audio engine output is incomplete")
    try:
        samples, sr = _master_samples(audio_path)
    except FFmpegError as exc:
        raise TimelineError(f"master audio is unreadable: {exc}") from exc
    if samples <= 0 or sr <= 0:
        raise TimelineError(f"master audio {audio_path} is empty")

    warnings: list[str] = []
    script, script_file = read_script(project_dir, script_path)
    raw_by_id = {str(s.get("id")): s for s in script.get("scenes") or [] if isinstance(s, dict)}

    rate = video_rate(fps)
    exact = Fraction(samples) * rate / sr
    total_frames = math.ceil(exact)
    aligned = exact.denominator == 1
    if not aligned:
        warnings.append(f"master audio ({samples} samples) is not a whole number of frames at {float(rate):g} fps; "
                        "the audio is padded by <1 frame in the video. Re-run the audio build "
                        "(frame_align_fps) for a sample-exact match.")

    scenes: list[VScene] = []
    for i, s in enumerate(ts.get("scenes") or []):
        sid = str(s["id"])
        raw = raw_by_id.get(sid, {})
        hints, problems = parse_visual(raw.get("visual"), f"scene {sid}")
        scene_prompts, err = _prompt_list(raw.get("visual_prompt"), f"scene {sid}: visual_prompt")
        hints.prompts = scene_prompts + [p for p in hints.prompts if p not in scene_prompts]
        warnings.extend(problems + ([err] if err else []))
        words = [Word(str(w["word"]), float(w["start"]), float(w["end"])) for w in s.get("words") or []]
        scenes.append(VScene(
            id=sid, index=i, text=str(s.get("text", "")), mood=str(s.get("mood", "neutral")),
            segment_start=float(s["segment_start"]), segment_end=float(s["segment_end"]),
            speech_start=float(s.get("speech_start", s["segment_start"])),
            speech_end=float(s.get("speech_end", s["segment_end"])),
            words=words, visual=hints,
        ))
    if not scenes:
        raise TimelineError(f"{ts_path} lists no scenes")
    missing = sorted(set(raw_by_id) - {s.id for s in scenes})
    if missing:
        warnings.append(f"script scenes without audio timing (ignored): {', '.join(missing)}")

    previous = 0
    for i, scene in enumerate(scenes):
        start = 0 if i == 0 else max(previous + 1, int(round(scene.segment_start * rate)))
        scene.frame_start = start
        previous = start
    for scene, nxt in zip(scenes, scenes[1:]):
        scene.frame_end = nxt.frame_start
    scenes[-1].frame_end = total_frames
    if scenes[-1].frame_end <= scenes[-1].frame_start:
        raise TimelineError("scene boundaries exceed the master duration")

    meta = script.get("meta") if isinstance(script.get("meta"), dict) else {}
    timeline = VideoTimeline(
        project_dir=project_dir,
        title=str(ts.get("title") or script.get("title") or ""),
        subtitle=str(script.get("subtitle") or meta.get("subtitle") or ""),
        fps=rate, duration=samples / sr, samples=samples, sample_rate=sr,
        total_frames=total_frames, frame_aligned=aligned, audio_path=audio_path,
        scenes=scenes, video_overrides=_script_video_section(script),
        script_path=script_file if script_file.is_file() else None,
    )
    return timeline, warnings
