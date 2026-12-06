"""Scene script model: the JSON contract between the writer and the audio engine.

Accepted input is either a list of scenes or an object::

    {
      "title": "...",
      "audio": { ...optional AudioConfig overrides... },
      "scenes": [
        {"id": "s01", "text": "...", "mood": "mysterious", "pause_after": 1.2,
         "sfx": ["whoosh", {"name": "impact", "at": "end", "offset": 0.2, "gain_db": -6}],
         "visual": {"query": "ancient library", "card": {"type": "date", "text": "٢٨٨ ق.م"}}}
      ]
    }

``sfx`` may be null, a name, an object, or a list of names/objects. ``at`` is one of
``start`` (speech start), ``end`` (speech end), ``pause_mid`` (middle of the pause) or a number
of seconds relative to the scene's speech start. ``duck`` (true/false) overrides whether the
effect is lowered under narration. ``visual_prompt`` (a string or a list of strings, English)
describes the picture to generate for the scene.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from docuforge.core.fsutil import read_json

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SFX_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
SFX_ANCHORS = ("start", "end", "pause_mid")
REQUIRED_FIELDS = ("id", "text", "mood", "pause_after", "sfx")


class ScriptError(ValueError):
    """The script JSON is malformed; the message lists every problem found."""


@dataclass(frozen=True)
class SfxCue:
    name: str
    at: str | float | None = None      # None -> asset default
    offset: float | None = None        # seconds, None -> asset default
    gain_db: float | None = None       # None -> asset default
    duck: bool | None = None           # lowered under narration? None -> asset default

    def to_dict(self) -> dict:
        data = asdict(self)
        if data["duck"] is None:
            del data["duck"]
        return data


@dataclass(frozen=True)
class Scene:
    id: str
    text: str
    mood: str
    pause_after: float
    sfx: tuple[SfxCue, ...] = ()
    # Hints for the visual engine (image/video/query/motion/cards). The audio engine only
    # carries them through to the project's script.json; docuforge.video validates them.
    visual: dict | None = field(default=None, compare=False, hash=False)
    # English description of the scene's picture for AI image generation (string or list).
    visual_prompt: str | list | None = field(default=None, compare=False, hash=False)

    def to_dict(self) -> dict:
        out = {
            "id": self.id, "text": self.text, "mood": self.mood,
            "pause_after": self.pause_after, "sfx": [c.to_dict() for c in self.sfx],
        }
        if self.visual_prompt:
            out["visual_prompt"] = self.visual_prompt
        if self.visual:
            out["visual"] = self.visual
        return out


@dataclass
class Script:
    scenes: list[Scene]
    title: str = ""
    audio_overrides: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "title": self.title, "audio": self.audio_overrides, "meta": self.meta,
            "scenes": [s.to_dict() for s in self.scenes],
        }


def load_script(path: str | Path, max_pause: float = 30.0) -> Script:
    path = Path(path)
    try:
        data = read_json(path)
    except FileNotFoundError as exc:
        raise ScriptError(f"Script not found: {path}") from exc
    except ValueError as exc:  # json.JSONDecodeError
        raise ScriptError(f"Script is not valid JSON ({path}): {exc}") from exc
    return parse_script(data, max_pause=max_pause)


def parse_script(data: Any, max_pause: float = 30.0) -> Script:
    if isinstance(data, list):
        data = {"scenes": data}
    if not isinstance(data, dict):
        raise ScriptError("Script must be a JSON object with 'scenes' or a list of scenes")
    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ScriptError("Script needs a non-empty 'scenes' list")

    errors: list[str] = []
    scenes: list[Scene] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_scenes):
        where = f"scenes[{index}]"
        if not isinstance(raw, dict):
            errors.append(f"{where}: must be an object")
            continue
        missing = [k for k in REQUIRED_FIELDS if k not in raw]
        if missing:
            errors.append(f"{where}: missing field(s) {', '.join(missing)}")
            continue

        scene_id = str(raw["id"]).strip()
        if not _ID_RE.match(scene_id):
            errors.append(f"{where}: id '{scene_id}' must be 1-64 chars of A-Z a-z 0-9 _ -")
        elif scene_id in seen:
            errors.append(f"{where}: duplicate id '{scene_id}'")
        seen.add(scene_id)

        text = raw["text"]
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{where}: text must be a non-empty string")
            text = ""
        text = " ".join(str(text).split())

        mood = raw["mood"]
        if not isinstance(mood, str) or not mood.strip():
            errors.append(f"{where}: mood must be a non-empty string")
            mood = "neutral"

        pause = raw["pause_after"]
        if isinstance(pause, bool) or not isinstance(pause, (int, float)):
            errors.append(f"{where}: pause_after must be a number of seconds")
            pause = 0.0
        elif not 0.0 <= float(pause) <= max_pause:
            errors.append(f"{where}: pause_after must be between 0 and {max_pause} seconds")

        try:
            sfx = _parse_sfx(raw["sfx"])
        except ScriptError as exc:
            errors.append(f"{where}: {exc}")
            sfx = ()

        visual = raw.get("visual")
        if visual is not None and not isinstance(visual, dict):
            errors.append(f"{where}: visual must be an object")
            visual = None

        prompt = raw.get("visual_prompt")
        if prompt is not None and not (
                (isinstance(prompt, str) and prompt.strip())
                or (isinstance(prompt, list) and prompt and all(isinstance(x, str) and x.strip() for x in prompt))):
            errors.append(f"{where}: visual_prompt must be a non-empty string or a list of strings")
            prompt = None

        scenes.append(Scene(scene_id, text, mood.strip().lower(), float(pause), sfx, visual or None, prompt or None))

    if errors:
        raise ScriptError("Invalid script:\n  - " + "\n  - ".join(errors))

    audio = data.get("audio") or {}
    if not isinstance(audio, dict):
        raise ScriptError("'audio' must be an object of config overrides")
    meta = {k: v for k, v in data.items() if k not in ("scenes", "audio", "title")}
    return Script(scenes=scenes, title=str(data.get("title") or ""), audio_overrides=audio, meta=meta)


def _parse_sfx(value: Any) -> tuple[SfxCue, ...]:
    if value is None or value == "" or value == []:
        return ()
    items = value if isinstance(value, list) else [value]
    cues = []
    for item in items:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ScriptError("each sfx must be a name or an object with 'name'")
        name = item["name"].strip()
        if not _SFX_NAME_RE.match(name):
            raise ScriptError(f"invalid sfx name '{name}'")
        unknown = set(item) - {"name", "at", "offset", "gain_db", "duck"}
        if unknown:
            raise ScriptError(f"sfx '{name}': unknown field(s) {', '.join(sorted(unknown))}")
        at = item.get("at")
        if at is not None:
            if isinstance(at, str):
                if at not in SFX_ANCHORS:
                    raise ScriptError(f"sfx '{name}': 'at' must be one of {SFX_ANCHORS} or seconds")
            elif isinstance(at, bool) or not isinstance(at, (int, float)):
                raise ScriptError(f"sfx '{name}': 'at' must be one of {SFX_ANCHORS} or seconds")
            else:
                at = float(at)
        cues.append(SfxCue(
            name=name,
            at=at,
            offset=_opt_number(item.get("offset"), name, "offset"),
            gain_db=_opt_number(item.get("gain_db"), name, "gain_db"),
            duck=_opt_bool(item.get("duck"), name, "duck"),
        ))
    return tuple(cues)


def _opt_bool(value: Any, name: str, key: str) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    raise ScriptError(f"sfx '{name}': '{key}' must be true or false")


def _opt_number(value: Any, name: str, key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScriptError(f"sfx '{name}': '{key}' must be a number")
    return float(value)
