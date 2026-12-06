"""Scene-aware cinematic sound design: the engine's sound designer and music supervisor.

For every scene it decides, from the text, the English picture prompt, the mood and the
optional ``sound`` hints of the script:

* a **profile** (the scene's sound identity: space, ocean, explosion, historical, science,
  danger, forest, desert, industrial, water, cave, neutral),
* a **pacing beat** on a trailer curve (opening, build, suspense, reveal, fast, pause, climax,
  ending) with an intensity,
* a continuous **ambience** (cross-faded between places, never digital silence),
* **beds** that build tension (low drone, pulse, metallic) or emotion (pad, felt piano),
* **transitions** at chosen cuts only (whoosh / riser / reverse impact / sweep / falling, rotated
  so the same sound never repeats back to back), with **impacts** (sub drop, boom, precise hit)
  on reveals, climaxes and the opening,
* one **micro** effect when the picture has something to hear (footsteps, water, door, machine,
  fire, debris),
* the **music cue** (mystery, emotional, epic) with persistence, so the score changes only when a
  new mood lasts, and level offsets and swells for the ducking envelope.

The designer only decides *what* and *when*; it touches no audio. ``AudioEngine`` turns the plan
into mixer inputs with real files and the narration loudness. ``preview_design`` runs the same
logic on estimated timings for the web preview, before any audio exists.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field

from .assets import PLACEHOLDERS
from .config import AudioConfig, mood_preset
from .ducking import SpeechRegion
from .script import Scene

BEATS = ("opening", "build", "suspense", "reveal", "fast", "pause", "climax", "ending")
BEAT_LABELS = {"opening": "افتتاح", "build": "تمهيد وبناء", "suspense": "تشويق", "reveal": "كشف",
               "fast": "تتابع سريع", "pause": "وقفة عاطفية", "climax": "ذروة", "ending": "خاتمة"}
BEAT_INTENSITY = {"opening": 0.45, "build": 0.4, "suspense": 0.65, "reveal": 0.85, "fast": 0.7,
                  "pause": 0.25, "climax": 1.0, "ending": 0.35}
CATEGORY_LABELS = {"transition": "انتقال", "impact": "ضربة", "tension": "توتر", "emotional": "عاطفي",
                   "micro": "تفصيلة", "accent": "لمعة", "ambience": "أجواء", "music": "موسيقى",
                   "bed": "طبقة", "script": "من السكريبت", "sfx": "مؤثر"}
MUSIC_FAMILIES = ("mystery", "emotional", "epic")
MUSIC_LABELS = {"mystery": "غموض وثائقي", "emotional": "عاطفية هادئة", "epic": "ملحمية (للذروة فقط)"}
MUSIC_TRACKS = {"emotional": "music_emotional", "epic": "music_epic"}   # mystery = the configured music
MUSIC_TRIM_DB = {"mystery": 0.0, "emotional": -1.0, "epic": 0.0}
SPEECH_MUSIC_CAP_DB = -17.0      # music under narration never louder than this (LU vs voice)
WORDS_PER_SECOND = 2.3           # preview estimate for Arabic narration


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    ambience: str
    beds: tuple[str, ...] = ()
    impact: str = "sub_drop"
    micro: tuple[str, ...] = ()
    transitions: tuple[str, ...] = ("whoosh", "whoosh_soft", "sweep")
    ambience_db: float = 0.0


PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("space", "فضاء", "amb_space", ("drone_low",), "sub_drop", (), ("sweep", "whoosh_soft", "whoosh")),
    Profile("explosion", "انفجار / حرب / نار", "amb_fire", ("tension",), "boom", ("debris",),
            ("whoosh", "whoosh_fast", "sweep"), -1.0),
    Profile("ocean", "بحر / محيط", "amb_ocean", ("drone_low",), "sub_drop", (), ("whoosh_soft", "sweep", "whoosh")),
    Profile("historical", "تاريخي", "amb_deep", ("drone_low", "pad"), "boom", (),
            ("whoosh", "whoosh_soft", "sweep"), -1.0),
    Profile("science", "علمي / تقني", "amb_lab", ("metallic",), "hit_precise", ("machine",),
            ("whoosh_fast", "sweep", "whoosh")),
    Profile("danger", "خطر / تشويق", "amb_deep", ("drone_low", "pulse"), "boom", (),
            ("whoosh", "sweep", "whoosh_fast")),
    Profile("forest", "غابة / طبيعة", "amb_forest", (), "sub_drop", ("footsteps",), ("whoosh_soft", "sweep")),
    Profile("desert", "صحراء", "amb_wind", (), "sub_drop", ("footsteps",), ("whoosh", "whoosh_soft"), -2.0),
    Profile("industrial", "صناعي / مدينة", "amb_industrial", ("metallic",), "hit_precise", ("machine",),
            ("whoosh_fast", "whoosh", "sweep")),
    Profile("water", "نهر / ماء", "amb_river", (), "sub_drop", ("water_drip",), ("whoosh_soft", "sweep"), -3.0),
    Profile("cave", "كهف / تحت الأرض", "amb_cave", ("drone_low",), "boom", ("water_drip",),
            ("whoosh_soft", "sweep")),
    Profile("neutral", "محايد", "amb_deep", (), "sub_drop", (), ("whoosh_soft", "sweep", "whoosh"), -4.0),
)}

# Theme words decide the identity; place words decide the ambience. Arabic words are matched after
# removing diacritics and the prefixes و ف ب ل ك ال; English words also match their plural.
THEMES: dict[str, str] = {
    "space": "space galaxy galaxies planet star stars cosmic cosmos universe nebula orbit astronaut moon mars "
             "rocket telescope satellite | فضاء مجره مجرات كوكب كواكب نجم نجوم كون مدار القمر المريخ صاروخ تلسكوب سديم",
    "explosion": "explosion explode exploded bomb war battle fire flames burning burned destroy destruction ruins "
                 "collapse collapsing volcano eruption attack siege warship warships | انفجار قنبله حرب حروب معركه "
                 "حريق حرائق نار لهب دمار تدمير انهيار بركان هجوم حصار احتراق تحترق احترقت",
    "historical": "ancient history historic century empire pharaoh kingdom medieval temple papyrus scroll scrolls "
                  "dynasty ptolemaic roman greek hellenistic pyramid manuscript manuscripts | قديم قديمه تاريخ "
                  "قرن قرون امبراطوريه فرعون فراعنه مملكه معبد بردي مخطوطات مخطوطه البطالمه رومان اغريق هرم "
                  "اهرامات حضاره عام اعوام",
    "science": "science scientist scientists laboratory lab research experiment technology computer robot "
               "machine dna atom microscope data engineering digital quantum | علوم علماء مختبر معمل بحث تجربه "
               "تقنيه تكنولوجيا حاسوب كمبيوتر روبوت اله ذره مجهر بيانات هندسه رقمي",
    "danger": "danger dangerous threat fear dark darkness death predator hunt poison disease virus crime mystery "
              "secret storm | خطر تهديد خوف رعب ظلام موت مفترس سم مرض وباء فيروس جريمه لغز غموض عاصفه مجهول",
}
PLACES: dict[str, str] = {
    "ocean": "sea ocean wave waves beach shore coast harbour harbor port ship ships sailing seafront underwater "
             "marine whale mediterranean | بحر محيط امواج موج شاطئ ساحل ميناء سفن سفينه اعماق حوت المتوسط",
    "water": "river stream waterfall rain lake nile | نهر النيل شلال مطر بحيره",
    "forest": "forest jungle tree trees woods bird birds garden nature rainforest | غابه غابات اشجار طيور حديقه طبيعه",
    "desert": "desert sand dunes sahara wasteland | صحراء رمال كثبان",
    "industrial": "factory industrial city street traffic engine train metro workshop steel | مصنع مصانع صناعه "
                  "مدينه شارع محرك قطار ورشه",
    "cave": "cave underground tomb crypt tunnel mine catacomb dungeon | كهف مغاره مقبره قبر نفق منجم سرداب",
    "space": THEMES["space"],
    "fire": "fire flames burning blaze embers | حريق حرائق نار لهب تحترق احتراق جمر",
    "lab": "laboratory lab hospital server | مختبر معمل مستشفى",
}
PLACE_AMBIENCE = {"ocean": "amb_ocean", "water": "amb_river", "forest": "amb_forest", "desert": "amb_wind",
                  "industrial": "amb_industrial", "cave": "amb_cave", "space": "amb_space", "fire": "amb_fire",
                  "lab": "amb_lab"}
PLACE_PROFILE = {"ocean": "ocean", "water": "water", "forest": "forest", "desert": "desert",
                 "industrial": "industrial", "cave": "cave", "space": "space", "fire": "explosion", "lab": "science"}
MICRO_WORDS: dict[str, str] = {   # in priority order
    "debris": "collapse collapsing explosion ruins rubble debris crumbling | انهيار انفجار دمار حطام انقاض",
    "fire": "fire flames burning torch | حريق نار لهب تحترق مشعل",
    "door": "door doors gate gates | باب ابواب بوابه",
    "machine": "machine machines gear gears engine robot clockwork | اله الات محرك تروس روبوت",
    "footsteps": "walk walking walked steps footsteps march marching explorer | خطوات يمشي مشي سار ساروا",
    "water_drip": "drip dripping drops cave well | قطرات تقطر بئر",
}
REVEAL_WORDS = ("but however suddenly discovered discovery revealed reveal secret truth finally turned | لكن فجاه "
                "اكتشف اكتشاف كشف حقيقه سر اخيرا تبين مفاجاه")
AMBIENCE_LABELS = {"amb_space": "فضاء عميق", "amb_deep": "جو عميق داكن", "amb_industrial": "طنين صناعي",
                   "amb_lab": "مختبر هادئ", "amb_wind": "رياح", "amb_ocean": "أمواج البحر", "amb_river": "مياه جارية",
                   "amb_cave": "كهف وقطرات", "amb_forest": "غابة وطيور", "amb_fire": "نار مشتعلة"}
NOMINAL_LENGTH = {"whoosh": 1.9, "riser": 3.0, "impact": 5.0, "boom": 4.0, "shimmer": 3.2, "heartbeat": 3.4,
                  "tension": 10.0, "sub_drop": 2.6, "rumble": 4.5, "reverse_impact": 2.6, "sweep": 1.8,
                  "whoosh_fast": 0.95, "whoosh_soft": 2.2, "falling": 2.4, "hit_precise": 1.2, "swell": 4.0,
                  "debris": 3.0, "water_drip": 3.2, "door": 2.6, "machine": 3.2, "footsteps": 4.2, "fire": 2.9}

_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_TOKEN = re.compile(r"[\w.]+", re.UNICODE)


def normalize_ar(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _DIACRITICS.sub("", text)
    return (text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
            .replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي"))


def _variants(token: str) -> set[str]:
    out = {token}
    if token.endswith("es"):
        out.add(token[:-2])
    if token.endswith("s"):
        out.add(token[:-1])
    for _ in range(2):            # Arabic clitics: و ف ب ل ك then ال (e.g. والحروب -> حروب)
        for t in list(out):
            if len(t) > 3 and t[0] in "وفبلك":
                out.add(t[1:])
            if len(t) > 4 and t.startswith("ال"):
                out.add(t[2:])
            if len(t) > 4 and t.startswith("لل"):
                out.add(t[2:])
    return out


def _wordset(spec: str) -> frozenset[str]:
    return frozenset(normalize_ar(w) for w in spec.replace("|", " ").split())


_THEME_SETS = {k: _wordset(v) for k, v in THEMES.items()}
_PLACE_SETS = {k: _wordset(v) for k, v in PLACES.items()}
_MICRO_SETS = {k: _wordset(v) for k, v in MICRO_WORDS.items()}
_REVEAL_SET = _wordset(REVEAL_WORDS)


def _tokens(scene: Scene) -> list[set[str]]:
    parts = [scene.text]
    prompt = scene.visual_prompt
    parts += prompt if isinstance(prompt, list) else [prompt or ""]
    visual = scene.visual or {}
    for key in ("query", "prompt"):
        if isinstance(visual.get(key), str):
            parts.append(visual[key])
    text = normalize_ar(" ".join(p for p in parts if p))
    return [_variants(t.strip(".")) for t in _TOKEN.findall(text) if t.strip(".")]


def _score(tokens: list[set[str]], words: frozenset[str]) -> int:
    return sum(1 for variants in tokens if variants & words)


def _best(tokens: list[set[str]], table: dict[str, frozenset[str]]) -> tuple[str | None, int]:
    scores = {name: _score(tokens, words) for name, words in table.items()}
    name = max(scores, key=lambda k: scores[k])
    return (name, scores[name]) if scores[name] > 0 else (None, 0)


# ---------------------------------------------------------------------------------------- data
@dataclass
class Span:
    """Where a scene's narration sits on the programme timeline (seconds)."""
    speech_start: float
    speech_end: float
    pause_end: float
    seg_start: float = 0.0     # picture segment: cut to this scene ...
    seg_end: float = 0.0       # ... and cut away (the next scene's speech start)


@dataclass
class DesignEvent:
    name: str
    kind: str                  # sfx (one-shot) | bed | ambience | music
    category: str
    scene_id: str
    start: float               # programme seconds where the file starts (may be < 0: head trimmed)
    end: float | None = None   # loops only
    gain_db: float = 0.0       # one-shots/beds: level as an asset default (before narration offset);
                               # ambience/music: LU relative to the narration loudness
    fade_in: float = 0.0
    fade_out: float = 0.0
    offset: float | None = 0.0  # loops: seconds into the file; None = continuous (as if playing since 0)
    duck: bool = True
    reason: str = ""

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("start", "end", "gain_db", "fade_in", "fade_out", "offset"):
            if isinstance(data[key], float):
                data[key] = round(data[key], 3)
        return data


@dataclass
class SoundDesign:
    scenes: list[dict]
    events: list[DesignEvent]
    regions: list[SpeechRegion]          # music ducking regions with swells and offsets
    music_supervised: bool
    music_tracks: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"music_supervised": self.music_supervised, "music_tracks": self.music_tracks,
                "scenes": self.scenes, "events": [e.to_dict() for e in self.events]}


# ---------------------------------------------------------------------------------------- analysis
def classify(scene: Scene) -> dict:
    """Profile, ambience place and micro candidate of one scene (no timing needed)."""
    hints = scene.sound or {}
    tokens = _tokens(scene)
    theme, theme_score = _best(tokens, _THEME_SETS)
    place_scores = {name: _score(tokens, words) for name, words in _PLACE_SETS.items()}
    top = max(place_scores.values())
    tied = [name for name, score in place_scores.items() if score == top and score > 0]
    # on a tie, the place that matches the scene's theme wins (space depths are not the sea's)
    place = next((t for t in tied if PLACE_PROFILE[t] == theme), tied[0] if tied else None)
    profile = hints.get("profile") if hints.get("profile") in PROFILES else None
    if profile is None:
        if theme and theme_score >= 1:
            profile = theme
        elif place:
            profile = PLACE_PROFILE[place]
        else:
            profile = "danger" if scene.mood == "tense" else "neutral"
    ambience = PLACE_AMBIENCE[place] if place else PROFILES[profile].ambience
    micro = None
    for name, words in _MICRO_SETS.items():
        if _score(tokens, words):
            micro = name
            break
    reveal = bool(_score(tokens[:len(_TOKEN.findall(normalize_ar(scene.text)))], _REVEAL_SET))
    return {"profile": profile, "place": place, "ambience": ambience, "micro": micro, "reveal_words": reveal}


def assign_beats(scenes: list[Scene], spans: list[Span], info: list[dict]) -> list[tuple[str, float]]:
    n = len(scenes)
    beats: list[str | None] = [None] * n
    explicit = [s.sound.get("beat") if s.sound and s.sound.get("beat") in BEATS else None for s in scenes]
    # one climax: the strongest dramatic/epic scene in the last 45% of the programme
    if "climax" not in explicit and n >= 3:
        best, best_score = None, 0.0
        for i, scene in enumerate(scenes):
            p = i / (n - 1)
            if i == n - 1 or explicit[i] or p < 0.5:
                continue
            score = {"epic": 3.0, "dramatic": 2.5, "tense": 1.5}.get(scene.mood, 0.0)
            score += 1.0 if info[i]["profile"] in ("explosion", "danger") else 0.0
            if score >= 2.5 and score + p > best_score:
                best, best_score = i, score + p
        if best is not None:
            beats[best] = "climax"
    for i, scene in enumerate(scenes):
        if explicit[i]:
            beats[i] = explicit[i]
            continue
        if beats[i]:
            continue
        p = i / max(1, n - 1)
        if i == 0:
            beats[i] = "opening"
        elif i == n - 1:
            beats[i] = "ending"
        elif scene.mood in ("dramatic", "epic") or (info[i]["reveal_words"] and p >= 0.3):
            beats[i] = "reveal"
        elif scene.mood == "tense" or (scene.mood == "mysterious" and info[i]["profile"] in ("danger", "cave", "space")):
            beats[i] = "suspense"
        elif scene.mood in ("sad", "calm") or (scene.mood in ("hopeful", "inspiring")
                                                and beats[i - 1] in ("reveal", "climax")):
            beats[i] = "pause"
        else:
            beats[i] = "build"
    # fast sequence: two or more short, tightly cut scenes in a row
    short = [(sp.speech_end - sp.speech_start) < 3.5 and (sp.pause_end - sp.speech_end) < 0.7 for sp in spans]
    for i in range(n):
        run = (i > 0 and short[i - 1]) or (i + 1 < n and short[i + 1])
        if short[i] and run and beats[i] == "build" and not explicit[i]:
            beats[i] = "fast"
    out = []
    for i, beat in enumerate(beats):
        intensity = BEAT_INTENSITY[beat]
        if beat == "build":
            intensity = 0.35 + 0.3 * i / max(1, n - 1)
        if scenes[i].mood == "epic":
            intensity = min(1.0, intensity + 0.1)
        hint = (scenes[i].sound or {}).get("intensity")
        out.append((beat, float(hint) if isinstance(hint, (int, float)) else round(intensity, 2)))
    return out


# ---------------------------------------------------------------------------------------- design
def _defaults(name: str):
    placeholder = PLACEHOLDERS.get(name)
    return placeholder.defaults if placeholder and placeholder.kind == "sfx" else None


def _oneshot(name: str, scene_id: str, target: float, reason: str, *, align: str = "start",
             gain: float = 0.0, duck: bool | None = None) -> DesignEvent:
    """``align``: 'start' puts the file start at target, 'anchor' puts its key moment there."""
    d = _defaults(name)
    anchor = d.anchor if d and align == "anchor" else 0.0
    return DesignEvent(name, "sfx", d.category if d else "sfx", scene_id, target - anchor,
                       gain_db=(d.gain_db if d else -8.0) + gain, duck=d.duck if duck is None and d else bool(duck),
                       reason=reason)


def design(scenes: list[Scene], spans: list[Span], duration: float, cfg: AudioConfig) -> SoundDesign:
    sd = cfg.sound_design
    n = len(scenes)
    for i, sp in enumerate(spans):
        sp.seg_start = 0.0 if i == 0 else sp.speech_start
        sp.seg_end = spans[i + 1].speech_start if i + 1 < n else duration
    info = [classify(s) for s in scenes]
    beats = assign_beats(scenes, spans, info)
    auto = [sd.enabled and (s.sound or {}).get("auto", True) is not False for s in scenes]
    events: list[DesignEvent] = []
    reports: list[dict] = []
    for i, scene in enumerate(scenes):
        hints = scene.sound or {}
        beat, intensity = beats[i]
        amb = hints.get("ambience", info[i]["ambience"])
        reports.append({
            "profile": info[i]["profile"], "profile_label": PROFILES[info[i]["profile"]].label,
            "beat": beat, "beat_label": BEAT_LABELS[beat], "intensity": intensity,
            "ambience": None if amb == "none" or not (sd.ambience and auto[i]) else amb,
            "beds": [], "transition_in": None, "micro": None, "music": None, "events": [],
        })

    # ---- ambience: one looped cue per run of scenes sharing a place, cross-faded at the cuts
    if sd.ambience:
        events += _runs(scenes, spans, duration, [r["ambience"] for r in reports], "ambience", sd.ambience_crossfade,
                        lambda i: PROFILES[info[i]["profile"]].ambience_db
                        + {"pause": 1.5, "climax": -3.0, "reveal": -1.0}.get(beats[i][0], 0.0),
                        "أجواء: {label}", info, cfg=cfg)

    # ---- beds: tension or emotion under a scene, fading in gradually (restraint: most scenes have none)
    if sd.beds:
        bed_names: list[list[str]] = []
        for i, scene in enumerate(scenes):
            hints = scene.sound or {}
            if "beds" in hints:
                names = list(hints["beds"])
            elif not auto[i]:
                names = []
            else:
                names = _auto_beds(scene, beats[i][0], PROFILES[info[i]["profile"]])
            reports[i]["beds"] = names[:2]
            bed_names.append(names[:2])
        events += _bed_runs(scenes, spans, duration, bed_names, beats)

    # ---- transitions + impacts at chosen cuts, within the density budget
    if sd.transitions or sd.impacts:
        events += _transitions(scenes, spans, info, beats, auto, reports, cfg)

    # ---- micro details from the picture
    if sd.micro:
        for i, scene in enumerate(scenes):
            name = (scene.sound or {}).get("micro", info[i]["micro"] if auto[i] else None)
            if not name or name == "none" or (name == "fire" and reports[i]["ambience"] == "amb_fire"):
                continue
            sp = spans[i]
            pause = sp.pause_end - sp.speech_end
            at = sp.speech_end + (0.7 if beats[i][0] == "climax" else 0.15) if pause >= 0.8 else sp.speech_start + 0.3
            events.append(_oneshot(name, scene.id, at, "تفصيلة من الصورة/النص"))
            reports[i]["micro"] = name

    # ---- music supervisor + ducking regions with swells before reveals/climaxes
    supervised = bool(sd.enabled and sd.music_supervisor and cfg.music == "doc_drone")
    families = _music_families(scenes, spans, beats, supervised)
    tracks = {"mystery": cfg.music or "", **(MUSIC_TRACKS if supervised else {})}
    if cfg.music:
        events += _runs(scenes, spans, duration, families, "music", sd.music_crossfade,
                        lambda i: MUSIC_TRIM_DB.get(families[i] or "", 0.0), "موسيقى: {label}", info,
                        names={f: tracks.get(f, cfg.music) for f in MUSIC_FAMILIES}, cfg=cfg)
    regions = []
    d = cfg.ducking
    cap = SPEECH_MUSIC_CAP_DB - d.ducked_db
    for i, (scene, sp) in enumerate(zip(scenes, spans)):
        beat = beats[i][0]
        nxt = beats[i + 1][0] if i + 1 < n else None
        swell = mood_preset(scene.mood).music_swell_db
        if sd.enabled and nxt in ("reveal", "climax"):
            swell = min(5.0, swell + sd.swell_db)
        if sd.enabled and beat == "ending":
            swell = min(5.0, swell + 1.5)
        offset = {"climax": 1.5, "reveal": 0.5, "pause": -2.0, "fast": 0.5}.get(beat, 0.0) if sd.enabled else 0.0
        offset = min(offset, cap)
        regions.append(SpeechRegion(sp.speech_start, sp.speech_end, swell, offset))
        reports[i]["music"] = None if not cfg.music or families[i] is None else {
            "cue": families[i], "label": MUSIC_LABELS[families[i]], "track": tracks.get(families[i], cfg.music),
            "pause_db": round(d.music_db + swell, 1), "speech_db": round(d.ducked_db + offset, 1),
            "swell_db": round(swell, 1)}

    events.sort(key=lambda e: (e.start, e.name))
    for e in events:
        for i, scene in enumerate(scenes):
            if scene.id == e.scene_id and e.kind in ("sfx", "bed"):
                reports[i]["events"].append(e.to_dict())
    return SoundDesign(reports, events, regions, supervised, {k: v for k, v in tracks.items() if v})


def _auto_beds(scene: Scene, beat: str, profile: Profile) -> list[str]:
    mood = scene.mood
    if beat == "pause":
        return ["piano"] if mood in ("sad", "hopeful", "inspiring") else ["pad"]
    if beat == "ending":
        return ["pad"] if mood in ("hopeful", "inspiring", "calm", "sad") else ["drone_low"]
    if beat == "suspense":
        return ["drone_low", "metallic" if profile.name in ("science", "industrial", "space") else "pulse"]
    if beat == "climax":
        return ["tension", *[b for b in profile.beds if b not in ("pad", "tension")][:1]]
    if beat == "reveal":
        return list(profile.beds[:1]) or ["drone_low"]
    if beat == "fast":
        return ["pulse"]
    if beat == "opening":
        return ["drone_low"] if mood in ("mysterious", "tense", "dramatic", "epic") else []
    if mood in ("mysterious", "tense"):            # build
        return list(profile.beds[:1])
    if mood in ("sad", "hopeful", "inspiring"):
        return ["pad"]
    return []


def _bed_runs(scenes, spans, duration, bed_names, beats) -> list[DesignEvent]:
    out = []
    n = len(scenes)
    active: dict[str, int] = {}
    for i in range(n + 1):
        current = set(bed_names[i]) if i < n else set()
        for name in [k for k in active if k not in current]:
            first = active.pop(name)
            start = max(0.0, spans[first].seg_start - (0.6 if first else 0.0))
            end = min(duration, spans[i - 1].seg_end + (1.2 if i < n else 0.0))
            d = _defaults(name)
            peak = max(beats[j][1] for j in range(first, i))
            gain = (d.gain_db if d else -18.0) + max(-4.0, min(3.0, 5.0 * (peak - 0.6)))
            length = end - start
            build = beats[first][0] in ("suspense", "opening", "climax")
            out.append(DesignEvent(name, "bed", d.category if d else "tension", scenes[first].id, start, end,
                                   round(gain, 2), min(length * (0.55 if build else 0.3), 6.0),
                                   min(length * 0.3, 3.0 if i < n else 4.0), 0.0, False,
                                   "طبقة " + BEAT_LABELS[beats[first][0]]))
        for name in current:
            active.setdefault(name, i)
    return out


def _runs(scenes, spans, duration, values, kind, xfade, level, reason, info, names=None, cfg=None
          ) -> list[DesignEvent]:
    """Looped cues for runs of equal values (None = nothing), cross-faded around each cut.

    The crossfade sits mostly before the cut (the new sound arrives with the picture); the epic cue
    enters faster so it lands with the climax hit."""
    out = []
    n = len(scenes)
    first_in = cfg.ducking.fade_in if cfg else 1.5
    last_out = cfg.ducking.fade_out if cfg else 2.5

    def xf(boundary: int) -> float:
        return min(xfade, 1.6) if kind == "music" and values[boundary] == "epic" else xfade

    i = 0
    while i < n:
        value = values[i]
        j = i
        while j + 1 < n and values[j + 1] == value:
            j += 1
        if value:
            x_in = xf(i) if i else 0.0
            x_out = xf(j + 1) if j + 1 < n else 0.0
            start = 0.0 if i == 0 else spans[i].seg_start - x_in * 0.75
            end = duration if j == n - 1 else spans[j].seg_end + x_out * 0.25
            name = names.get(value, value) if names else value
            label = MUSIC_LABELS.get(value) or AMBIENCE_LABELS.get(value) or value
            out.append(DesignEvent(name, kind, kind, scenes[i].id, max(0.0, start), end, round(level(i), 2),
                                   x_in or first_in, x_out or last_out,
                                   None if kind == "ambience" or value == "mystery" else 0.0,
                                   False, reason.format(label=label)))
        i = j + 1
    return out


def _music_families(scenes, spans, beats, supervised) -> list[str | None]:
    n = len(scenes)
    wanted: list[str | None] = []
    for i, scene in enumerate(scenes):
        hint = (scene.sound or {}).get("music")
        if hint == "none":
            wanted.append(None)
        elif hint in MUSIC_FAMILIES and supervised:
            wanted.append(hint)
        elif not supervised:
            wanted.append("mystery")
        elif beats[i][0] == "climax" or scene.mood == "epic":
            wanted.append("epic")
        elif beats[i][0] == "pause" or scene.mood in ("sad", "hopeful", "inspiring", "calm"):
            wanted.append("emotional")
        else:
            wanted.append("mystery")
    # persistence: change the score only for a climax, an explicit cue, or a mood that lasts >= 8 s
    out: list[str | None] = []
    for i in range(n):
        want = wanted[i]
        if not out or want == out[-1] or want is None:
            out.append(want)
            continue
        explicit = (scenes[i].sound or {}).get("music") == want
        j, length = i, 0.0
        while j < n and wanted[j] == want:
            length += spans[j].seg_end - spans[j].seg_start
            j += 1
        # the epic cue belongs to the climax only: leaving it is always allowed
        out.append(want if explicit or "epic" in (want, out[-1]) or length >= 8.0 or out[-1] is None else out[-1])
    return out


def _transitions(scenes, spans, info, beats, auto, reports, cfg) -> list[DesignEvent]:
    sd = cfg.sound_design
    n = len(scenes)
    out: list[DesignEvent] = []
    used: list[str] = []

    def rotate(options) -> str:
        for name in options:
            if name not in used[-2:]:
                return name
        return options[0]

    def has_script(scene, categories) -> bool:
        return any((_defaults(c.name).category if _defaults(c.name) else "sfx") in categories for c in scene.sfx)

    # opening: the first word lands on a hit pulled out of silence
    first, sp0 = scenes[0], spans[0]
    if auto[0] and sd.impacts and not has_script(first, ("transition", "impact")) and sp0.speech_start >= 1.0:
        target = sp0.speech_start - 0.12
        if first.mood in ("mysterious", "dramatic", "epic", "tense"):
            out += [_oneshot("reverse_impact", first.id, target, "افتتاح: صوت معكوس يقود للكلمة الأولى", align="anchor"),
                    _oneshot("sub_drop", first.id, target, "افتتاح: هبوط جهير")]
            reports[0]["transition_in"] = {"names": ["reverse_impact", "sub_drop"], "at": round(target, 3)}
        else:
            out.append(_oneshot("whoosh_soft", first.id, target, "افتتاح هادئ", align="anchor"))
            reports[0]["transition_in"] = {"names": ["whoosh_soft"], "at": round(target, 3)}

    candidates = []
    for i in range(1, n):
        a, b = beats[i - 1][0], beats[i][0]
        scene = scenes[i]
        hint = (scene.sound or {}).get("transition")
        if hint == "none" or not auto[i] or has_script(scene, ("transition", "impact")):
            continue
        if hint:
            candidates.append((99, i, "explicit"))
        elif b == "climax":
            candidates.append((5, i, "climax"))
        elif b == "reveal":
            candidates.append((4, i, "reveal"))
        elif a in ("climax", "reveal") and b in ("pause", "ending"):
            candidates.append((3, i, "release"))
        elif b == "suspense" and a != "suspense":
            candidates.append((2, i, "suspense"))
        elif info[i]["profile"] != info[i - 1]["profile"] or reports[i]["ambience"] != reports[i - 1]["ambience"]:
            changed = info[i]["profile"] != info[i - 1]["profile"]
            candidates.append((2 if changed else 1, i, "location"))
        elif b == "fast":
            candidates.append((1, i, "fast"))
    budget = int(math.floor(sd.transition_density * (n - 1) + 0.5)) if n > 1 else 0
    if sd.transition_density > 0 and n > 1:
        budget = max(1, budget)
    chosen = {i: kind for _, i, kind in sorted(candidates, key=lambda c: (-c[0], c[1]))[:budget]}
    chosen.update({i: kind for p, i, kind in candidates if p == 99})

    for i in range(1, n):
        scene, prev, sp, pp = scenes[i], scenes[i - 1], spans[i], spans[i - 1]
        cut = sp.speech_start
        pause = cut - pp.speech_end
        names: list[str] = []
        kind = chosen.get(i)
        profile = PROFILES[info[i]["profile"]]
        if kind == "explicit":
            name = scene.sound["transition"]
            d = _defaults(name)
            out.append(_oneshot(name, scene.id, cut - (0.15 if d and d.category == "transition" else 0.2),
                                "انتقال محدد في السكريبت", align="anchor"))
            names.append(name)
        elif kind in ("climax", "reveal") and sd.transitions:
            lead = rotate(("riser", "reverse_impact") if kind == "climax" else ("reverse_impact", "riser"))
            out.append(_oneshot(lead, scene.id, cut - 0.03, f"تمهيد قبل {BEAT_LABELS[kind]}", align="anchor"))
            names.append(lead)
            if sd.impacts:
                hit = "boom" if kind == "climax" and profile.impact == "boom" else profile.impact
                hit = "sub_drop" if hit == "boom" and kind == "reveal" else hit
                out.append(_oneshot(hit, scene.id, cut - 0.2, f"ضربة {BEAT_LABELS[kind]}",
                                    gain=1.5 if kind == "climax" else 0.0))
                names.append(hit)
            if kind == "reveal" and scene.mood in ("hopeful", "inspiring"):
                out.append(_oneshot("shimmer", scene.id, cut - 0.3, "لمعة كشف مضيء", align="anchor"))
                names.append("shimmer")
        elif kind == "release" and sd.transitions:
            if scene.mood in ("hopeful", "inspiring"):
                out.append(_oneshot("swell", scene.id, cut - 0.05, "انتفاخ عاطفي نحو الأمل", align="anchor"))
                names.append("swell")
            else:
                start = pp.speech_end + (0.5 if pause >= 1.4 else 0.1) if pause >= 0.9 else cut - 0.6
                out.append(_oneshot("falling", scene.id, start, "هبوط الطاقة بعد الذروة"))
                names.append("falling")
        elif kind == "suspense" and sd.transitions:
            out.append(_oneshot("rumble", scene.id, cut - 1.2, "دخول التشويق: هدير منخفض"))
            names.append("rumble")
        elif kind == "location" and sd.transitions:
            options = profile.transitions if info[i]["profile"] != info[i - 1]["profile"] else ("sweep", "whoosh_soft")
            name = rotate(options)
            out.append(_oneshot(name, scene.id, cut - 0.15, "تغيّر المكان", align="anchor"))
            names.append(name)
        elif kind == "fast" and sd.transitions:
            out.append(_oneshot("whoosh_fast", scene.id, cut - 0.1, "تتابع سريع", align="anchor"))
            names.append("whoosh_fast")
        if names:
            used.extend(n_ for n_ in names if (_defaults(n_) and _defaults(n_).category == "transition"))
            reports[i]["transition_in"] = {"names": names, "at": round(cut, 3), "type": kind}

        # the climax line ends on a hit; the energy then drains
        if beats[i - 1][0] == "climax" and sd.impacts and auto[i - 1] and pause >= 1.0 \
                and not has_script(prev, ("impact",)):
            out.append(_oneshot("boom" if PROFILES[info[i - 1]["profile"]].impact == "boom" else "sub_drop",
                                prev.id, pp.speech_end + 0.12, "ختام الذروة"))
    return out


# ---------------------------------------------------------------------------------------- preview
def estimate_spans(scenes: list[Scene], cfg: AudioConfig) -> tuple[list[Span], float]:
    """Rough timeline before any narration exists (about 2.3 Arabic words per second)."""
    t = cfg.intro_padding
    spans = []
    for scene in scenes:
        talk = max(1.2, len(scene.text.split()) / WORDS_PER_SECOND)
        spans.append(Span(t, t + talk, t + talk + scene.pause_after))
        t += talk + scene.pause_after
    return spans, t + cfg.outro_padding


def preview_design(scenes: list[Scene], cfg: AudioConfig, spans: list[Span] | None = None,
                   duration: float | None = None) -> dict:
    if spans is None or duration is None:
        spans, duration = estimate_spans(scenes, cfg)
    result = design(scenes, spans, duration, cfg).to_dict()
    for scene_report in result["scenes"]:
        for event in scene_report["events"]:
            if event.get("end") is None:
                event["end"] = round(event["start"] + NOMINAL_LENGTH.get(event["name"], 3.0), 3)
    result["estimated"] = True
    result["duration"] = round(duration, 3)
    return result
