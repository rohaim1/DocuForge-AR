"""Script director: plain narration text -> scene JSON for the engines.

With ``GEMINI_API_KEY`` the text model (``gemini-2.5-flash``) splits the narration into scenes,
picks moods and pauses and writes an English picture prompt per scene; its answer is accepted
only if the scenes keep the narration word for word. Without a key, or when the answer is not
usable, a local heuristic does the same job (sentence grouping, mood and picture from keywords),
so the dashboard never depends on a network service.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request

from docuforge import __version__
from docuforge.audio.config import MOOD_PRESETS
from docuforge.audio.script import Scene, ScriptError, parse_script
from docuforge.audio.sound_design import _REVEAL_SET, _tokens, classify

log = logging.getLogger(__name__)

GEMINI_TEXT_MODEL = "gemini-2.5-flash"
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models"
TARGET_WORDS = (12, 32)          # words per scene
# a sentence opening with one of these turns the story: it starts a new scene
TURN_WORDS = {"لكن", "لكنّ", "ولكن", "واليوم", "اليوم", "فجأة", "فجاه", "ثم", "وبعد", "بعد", "وفي", "however", "but",
              "today", "suddenly", "then", "years", "centuries"}
_SENTENCE = re.compile(r"[^.!?؟…\n]+[.!?؟…]*", re.UNICODE)

HOPEFUL = {"امل", "مستقبل", "اليوم", "تعود", "يعود", "نهضه", "حلم", "نور", "hope", "future", "today", "rebirth"}
SAD = {"حزن", "فقد", "رحيل", "ماتوا", "ضاع", "ضاعت", "خساره", "دموع", "loss", "grief", "tears"}

PICTURES = {
    "space": "deep space panorama with distant galaxies and glowing nebulae, a lone planet in the foreground",
    "explosion": "raging fire and thick smoke at night, glowing embers in the air, dramatic orange light",
    "ocean": "vast sea at golden hour, waves breaking on an ancient shore, ships on the horizon",
    "historical": "ancient city with stone temples and columns, people in period clothing, warm morning haze",
    "science": "modern laboratory with glowing screens and precise instruments, scientists at work, cool light",
    "danger": "dark misty landscape under a stormy sky, a single figure in the distance, ominous atmosphere",
    "forest": "dense green forest with shafts of sunlight through the trees, birds, morning mist",
    "desert": "endless golden desert dunes under a blazing sun, wind blowing sand, a caravan far away",
    "industrial": "busy industrial city at dusk, factories and smoke stacks, machines and workers",
    "water": "a great river flowing through green banks, boats on the water, soft evening light",
    "cave": "deep cave lit by torches, wet rock walls and dripping water, mysterious shadows",
    "neutral": "atmospheric documentary establishing shot, soft cinematic light, rich detail",
}


def _words(text: str) -> list[str]:
    return text.split()


def heuristic_scenes(text: str) -> list[dict]:
    """Group sentences (paragraphs kept apart) into scenes of about 14-32 words."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r", "")) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        current: list[str] = []
        for sentence in (s.strip() for s in _SENTENCE.findall(para.replace("\n", " "))):
            if not sentence:
                continue
            words = _words(sentence)
            turn = words[0].strip("،,.").lower() in TURN_WORDS
            if current and (len(current) + len(words) > TARGET_WORDS[1] or (turn and len(current) >= 6)):
                chunks.append(" ".join(current))
                current = []
            current += words
            if len(current) >= TARGET_WORDS[0]:
                chunks.append(" ".join(current))
                current = []
        if current:
            if chunks and len(current) < 6 and len(_words(chunks[-1])) + len(current) <= TARGET_WORDS[1] + 6:
                chunks[-1] += " " + " ".join(current)
            else:
                chunks.append(" ".join(current))
    scenes = []
    n = len(chunks)
    for i, chunk in enumerate(chunks):
        probe = Scene(f"s{i + 1:02d}", chunk, "neutral", 1.0)
        info = classify(probe)
        tokens = _tokens(probe)
        flat = set().union(*tokens) if tokens else set()
        mood = "informative"
        if info["profile"] == "explosion" or flat & _REVEAL_SET:
            mood = "dramatic"
        elif info["profile"] == "danger":
            mood = "tense"
        elif flat & SAD:
            mood = "sad"
        elif flat & HOPEFUL and i >= n // 2:
            mood = "hopeful"
        elif i == 0:
            mood = "mysterious"
        pause = {"dramatic": 1.6, "tense": 1.0, "mysterious": 1.2, "sad": 1.4, "hopeful": 1.2}.get(mood, 0.8)
        if i == n - 1:
            pause = max(pause, 1.5)
        scenes.append({"id": f"s{i + 1:02d}", "text": chunk, "mood": mood, "pause_after": pause, "sfx": [],
                       "visual_prompt": PICTURES[info["profile"]]})
    return scenes


def _gemini_scenes(text: str, key: str, base: str | None = None, timeout: float = 60.0) -> list[dict]:
    moods = ", ".join(MOOD_PRESETS)
    prompt = (
        "You are a documentary film director. Split this Arabic narration into scenes of 1-3 sentences "
        "(about 12-35 words each). Do NOT change, add, translate or remove any word of the narration: the "
        "scene texts joined with spaces must equal the narration. For each scene give: text, mood (one of: "
        f"{moods}), pause_after (seconds of silence after it, 0.4-2.5: longer after dramatic lines) and "
        "visual_prompt: one English sentence describing a cinematic, photorealistic documentary image for the "
        "scene (subject, place, era, light; no text or letters in the image). Answer with a JSON array only.\n\n"
        f"Narration:\n{text}")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4}}
    url = f"{(base or os.environ.get('GEMINI_API_BASE') or GEMINI_API).rstrip('/')}/{GEMINI_TEXT_MODEL}:generateContent"
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers={
        "x-goog-api-key": key, "Content-Type": "application/json", "User-Agent": f"DocuForge-AR/{__version__}"})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    parts = payload["candidates"][0]["content"]["parts"]
    raw = "".join(p.get("text", "") for p in parts).strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw).strip()
    items = json.loads(raw)
    if not isinstance(items, list) or not items:
        raise ValueError("not a list of scenes")
    scenes = []
    for i, item in enumerate(items):
        mood = str(item.get("mood", "informative")).strip().lower()
        pause = item.get("pause_after", 1.0)
        scenes.append({
            "id": f"s{i + 1:02d}", "text": " ".join(str(item["text"]).split()),
            "mood": mood if mood in MOOD_PRESETS else "informative",
            "pause_after": round(min(2.5, max(0.4, float(pause))), 2) if isinstance(pause, (int, float)) else 1.0,
            "sfx": [], "visual_prompt": str(item.get("visual_prompt") or "").strip() or PICTURES["neutral"]})
    if _words(" ".join(s["text"] for s in scenes)) != _words(text):
        raise ValueError("the scenes do not keep the narration word for word")
    return scenes


def direct(text: str, title: str = "", gemini_key: str | None = None, gemini_base: str | None = None) -> dict:
    """Plain narration -> script dict (``{"title", "scenes", "director"}``), validated."""
    text = (text or "").strip()
    if not text:
        raise ScriptError("The script is empty")
    key = gemini_key if gemini_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    source, note = "heuristic", ""
    scenes = None
    if key:
        try:
            scenes = _gemini_scenes(text, key, gemini_base)
            source = "gemini"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            note = f"Gemini director unavailable ({type(exc).__name__}: {str(exc)[:160]}); local split used"
            log.warning("%s", note)
    if scenes is None:
        scenes = heuristic_scenes(text)
    data = {"title": title, "scenes": scenes}
    parse_script(data)                       # raises ScriptError with every problem found
    data["director"] = {"source": source, "note": note}
    return data
