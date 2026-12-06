"""Phase 3: cinematic sound design, Gemini images with fallback, single-scene regeneration and the
web dashboard. Fully offline: Gemini and Pollinations are local fake servers, TTS is the tone
provider, and the only render is a clip shorter than 10 seconds."""

from __future__ import annotations

import base64
import http.server
import io
import json
import os
import stat
import threading
import time
import wave

import numpy as np
import pytest
from PIL import Image

from docuforge.audio import AudioEngine, build_config, parse_script
from docuforge.audio import engine as engine_mod
from docuforge.audio.assets import AssetLibrary
from docuforge.audio.ducking import build_envelope, gain_at
from docuforge.audio.mixer import MixPlan, SfxEvent, build_premix_graph
from docuforge.audio.pcm import decode_pcm
from docuforge.audio.sound_design import Span, design, preview_design
from docuforge.video.config import build_video_config
from docuforge.video.images import generate_scene_images, load_salts
from docuforge.video.providers.ai import AIImageProvider
from docuforge.video.providers.base import ProviderContext
from docuforge.web.director import direct

from .conftest import ToneTTSProvider, needs_ffmpeg

SR = 48000
STORY = [
    {"id": "s01", "text": "في أعماق الفضاء تدور مجرات لا تحصى", "mood": "mysterious", "pause_after": 1.2, "sfx": []},
    {"id": "s02", "text": "وعلى شاطئ البحر تتكسر الأمواج", "mood": "informative", "pause_after": 0.8, "sfx": []},
    {"id": "s03", "text": "هنا عاش علماء المختبر مع تجاربهم", "mood": "informative", "pause_after": 0.8, "sfx": []},
    {"id": "s04", "text": "لكن الحرائق والانفجار دمرت كل شيء", "mood": "dramatic", "pause_after": 2.0, "sfx": []},
    {"id": "s05", "text": "واليوم يعود الأمل من جديد", "mood": "hopeful", "pause_after": 1.0, "sfx": []},
]


def _spans(n, talk=3.0, pause=1.0, intro=1.5, pauses=None):
    spans, t = [], intro
    for i in range(n):
        p = (pauses or {}).get(i, pause)
        spans.append(Span(t, t + talk, t + talk + p))
        t += talk + p
    return spans, t + 2.5


# ---------------------------------------------------------------------------- sound design
def test_scene_profiles_beats_and_restrained_transitions():
    script = parse_script(STORY)
    spans, total = _spans(len(STORY))
    sd = design(script.scenes, spans, total, build_config())
    profiles = [s["profile"] for s in sd.scenes]
    beats = [s["beat"] for s in sd.scenes]
    assert profiles[:4] == ["space", "ocean", "science", "explosion"]
    assert beats[0] == "opening" and beats[3] == "climax" and beats[-1] == "ending"
    assert [s["ambience"] for s in sd.scenes][:4] == ["amb_space", "amb_ocean", "amb_lab", "amb_fire"]
    climax_in = sd.scenes[3]["transition_in"]["names"]
    assert climax_in[0] in ("riser", "reverse_impact") and "boom" in climax_in
    cuts_with_fx = sum(1 for s in sd.scenes[1:] if s["transition_in"])
    assert cuts_with_fx <= round(0.7 * (len(STORY) - 1))                 # not every cut gets an effect
    whooshes = [e.name for e in sd.events if e.category == "transition"]
    assert all(a != b for a, b in zip(whooshes, whooshes[1:]))         # never the same sound twice in a row
    amb = sorted((e for e in sd.events if e.kind == "ambience"), key=lambda e: e.start)
    assert amb[0].start == 0.0 and amb[-1].end == total                 # no digital silence
    assert all(a.end > b.start for a, b in zip(amb, amb[1:]))           # cross-faded, overlapping
    music = sorted((e for e in sd.events if e.kind == "music"), key=lambda e: e.start)
    assert [e.name for e in music][-2:] == ["music_epic", "music_emotional"]   # epic only for the climax
    assert sum(e.name == "music_epic" for e in music) == 1


def test_explicit_sound_hints_win():
    raw = [dict(s) for s in STORY[:3]]
    raw[1]["sound"] = {"profile": "cave", "beat": "reveal", "ambience": "none", "transition": "none",
                       "beds": [], "micro": "door", "music": "emotional", "intensity": 0.3}
    script = parse_script(raw)
    spans, total = _spans(3)
    sd = design(script.scenes, spans, total, build_config())
    s2 = sd.scenes[1]
    assert s2["profile"] == "cave" and s2["beat"] == "reveal" and s2["intensity"] == 0.3
    assert s2["ambience"] is None and s2["transition_in"] is None and s2["beds"] == [] and s2["micro"] == "door"
    with pytest.raises(Exception, match="unknown key"):
        parse_script([{**STORY[0], "sound": {"colour": "red"}}])


def test_music_ducks_to_minus_19_5_and_swells_before_the_climax():
    cfg = build_config()
    assert cfg.ducking.ducked_db == -19.5
    script = parse_script(STORY)
    spans, total = _spans(len(STORY), pauses={2: 2.2})       # a breath before the climax
    sd = design(script.scenes, spans, total, cfg)
    env = build_envelope(sd.regions, total, cfg.ducking)
    for i, sp in enumerate(spans):
        under = gain_at(env, (sp.speech_start + sp.speech_end) / 2)
        assert under <= -17.0                                          # the voice always leads
        assert under == pytest.approx(cfg.ducking.ducked_db + sd.regions[i].duck_offset_db)
    before_climax = gain_at(env, spans[2].speech_end + 1.2)
    assert before_climax > cfg.ducking.music_db + 2.5                  # cinematic swell into the climax
    assert gain_at(env, spans[0].speech_end + 0.5) < -17.0             # short breaths stay ducked (no pumping)
    # gradual: no step larger than the ramp allows between 5 ms blocks
    t = np.arange(0, total, 0.005)
    g = np.array([gain_at(env, x) for x in t])
    assert np.max(np.abs(np.diff(g))) < 0.5


def test_preview_design_works_without_audio():
    result = preview_design(parse_script(STORY).scenes, build_config())
    assert result["estimated"] and len(result["scenes"]) == 5
    assert all(e["end"] >= e["start"] for s in result["scenes"] for e in s["events"])


def test_shared_sfx_file_is_read_once(tmp_path):
    cfg = build_config()
    events = [SfxEvent("whoosh", tmp_path / "w.wav", t, -5, 1.9, "s1", category="transition") for t in (1, 5, 9)]
    inputs, graph = build_premix_graph(MixPlan(tmp_path / "v.wav", 12.0, sfx=events), cfg)
    assert inputs.count(str(tmp_path / "w.wav")) == 1 and "asplit=3" in graph


@needs_ffmpeg
def test_engine_mix_has_ambience_cues_beds_and_a_clear_voice(tmp_path, asset_root, tone_provider):
    cfg = build_config({"voice": {"provider": "tone"}, "whisper": {"enabled": False}})
    engine = AudioEngine(tmp_path / "proj", cfg, provider=tone_provider, assets=AssetLibrary(asset_root))
    result = engine.run(parse_script(STORY))
    assert result.degradations == []
    sd = result.report["sound_design"]
    assert sd["enabled"] and sd["mix"] == "full" and sd["ambience_cues"] >= 4 and sd["designed_effects"] >= 3
    assert result.report["voice_fx"] is True and result.report["sfx"] == []      # no cue was written in the script
    graph = (tmp_path / "proj" / "work" / "premix_filtergraph.txt").read_text(encoding="utf-8")
    assert "[amb]" in graph and "curve=qsin" in graph and "[music]" in graph
    ts = json.loads(result.timestamps_path.read_text(encoding="utf-8"))
    assert ts["scenes"][3]["sound_design"]["beat"] == "climax"
    assert any(e["category"] == "music" for e in ts["scenes"][3]["sound_design"]["events"])
    # voice clarity: what is not narration stays well below it while someone speaks
    work = tmp_path / "proj" / "work"
    pre = np.frombuffer(decode_pcm(work / "premix.wav", SR, 2), "<f4").reshape(-1, 2).mean(axis=1)
    voice = np.frombuffer(decode_pcm(work / "voice_fx.wav", SR, 1), "<f4")
    n = min(len(pre), len(voice))
    bed = pre[:n] - voice[:n]
    def speech_band_db(x):                       # what masks words: 150 Hz - 5 kHz (sub-bass impacts do not)
        spec = np.fft.rfft(x)
        f = np.fft.rfftfreq(len(x), 1 / SR)
        spec[(f < 150) | (f > 5000)] = 0
        y = np.fft.irfft(spec, len(x))
        return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)

    for scene in ts["scenes"]:
        a, b = int(scene["speech_start"] * SR), int(scene["speech_end"] * SR)
        v, m = speech_band_db(voice[a:b]), speech_band_db(bed[a:b])
        assert v - m > 10.0, (scene["id"], v, m)
    lows = [20 * np.log10(np.sqrt(np.mean(bed[i:i + SR // 4] ** 2)) + 1e-12) for i in range(0, n - SR // 4, SR // 4)]
    assert min(lows) > -75.0                                           # never digital silence


# ---------------------------------------------------------------------------- fake services
def _jpeg() -> bytes:
    rng = np.random.default_rng(3)
    img = (rng.random((576, 1024, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=80)
    return buf.getvalue()


class FakeServer:
    def __init__(self):
        self.requests, self.replies = [], []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                server.requests.append({"path": self.path, "headers": dict(self.headers),
                                        "body": self.rfile.read(length) if length else b""})
                status, ctype, body = server.replies.pop(0) if server.replies else (200, "image/jpeg", _jpeg())
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def servers(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    gemini, polli = FakeServer(), FakeServer()
    yield gemini, polli
    gemini.close()
    polli.close()


def _gemini_image_reply():
    data = base64.b64encode(_jpeg()).decode()
    body = {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": data}}]}}],
            "modelVersion": "gemini-2.5-flash-image"}
    return 200, "application/json; charset=UTF-8", json.dumps(body).encode()


FAST = {"providers": {"ai": {"anonymous_interval": 0, "min_interval": 0, "gemini_interval": 0,
                             "rate_limit_wait": 0.01, "retries": 1, "timeout": 10}}}


class _Scene:
    def __init__(self, sid, prompt):
        self.id, self.visual_prompt, self.visual = sid, prompt, None


def test_gemini_first_then_pollinations_fallback(tmp_path, servers):
    gemini, polli = servers
    cfg = build_video_config(FAST)
    ai = AIImageProvider(gemini_key="AIza-test", gemini_base=gemini.url, hf_token="",
                         pollinations_key="", pollinations_base=polli.url)
    assert ai.chain(cfg) == ["gemini", "pollinations"]
    gemini.replies = [_gemini_image_reply()]
    ctx = ProviderContext(cfg, tmp_path, [], [], tmp_path / "cache")
    shot = ai.generate("s01", "Ancient Alexandria harbour at dawn", 0, "", ctx)
    req = gemini.requests[0]
    assert req["path"] == "/gemini-2.5-flash-image:generateContent"
    assert {k.lower(): v for k, v in req["headers"].items()}["x-goog-api-key"] == "AIza-test"
    body = json.loads(req["body"])
    assert body["generationConfig"]["responseModalities"] == ["IMAGE"]
    assert body["generationConfig"]["imageConfig"]["aspectRatio"] == "16:9"
    assert shot.credit["backend"] == "gemini" and "SynthID" in shot.credit["note"] and shot.path.is_file()

    # no quota for the image model: fall back to Pollinations for this image, and skip Gemini afterwards
    gemini.replies = [(429, "application/json", b'{"error": {"message": "Quota exceeded, limit: 0"}}')]
    shot2 = ai.generate("s02", "Burning library at night", 0, "", ctx)
    assert shot2.credit["backend"] == "pollinations" and len(polli.requests) == 1
    assert any("trying Pollinations" in d for d in ctx.degradations)
    assert ai.chain(cfg) == ["pollinations"]
    ai.generate("s03", "Modern library", 0, "", ctx)
    assert len(gemini.requests) == 2 and len(polli.requests) == 2

    # a blocked prompt (no image part) is a per-image failure, not a dead key
    ai2 = AIImageProvider(gemini_key="k", gemini_base=gemini.url, pollinations_key="", pollinations_base=polli.url)
    gemini.replies = [(200, "application/json", json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode())]
    shot3 = ai2.generate("s04", "Something else", 0, "", ProviderContext(cfg, tmp_path, [], [], tmp_path / "c2"))
    assert shot3.credit["backend"] == "pollinations" and "gemini" in ai2.chain(cfg)


def test_single_scene_regeneration_changes_only_that_picture(tmp_path, servers):
    _, polli = servers
    cfg = build_video_config(FAST)
    ai = AIImageProvider(gemini_key="", hf_token="", pollinations_key="", pollinations_base=polli.url)
    scene = _Scene("s02", "Roman warships burning in the harbour")
    first = generate_scene_images(tmp_path, scene, cfg, provider=ai)
    again = generate_scene_images(tmp_path, scene, cfg, provider=ai)
    assert first["images"][0]["path"] == again["images"][0]["path"] and len(polli.requests) == 1   # cached
    new = generate_scene_images(tmp_path, scene, cfg, regenerate=True, provider=ai)
    assert new["salt"] == 1 and load_salts(tmp_path) == {"s02": 1}
    assert new["images"][0]["path"] != first["images"][0]["path"] and len(polli.requests) == 2
    assert new["images"][0]["credit"]["seed"] != first["images"][0]["credit"]["seed"]


def test_director_splits_plain_text_and_validates_gemini(servers):
    gemini, _ = servers
    text = ("قبل أكثر من ألفي عام، على شاطئ البحر المتوسط، وُلد حلمٌ جريء: أن تُجمع معارف العالم كلها تحت "
            "سقف واحد. لكنّ الحرائق والحروب توالت عليها، حتى تبدّدت قرونٌ من الحكمة. واليوم تعود المكتبة من "
            "جديد لتذكّر العالم بأن المعرفة لا تموت.")
    local = direct(text, gemini_key="")
    assert local["director"]["source"] == "heuristic" and len(local["scenes"]) == 3
    assert " ".join(s["text"] for s in local["scenes"]).split() == text.split()
    assert [s["mood"] for s in local["scenes"]] == ["mysterious", "dramatic", "hopeful"]

    words = text.split()
    good = [{"text": " ".join(words[:10]), "mood": "mysterious", "pause_after": 1.2, "visual_prompt": "sea"},
            {"text": " ".join(words[10:]), "mood": "epic", "pause_after": 9, "visual_prompt": "fire"}]
    reply = {"candidates": [{"content": {"parts": [{"text": json.dumps(good, ensure_ascii=False)}]}}]}
    gemini.replies = [(200, "application/json", json.dumps(reply).encode())]
    out = direct(text, gemini_key="k", gemini_base=gemini.url)
    assert out["director"]["source"] == "gemini" and out["scenes"][1]["pause_after"] == 2.5
    assert gemini.requests[-1]["path"] == "/gemini-2.5-flash:generateContent"

    changed = [{"text": "نص آخر تمامًا", "mood": "calm", "pause_after": 1, "visual_prompt": "x"}]
    gemini.replies = [(200, "application/json",
                       json.dumps({"candidates": [{"content": {"parts": [{"text": json.dumps(changed)}]}}]}).encode())]
    fallback = direct(text, gemini_key="k", gemini_base=gemini.url)
    assert fallback["director"]["source"] == "heuristic" and "word for word" in fallback["director"]["note"]


# ---------------------------------------------------------------------------- web dashboard
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from docuforge.web.server import create_app  # noqa: E402


@pytest.fixture
def web(tmp_path, monkeypatch):
    for key in ("GEMINI_API_KEY", "PEXELS_API_KEY", "HF_TOKEN", "POLLINATIONS_API_KEY"):
        monkeypatch.setenv(key, "")              # recorded, so keys saved by a test are removed afterwards
        monkeypatch.delenv(key)
    monkeypatch.setattr("docuforge.web.server.load_dotenv", lambda *a, **k: [])
    app = create_app(tmp_path / "projects", token="tok123", env_path=tmp_path / ".env")
    client = TestClient(app)
    client.cookies.set("docuforge_token", "tok123")
    return client, tmp_path


def test_web_server_guard_status_and_static(tmp_path, monkeypatch):
    monkeypatch.setattr("docuforge.web.server.load_dotenv", lambda *a, **k: [])
    client = TestClient(create_app(tmp_path / "p", token="tok123"))
    assert client.get("/api/status").status_code == 401 and client.get("/").status_code == 401
    login = client.get("/?token=tok123", follow_redirects=False)
    assert login.status_code == 303 and "HttpOnly" in login.headers["set-cookie"]
    client.cookies.set("docuforge_token", "tok123")
    status = client.get("/api/status").json()
    assert status["version"] and "ar-EG-ShakirNeural" in status["voices"]
    page = client.get("/").text
    assert 'dir="rtl"' in page and "إنتاج وتحميل الفيديو النهائي (1080p / Shorts)" in page
    for asset in ("/static/app.css", "/static/app.js", "/fonts/Cairo-Regular.ttf"):
        assert client.get(asset).status_code == 200
    assert "#062C29".lower() in client.get("/static/app.css").text.lower() or "6,44,41" in client.get("/static/app.css").text


def test_web_keys_are_saved_privately_and_never_returned(web):
    client, tmp = web
    res = client.post("/api/keys", json={"GEMINI_API_KEY": "AIzaSECRET1234", "PEXELS_API_KEY": "pexSECRET99"})
    assert res.status_code == 200 and "SECRET" not in res.text
    assert res.json()["keys"]["GEMINI_API_KEY"] == "…1234"
    env = tmp / ".env"
    assert 'GEMINI_API_KEY=AIzaSECRET1234' in env.read_text()
    if os.name == "posix":
        assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert "SECRET" not in client.get("/api/status").text


def test_web_script_upload_preview_and_scene_edit(web):
    client, _ = web
    res = client.post("/api/projects", json={"name": "doc1", "script": json.dumps({"scenes": STORY})})
    assert res.status_code == 200
    data = res.json()
    assert [s["sound_design"]["beat"] for s in data["scenes"]][3] == "climax"
    assert data["sound_design_estimated"] is True and data["scenes"][0]["images"] == []
    plain = client.post("/api/projects", json={"name": "doc2", "script": "جملة أولى قصيرة هنا. لكن ثم حدث شيء غريب جدًا."})
    assert plain.status_code == 200 and plain.json()["director"]["source"] == "heuristic"
    bad = client.post("/api/projects", json={"name": "doc3", "script": '[{"id": "x"}]'})
    assert bad.status_code == 400 and "missing field" in bad.json()["detail"]
    assert client.post("/api/projects", json={"name": "../evil", "script": "x"}).status_code == 400
    edit = client.put("/api/projects/doc1/scenes/s02", json={"visual_prompt": "stormy ocean waves", "mood": "tense"})
    assert edit.status_code == 200 and edit.json()["scenes"][1]["visual_prompt"] == "stormy ocean waves"
    assert client.put("/api/projects/doc1/scenes/s02", json={"pause_after": "long"}).status_code == 400
    opts = edit.json()["sound_options"]
    assert {"space", "ocean", "historical"} <= set(opts["profiles"]) and "amb_ocean" in opts["ambience"]
    tuned = client.put("/api/projects/doc1/scenes/s02", json={"sound": {
        "beat": "reveal", "ambience": "amb_wind", "music": "none", "transition": "riser", "beds": [], "intensity": 0.75}})
    sd = tuned.json()["scenes"][1]["sound_design"]
    assert sd["beat"] == "reveal" and sd["ambience"] == "amb_wind" and sd["music"] is None
    assert sd["transition_in"]["names"][0] == "riser" and sd["beds"] == []
    assert client.put("/api/projects/doc1/scenes/s02", json={"sound": {"intensity": 3}}).status_code == 400
    listing = client.get("/api/projects").json()["projects"]
    assert {p["name"] for p in listing} == {"doc1", "doc2"}
    assert client.get("/media/doc1/script.json").status_code == 404                # only images/outputs/inputs
    assert client.get("/media/doc1/..%2F..%2F.env").status_code == 404


@needs_ffmpeg
def test_web_voiceover_upload_and_sound_preview(web):
    client, tmp = web
    client.post("/api/projects", json={"name": "vo", "script": json.dumps({"scenes": STORY[:2]})})
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.sin(np.arange(16000) / 5) * 8000).astype("<i2").tobytes())
    res = client.post("/api/projects/vo/voiceover", files={"file": ("narration.wav", buf.getvalue(), "audio/wav")})
    assert res.status_code == 200 and res.json()["settings"]["narration"] == "voiceover"
    assert (tmp / "projects" / "vo" / "input" / "voiceover.wav").is_file()
    assert client.post("/api/projects/vo/voiceover",
                       files={"file": ("x.wav", b"not audio", "audio/wav")}).status_code == 400
    snd = client.get("/api/sound/sfx/sub_drop")
    assert snd.status_code == 200 and snd.headers["content-type"] == "audio/mp4"
    assert client.get("/api/sound/sfx/..%2F..%2Fetc").status_code == 404


@needs_ffmpeg
def test_web_render_job_short_clip(web, asset_root, monkeypatch):
    """The whole dashboard path, audio mix then 1080p+Shorts render (tiny sizes), under 10 seconds."""
    client, tmp = web
    monkeypatch.setenv("DOCUFORGE_ASSETS", str(asset_root))
    monkeypatch.setattr(engine_mod, "create_provider", lambda *a, **k: ToneTTSProvider())
    script = {"audio": {"intro_padding": 0.6, "outro_padding": 1.0},
              "video": {"landscape_size": [320, 180], "vertical_size": [180, 320],
                        "encoder": {"preset": "ultrafast", "crf": 32}, "preview": {"enabled": False},
                        "providers": {"ai": {"enabled": False}}},
              "scenes": [{**STORY[0], "pause_after": 0.6}, {**STORY[3], "pause_after": 0.8},
                         {**STORY[4], "pause_after": 0.5}]}
    assert client.post("/api/projects", json={"name": "short", "script": json.dumps(script)}).status_code == 200
    assert client.post("/api/projects/short/settings", json={"narration": "tts"}).status_code == 200
    job = client.post("/api/projects/short/render", json={"formats": ["landscape", "vertical"]}).json()
    assert client.post("/api/projects/short/audio").status_code == 409          # one heavy job at a time
    seen_stages = set()
    deadline = time.time() + 240
    while time.time() < deadline:
        state = client.get("/api/projects/short/job").json()["job"]
        seen_stages.add(state["stage"])
        if state["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    assert state["id"] == job["id"] and state["status"] == "done", state
    assert state["progress"] == 100 and state["result"]["duration"] <= 10.0
    assert len(seen_stages) >= 3
    project = client.get("/api/projects/short").json()
    assert set(project["videos"]) == {"landscape", "vertical"} and project["mix_url"]
    assert project["sound_design_estimated"] is False
    video = client.get(project["videos"]["vertical"])
    assert video.status_code == 200 and video.content[4:8] == b"ftyp"
    assert "short_shorts.mp4" in video.headers["content-disposition"]
