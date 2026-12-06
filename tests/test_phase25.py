"""Phase 2.5: AI images (against a fake local service, fully offline), border clean-up, source
labels, the visual shot budget, sound design, SFX ducking under narration and the fonts."""

from __future__ import annotations

import http.server
import io
import json
import threading
import urllib.parse
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFont

from docuforge.audio import synth
from docuforge.audio.assets import PLACEHOLDERS
from docuforge.audio.config import DuckingConfig, build_config
from docuforge.audio.ducking import SpeechRegion, build_sfx_envelope, gain_at
from docuforge.audio.mixer import MixPlan, SfxEvent, build_premix_graph, render_premix
from docuforge.audio.script import ScriptError, parse_script
from docuforge.core.ffmpeg import decode_pcm
from docuforge.video.config import build_video_config
from docuforge.video.engine import VideoEngine
from docuforge.video.overlays import OverlayBuilder, shot_labels
from docuforge.video.providers.ai import AIImageError, AIImageProvider, check_image, trim_borders
from docuforge.video.providers.base import ProviderContext, Shot, VisualProvider
from docuforge.video.render import plan_track
from docuforge.video.timeline import VideoTimeline, VisualHints, VScene, parse_visual

from .conftest import needs_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
SR = 48000


# ---------------------------------------------------------------------------- helpers
def _picture(w: int = 640, h: int = 360, seed: int = 1) -> np.ndarray:
    """A busy picture: no row or column is flat, so nothing in it looks like a frame."""
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 180 + 40).astype(np.uint8)


def _jpeg(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "JPEG", quality=92)
    return buf.getvalue()


class FakeImageService:
    """Stands in for Pollinations / Hugging Face: records every request and answers from a
    queue of ``(status, content_type, body)`` replies, then with a valid JPEG."""

    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[tuple[int, str, bytes]] = []
        self.image = _jpeg(_picture())
        service = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                service.requests.append({"method": self.command, "path": self.path,
                                         "headers": dict(self.headers),
                                         "body": self.rfile.read(length) if length else b""})
                status, ctype, body = (service.replies.pop(0) if service.replies
                                       else (200, "image/jpeg", service.image))
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if status == 200:
                    self.send_header("x-model-used", "fake-model")
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def service(monkeypatch):
    for var in ("NO_PROXY", "no_proxy"):          # never send the loopback requests to a proxy
        monkeypatch.setenv(var, "127.0.0.1,localhost")
    fake = FakeImageService()
    yield fake
    fake.close()


FAST_AI = {"providers": {"ai": {"anonymous_interval": 0, "min_interval": 0, "rate_limit_wait": 0.01,
                                "retries": 2, "timeout": 10}}}


def _scene(sid="s01", index=0, start=0.0, end=10.0, prompts=None, frame_start=0, frame_end=0):
    return VScene(sid, index, "", "neutral", start, end, start, end, [], VisualHints(prompts=list(prompts or [])),
                  frame_start, frame_end)


def _ctx(tmp_path, cfg, budget=0):
    return ProviderContext(cfg, tmp_path, [], [], tmp_path / "cache", budget=budget)


# ---------------------------------------------------------------------------- AI images
def test_pollinations_anonymous_generates_caches_and_credits(tmp_path, service):
    cfg = build_video_config(FAST_AI)
    scene = _scene(prompts=["The ancient Library of Alexandria at dawn"])
    ai = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    shots = ai.find(scene, _ctx(tmp_path, cfg, budget=2))
    assert len(shots) == 2                                     # one prompt, long scene: + a framing variant
    assert len(service.requests) == 2
    first = service.requests[0]
    assert first["method"] == "GET" and first["path"].startswith("/prompt/")
    assert "Authorization" not in first["headers"]
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(first["path"]).query)
    assert query["width"] == ["1920"] and query["height"] == ["1080"] and query["model"] == ["flux"]
    prompt = urllib.parse.unquote(urllib.parse.urlsplit(first["path"]).path[len("/prompt/"):])
    assert prompt.startswith("The ancient Library of Alexandria at dawn, ") and "cinematic" in prompt
    assert "close-up" in urllib.parse.unquote(service.requests[1]["path"])
    for shot in shots:
        assert shot.origin == "ai" and shot.kind == "image" and shot.path.is_file()
        assert shot.credit["kind"] == "ai-image" and shot.credit["source"] == "pollinations.ai"
        assert shot.credit["model"] == "fake-model" and "not a historical photograph" in shot.credit["note"]
    assert shots[0].credit["seed"] != shots[1].credit["seed"]

    again = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    cached = again.find(scene, _ctx(tmp_path, cfg, budget=2))
    assert len(service.requests) == 2                          # served from the project cache
    assert [s.identity for s in cached] == [s.identity for s in shots]
    assert len(again.find(scene, _ctx(tmp_path, cfg, budget=1))) == 1


def test_keyed_pollinations_uses_the_api_without_logo(tmp_path, service):
    cfg = build_video_config(FAST_AI)
    ai = AIImageProvider(backend="pollinations", pollinations_key="sk_test", pollinations_base=service.url)
    assert ai.find(_scene(prompts=["scribes"]), _ctx(tmp_path, cfg, budget=1))
    request = service.requests[0]
    assert request["path"].startswith("/image/") and "nologo=true" in request["path"]
    assert request["headers"]["Authorization"] == "Bearer sk_test"


def test_rate_limit_is_retried_then_refusal_disables_the_provider(tmp_path, service):
    cfg = build_video_config(FAST_AI)
    scene = _scene(prompts=["burning ships"])
    service.replies = [(402, "image/jpeg", b"queue full"), (503, "text/plain", b"busy")]
    ai = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    assert len(ai.find(scene, _ctx(tmp_path, cfg, budget=1))) == 1
    assert len(service.requests) == 3                          # 402, 503, then the image

    service.replies = [(401, "application/json", b'{"error": "unauthorised"}')]
    other = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    ctx = _ctx(tmp_path / "other", cfg, budget=1)
    assert other.find(scene, ctx) == []
    assert any("AI image failed" in d and "401" in d for d in ctx.degradations)
    assert other.available()[0] is False
    count = len(service.requests)
    assert other.find(_scene("s02", prompts=["more"]), ctx) == [] and len(service.requests) == count


def test_huggingface_posts_with_the_token(tmp_path, service):
    cfg = build_video_config(FAST_AI)
    assert AIImageProvider(hf_token="hf_x").backend(cfg) == "huggingface"
    assert AIImageProvider(hf_token="", pollinations_key="").backend(cfg) == "pollinations"
    ai = AIImageProvider(backend="huggingface", hf_token="hf_test", hf_base=service.url)
    shots = ai.find(_scene(prompts=["modern Bibliotheca Alexandrina"]), _ctx(tmp_path, cfg, budget=1))
    assert shots and shots[0].credit["source"] == "Hugging Face"
    request = service.requests[0]
    assert request["method"] == "POST" and request["path"] == "/black-forest-labs/FLUX.1-schnell"
    assert request["headers"]["Authorization"] == "Bearer hf_test"
    body = json.loads(request["body"])
    assert body["inputs"].startswith("modern Bibliotheca Alexandrina, ")
    assert body["parameters"]["width"] == 1920 and body["parameters"]["height"] == 1088   # multiples of 16
    assert "negative_prompt" in body["parameters"]


def test_without_prompts_or_when_disabled_nothing_is_requested(tmp_path, service):
    ai = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    assert ai.find(_scene(prompts=[]), _ctx(tmp_path, build_video_config(FAST_AI), budget=2)) == []
    off = build_video_config({"providers": {"ai": {"enabled": False}}})
    assert ai.find(_scene(prompts=["x"]), _ctx(tmp_path, off, budget=2)) == []
    assert not ai.wants(_scene(prompts=["x"]), _ctx(tmp_path, off))
    assert service.requests == []


def test_broken_blank_and_tiny_images_are_rejected():
    with pytest.raises(AIImageError, match="not a valid image"):
        check_image(b"<html>error</html>")
    with pytest.raises(AIImageError, match="blank"):
        check_image(_jpeg(np.full((360, 640, 3), 128, np.uint8)))
    with pytest.raises(AIImageError, match="too small"):
        check_image(_jpeg(_picture(200, 120)))
    assert check_image(_jpeg(_picture())) == (640, 360)


def test_trim_borders_removes_painted_frames_but_never_the_logo():
    h, w = 576, 1024
    clean = Image.fromarray(_picture(w, h))
    same, cut = trim_borders(clean)
    assert cut == [0, 0, 0, 0] and same is clean               # untouched without a frame

    a = _picture(w, h)
    a[:24], a[h - 24:], a[:, :24], a[:, w - 24:] = 228, 228, 228, 228    # "photo print" border
    logo = np.where((np.arange(130) // 3) % 2 == 0, 255, 30).astype(np.uint8)   # text-like strokes
    a[h - 16:h - 4, w - 150:w - 20] = logo[None, :, None]     # the service's logo, drawn over the border
    framed, cut = trim_borders(Image.fromarray(a))
    left, top, right, bottom = cut
    assert top >= 24 and left >= 24                            # the sides without the logo: frame + margin
    assert bottom == 4 and right == 20                         # stop at the first line that crosses the logo
    out = np.asarray(framed)
    assert out.shape == (h - top - bottom, w - left - right, 3)
    kept = out[-12:, w - left - right - 130:]
    assert (kept == logo[None, :, None]).all()                 # every logo pixel kept
    assert out[:2].mean() < 200 and out[:, :2].mean() < 200    # no light frame left at the top/left edges

    bars = _picture(w, h)
    bars[:30], bars[h - 30:] = 4, 4                            # black letterbox bars
    _, cut = trim_borders(Image.fromarray(bars))
    assert cut[1] >= 30 and 30 <= cut[3] <= 32                 # bottom: the bar and 2 soft edge lines at most


def test_cached_images_from_before_the_clean_up_are_fixed_once(tmp_path, service):
    cfg = build_video_config(FAST_AI)
    ai = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    shot = ai.find(_scene(prompts=["harbour"]), _ctx(tmp_path, cfg, budget=1))[0]
    meta_path = shot.path.with_suffix(".json")
    framed = np.asarray(Image.open(shot.path)).copy()
    framed[:20] = 240
    Image.fromarray(framed).save(shot.path, "JPEG", quality=95)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("post")
    meta.pop("trim")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    again = AIImageProvider(backend="pollinations", pollinations_key="", pollinations_base=service.url)
    fixed = again.find(_scene(prompts=["harbour"]), _ctx(tmp_path, cfg, budget=1))[0]
    assert len(service.requests) == 1                          # no new generation
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["post"] >= 1 and meta["trim"][1] >= 20
    assert Image.open(fixed.path).size[1] == 360 - meta["trim"][1]


# ---------------------------------------------------------------------------- shot budget
class FakeProvider(VisualProvider):
    def __init__(self, name: str, supply: int, wants: bool = True):
        self.name, self.supply, self._wants, self.asked = name, supply, wants, []

    def wants(self, scene, ctx):
        return self._wants

    def find(self, scene, ctx):
        self.asked.append(ctx.budget)
        return [Shot("image", self.name, identity=f"{self.name}{i}") for i in range(min(self.supply, ctx.budget))]


def _origins(providers, seconds=14.0):
    cfg = build_video_config()                                 # max_shots 3, shot_seconds 4.5
    ctx = ProviderContext(cfg, Path("."), [], [], Path("."))
    shots = VideoEngine._scene_shots(_scene(end=seconds), providers, ctx, cfg, [])
    return [s.origin for s in shots]


def test_ai_images_and_stock_footage_share_the_scene_budget():
    procedural = FakeProvider("procedural", 1)
    ai, pexels = FakeProvider("ai", 5), FakeProvider("pexels", 5)
    assert _origins([FakeProvider("local", 0), ai, pexels, procedural]) == ["ai", "ai", "pexels"]
    assert ai.asked == [2] and pexels.asked == [1]             # stock footage keeps one slot
    assert _origins([FakeProvider("ai", 5), FakeProvider("pexels", 5, wants=False), procedural]) == ["ai"] * 3
    assert _origins([FakeProvider("ai", 0), FakeProvider("pexels", 5), procedural]) == ["pexels"] * 3
    assert _origins([FakeProvider("local", 1), FakeProvider("ai", 5), procedural]) == ["local"]
    assert _origins([FakeProvider("ai", 0), FakeProvider("pexels", 0), procedural]) == ["procedural"]
    assert _origins([FakeProvider("ai", 5), FakeProvider("pexels", 5), procedural], seconds=3.0) == ["ai"]


# ---------------------------------------------------------------------------- labels
def test_source_label_follows_the_ai_shots():
    fps = Fraction(30)
    scenes = [_scene(f"s{i}", i, b0 / 30, b1 / 30, frame_start=b0, frame_end=b1)
              for i, (b0, b1) in enumerate([(0, 300), (300, 420), (420, 900)])]
    tl = VideoTimeline(Path("."), "", "", fps, 30.0, 1440000, 48000, 900, True, Path("a.wav"), scenes)
    ai = Shot("image", "ai", Path("ai.jpg"), identity="ai",
              credit={"kind": "ai-image", "source": "pollinations.ai"})
    shots = {"s0": [ai, ai], "s1": [Shot("procedural", "procedural", style="grid", identity="p")],
             "s2": [Shot("image", "local", Path("x.jpg"), identity="x")]}
    cfg = build_video_config()
    entries = plan_track(tl, shots, cfg)
    labels = shot_labels(entries, tl, cfg)
    assert len(labels) == 1                                    # two AI shots in a row: one label
    start, end, text = labels[0]
    assert start == 0 and abs(end - 288 / 30) < 1e-9           # until the middle of the dissolve
    assert text == "صورة مولّدة بالذكاء الاصطناعي · pollinations.ai"
    document = OverlayBuilder(tl, cfg, "landscape", {}, labels).build().document()
    assert "Style: Label,Cairo," in document and "pollinations.ai" in document
    assert shot_labels(entries, tl, build_video_config({"providers": {"ai": {"label": ""}}})) == []


# ---------------------------------------------------------------------------- script contract
def test_visual_prompt_is_part_of_the_script_and_the_timeline():
    base = {"id": "s01", "text": "نص", "mood": "calm", "pause_after": 1, "sfx": None}
    one = parse_script([{**base, "visual_prompt": "The ancient Library of Alexandria"}]).scenes[0]
    assert one.visual_prompt == "The ancient Library of Alexandria"
    assert one.to_dict()["visual_prompt"] == "The ancient Library of Alexandria"
    two = parse_script([{**base, "visual_prompt": ["a", "b"]}]).scenes[0]
    assert two.visual_prompt == ["a", "b"]
    for bad in ("  ", ["a", 3], 5):
        with pytest.raises(ScriptError, match="visual_prompt"):
            parse_script([{**base, "visual_prompt": bad}])
    hints, problems = parse_visual({"prompt": "  scribes   at work "}, "s01")
    assert hints.prompts == ["scribes at work"] and not problems


def test_sfx_duck_flag_is_parsed_and_defaults_come_from_the_asset():
    base = {"id": "s01", "text": "نص", "mood": "calm", "pause_after": 1}
    cue = parse_script([{**base, "sfx": [{"name": "whoosh", "duck": False}, "impact"]}]).scenes[0].sfx
    assert cue[0].duck is False and cue[1].duck is None
    assert "duck" not in cue[1].to_dict() and cue[0].to_dict()["duck"] is False
    with pytest.raises(ScriptError, match="true or false"):
        parse_script([{**base, "sfx": [{"name": "whoosh", "duck": "no"}]}])
    assert PLACEHOLDERS["tension"].defaults.duck is False and PLACEHOLDERS["whoosh"].defaults.duck is True


# ---------------------------------------------------------------------------- SFX ducking
def test_sfx_envelope_is_open_in_pauses_and_lowered_under_speech():
    cfg = DuckingConfig()
    pts = build_sfx_envelope([SpeechRegion(2.0, 5.0), SpeechRegion(9.0, 10.0)], 12.0, cfg)
    assert gain_at(pts, 1.0) == 0.0 and gain_at(pts, 7.0) == 0.0 and gain_at(pts, 11.0) == 0.0
    assert gain_at(pts, 2.0) == cfg.sfx_ducked_db == -8.0 and gain_at(pts, 4.99) == -8.0
    assert -8.0 < gain_at(pts, 1.93) < 0.0                     # look-ahead ramp
    assert gain_at(pts, 5.0 + cfg.sfx_release) == 0.0          # an impact right after the line keeps its punch


def test_premix_graph_puts_only_duckable_sfx_on_the_bus(tmp_path):
    cfg = build_config()
    events = [SfxEvent("whoosh", tmp_path / "w.wav", 1.0, -5, 1.9, "s1"),
              SfxEvent("impact", tmp_path / "i.wav", 4.0, -2, 5.0, "s1"),
              SfxEvent("tension", tmp_path / "t.wav", 0.0, -13, 10.0, "s1", duck=False)]
    plan = MixPlan(tmp_path / "v.wav", 12.0, sfx=events, sfx_envelope=[(0.0, 0.0), (2.0, -8.0), (12.0, -8.0)])
    _, graph = build_premix_graph(plan, cfg)
    assert "[sfx0][sfx1]amix=inputs=2:duration=longest" in graph and "[sfxbus]" in graph
    assert graph.rstrip().endswith("[voice][sfx2][sfxbus]amix=inputs=3:duration=first:dropout_transition=0:"
                                   "normalize=0[mix]")
    plan.sfx_envelope = []
    _, graph = build_premix_graph(plan, cfg)
    assert "sfxbus" not in graph and "[voice][sfx0][sfx1][sfx2]amix=inputs=4" in graph


def _write_mono(path, samples):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


@needs_ffmpeg
def test_sfx_are_really_lowered_under_narration(tmp_path):
    duration = 5.0
    _write_mono(tmp_path / "voice.wav", np.zeros(int(duration * SR)))
    t = np.arange(int(duration * SR)) / SR
    _write_mono(tmp_path / "tone.wav", 0.1 * np.sin(2 * np.pi * 440 * t))
    cfg = build_config({"master": {"channels": 1}})
    envelope = build_sfx_envelope([SpeechRegion(2.0, 3.5)], duration, cfg.ducking)
    plan = MixPlan(tmp_path / "voice.wav", duration, sfx_envelope=envelope,
                   sfx=[SfxEvent("tone", tmp_path / "tone.wav", 0.0, 0.0, duration, "s1")])
    y = np.frombuffer(decode_pcm(render_premix(plan, cfg, tmp_path / "p.wav", tmp_path), SR, 1), "<f4")

    def level(at):
        window = y[int((at - 0.1) * SR): int((at + 0.1) * SR)].astype(np.float64)
        return 20 * np.log10(np.sqrt(np.mean(window ** 2)))

    assert abs((level(2.75) - level(1.0)) - cfg.ducking.sfx_ducked_db) < 0.6
    assert abs(level(4.5) - level(1.0)) < 0.3


# ---------------------------------------------------------------------------- sound design
@pytest.mark.parametrize("name", ["whoosh", "impact", "riser", "tension", "shimmer", "heartbeat"])
def test_sounds_are_deterministic_stereo_and_clean(name):
    x = synth.SOUNDS[name]()
    assert x.ndim == 2 and x.shape[1] == 2 and x.shape[0] > SR
    assert np.isfinite(x).all() and 0.1 < np.abs(x).max() <= 1.0
    assert np.array_equal(x, synth.SOUNDS[name]())
    assert np.abs(x[-64:]).max() < 0.02                        # ends in silence: no click when it stops


def _envelope(x, window=0.05):
    m = x.mean(axis=1)
    w = int(window * SR)
    k = len(m) // w
    return np.sqrt((m[:k * w].reshape(k, w) ** 2).mean(axis=1))


def test_sounds_have_their_designed_shape():
    whoosh = _envelope(synth.whoosh())
    assert 0.8 <= whoosh.argmax() * 0.05 <= 1.2                # peaks where the cue offset expects it
    riser = _envelope(synth.riser())
    assert riser[-10:].mean() > 20 * riser[:10].mean()         # builds up into its anchor
    boom = synth.impact().mean(axis=1)[:SR]
    spectrum = np.abs(np.fft.rfft(boom)) ** 2
    freqs = np.fft.rfftfreq(len(boom), 1 / SR)
    assert spectrum[freqs < 150].sum() / spectrum.sum() > 0.8  # a deep, sub-bass boom


def test_wav_writer_is_24_bit_stereo(tmp_path):
    path = tmp_path / "x.wav"
    synth.write_wav(path, synth.whoosh())
    with wave.open(str(path)) as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (2, 3, SR)
        assert wf.getnframes() == len(synth.whoosh())


# ---------------------------------------------------------------------------- fonts
def test_bundled_fonts_match_the_config():
    cfg = build_video_config()
    assert cfg.captions.font == "Cairo" and cfg.cards.font == "Alexandria"
    fonts = ROOT / "assets" / "fonts"
    for family in ("Cairo", "Alexandria"):
        for style in ("Regular", "Bold"):
            name = ImageFont.truetype(str(fonts / f"{family}-{style}.ttf"), 20).getname()
            assert name == (family, style)
    assert not list(fonts.glob("Noto*"))
    assert "SIL OPEN FONT LICENSE" in (fonts / "OFL.txt").read_text(encoding="utf-8").upper()
