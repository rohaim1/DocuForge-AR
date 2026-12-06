"""End-to-end visual engine runs on a small canvas: exact A/V duration, codecs, resume,
local visuals, corrupt-file / decode-failure fallbacks, and the optional Pexels provider
against a local fake API (no network)."""

import json
import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from docuforge.audio import AudioEngine, build_config, parse_script
from docuforge.audio.assets import AssetLibrary
from docuforge.core.ffmpeg import probe_json
from docuforge.video import VideoEngine
from docuforge.video import render as render_mod
from docuforge.video.motion import SourceError
from docuforge.video.providers import LocalProvider, PexelsProvider, ProceduralProvider

from .conftest import ToneTTSProvider, needs_ffmpeg

pytestmark = needs_ffmpeg

SMALL = {
    "landscape_size": [320, 180], "vertical_size": [180, 320],
    "encoder": {"preset": "ultrafast", "crf": 32}, "preview": {"enabled": False},
    "grade": {"grain": 2}, "workers": 2,
}


@pytest.fixture(scope="module")
def audio_project(tmp_path_factory, demo_scenes_module, asset_root):
    root = tmp_path_factory.mktemp("audio")
    cfg = build_config({"voice": {"provider": "tone"}, "whisper": {"enabled": False}})
    script = parse_script({"title": "اختبار المحرك البصري", "scenes": demo_scenes_module})
    AudioEngine(root / "proj", cfg, provider=ToneTTSProvider(), assets=AssetLibrary(asset_root)).run(script)
    return root / "proj"


@pytest.fixture(scope="module")
def demo_scenes_module():
    scenes = [
        {"id": "s01", "text": "قبل أكثر من ألفي عام وُلد حلمٌ جريء", "mood": "mysterious", "pause_after": 1.2,
         "sfx": [], "visual": {"card": {"type": "date", "text": "288 ق.م", "subtitle": "التأسيس"}}},
        {"id": "s02", "text": "هنا في الإسكندرية كانت السفن تفتش", "mood": "informative", "pause_after": 0.6,
         "sfx": [], "visual": {"card": {"type": "location", "text": "الميناء"}, "query": "ancient harbor"}},
        {"id": "s03", "text": "لكن الحرائق والحروب توالت عليها", "mood": "dramatic", "pause_after": 2.0,
         "sfx": [], "visual": {"transition": "dip", "query": "fire"}},
        {"id": "s04", "text": "واليوم تعود المكتبة من جديد", "mood": "hopeful", "pause_after": 1.0, "sfx": [],
         "visual": {"card": {"type": "title", "text": "الخاتمة"}}},
    ]
    return scenes


@pytest.fixture
def project(tmp_path, audio_project):
    dst = tmp_path / "proj"
    shutil.copytree(audio_project, dst)
    return dst


def _engine(project, extra=None, providers=None, **kw):
    if providers is None:
        providers = [LocalProvider(), ProceduralProvider()]
    return VideoEngine(project, [SMALL, extra or {}], providers=providers, **kw)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def test_end_to_end_exact_duration_and_codecs(project):
    result = _engine(project, {"formats": ["landscape", "vertical"],
                               "preview": {"enabled": True, "height": 90}}).run()
    assert result.report["status"] == "ok" and result.degradations == []
    master = probe_json(project / "output" / "master_audio.wav", "-show_entries", "stream=duration_ts,sample_rate")
    samples = master["streams"][0]["duration_ts"]
    frames = samples * 30 // 48000
    assert samples * 30 % 48000 == 0                                   # Phase 1 master is frame-aligned
    for fmt, size in (("landscape", (320, 180)), ("vertical", (180, 320))):
        info = probe_json(result.outputs[fmt])
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        assert (v["codec_name"], a["codec_name"]) == ("h264", "aac")
        assert (v["width"], v["height"]) == size and v["r_frame_rate"] == "30/1"
        assert int(v["nb_frames"]) == frames
        assert float(v["duration"]) == pytest.approx(samples / 48000, abs=1e-6)
        assert float(a["duration"]) == pytest.approx(samples / 48000, abs=1e-6)
        checks = {c["name"]: c["ok"] for c in result.report["formats"][fmt]["checks"]}
        assert all(checks.values()), checks
        preview = probe_json(result.previews[fmt])                     # compressed copy is exact too
        assert [float(s["duration"]) for s in preview["streams"]] == pytest.approx([samples / 48000] * 2, abs=1e-6)
    out = project / "output"
    srt = (out / "captions.srt").read_text(encoding="utf-8")
    assert "-->" in srt and "الإسكندرية" in srt
    ass = (out / "captions.ass").read_text(encoding="utf-8")
    assert "\\c&H4DE9C9&" in ass and "٢٨٨ ق.م" in ass and "‏" in ass   # highlight, digits, RTL mark
    report = json.loads((out / "video_report.json").read_text(encoding="utf-8"))
    assert [s["shots"][0]["kind"] for s in report["timeline"]["scenes"]] == ["procedural"] * 4


def test_resume_only_rerenders_what_changed(project, tmp_path):
    _engine(project).run()
    again = _engine(project).run()
    seg = again.report["formats"]["landscape"]["segments"]
    assert seg == {"total": 4, "rendered": 0, "from_checkpoint": 4}

    script = json.loads((project / "script.json").read_text(encoding="utf-8"))
    script["scenes"][1]["visual"]["card"]["text"] = "ميناء الإسكندرية"
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(script, ensure_ascii=False), encoding="utf-8")
    third = _engine(project, script_path=edited).run()
    assert third.report["formats"]["landscape"]["segments"]["rendered"] == 1   # only s02's segment

    seg_file = project / "work" / "video" / "landscape" / "segments" / "seg_0002.mp4"
    seg_file.write_bytes(seg_file.read_bytes()[:2000])                       # damage one segment
    fourth = _engine(project, script_path=edited).run()
    assert fourth.report["formats"]["landscape"]["segments"]["rendered"] == 1
    assert fourth.report["status"] == "ok"


def test_local_visuals_and_broken_files(project, tmp_path):
    visuals = tmp_path / "visuals"
    visuals.mkdir()
    Image.new("RGB", (800, 600), (180, 120, 60)).save(visuals / "s01.jpg")
    Image.new("RGB", (640, 640), (60, 120, 180)).save(visuals / "s01_2.png")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=480x270:r=25:d=1.5", "-pix_fmt", "yuv420p", str(visuals / "s02.mp4"))
    (visuals / "s03.jpg").write_bytes(b"not really a jpeg")
    result = _engine(project, visuals_dirs=[visuals]).run()
    shots = {s["id"]: s["shots"] for s in result.report["timeline"]["scenes"]}
    assert [s["kind"] for s in shots["s01"]] == ["image", "image"]
    assert shots["s02"][0]["kind"] == "video" and shots["s02"][0]["duration"] == pytest.approx(1.5, abs=0.05)
    assert shots["s03"][0]["kind"] == "procedural"
    assert any("s03" in d and "unusable" in d for d in result.degradations)
    assert result.report["status"] == "ok"


def test_decode_failure_mid_render_falls_back(project, tmp_path, monkeypatch):
    visuals = tmp_path / "v"
    visuals.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2", "-pix_fmt", "yuv420p", str(visuals / "s04.mp4"))

    class Exploding:
        def __init__(self, *a, **k):
            pass

        def frame(self, k):
            raise SourceError("simulated decoder crash")

        def close(self):
            pass

    monkeypatch.setattr(render_mod, "VideoSource", Exploding)
    result = _engine(project, visuals_dirs=[visuals]).run()
    assert result.report["status"] == "ok"
    assert any("[s04] visual failed while rendering" in d for d in result.degradations)
    shots = {s["id"]: s["shots"] for s in result.report["timeline"]["scenes"]}
    assert shots["s04"][0]["kind"] == "video"                 # resolved as video, rendered as fallback
    assert not list((project / "work").rglob("*.part.*"))      # the killed encoders left no temp files


# ----------------------------------------------------------------------------- Pexels (fake API)

class _FakePexels(SimpleHTTPRequestHandler):
    mode = "ok"
    requests: list[str] = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        type(self).requests.append(self.path)
        if self.path.startswith("/media/"):
            return super().do_GET()
        if self.mode == "error":
            self.send_error(500)
            return
        if self.mode == "unauthorized":
            self.send_error(401)
            return
        host = f"http://127.0.0.1:{self.server.server_address[1]}"
        if self.path.startswith("/videos/search"):
            body = {"videos": [{"id": 7, "duration": 6, "url": "https://www.pexels.com/video/7/",
                                "user": {"name": "Test Author", "url": "https://www.pexels.com/@t"},
                                "video_files": [{"link": f"{host}/media/clip.mp4", "width": 1920, "height": 1080,
                                                 "file_type": "video/mp4"}]}]}
        else:
            body = {"photos": [{"id": 9, "url": "https://www.pexels.com/photo/9/", "photographer": "P",
                                "src": {"original": f"{host}/media/photo.jpg?w=1"}}]}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def fake_pexels(tmp_path, monkeypatch):
    media = tmp_path / "srv"
    (media / "media").mkdir(parents=True)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=2", "-pix_fmt", "yuv420p", str(media / "media" / "clip.mp4"))
    Image.new("RGB", (1200, 800), (90, 90, 140)).save(media / "media" / "photo.jpg")
    _FakePexels.mode, _FakePexels.requests = "ok", []
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_FakePexels, directory=str(media)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, "127.0.0.1,localhost")
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _pexels_engine(project, base, mode="auto", key="test-key"):
    providers = [LocalProvider(), PexelsProvider(api_key=key, base_url=base), ProceduralProvider()]
    extra = {"providers": {"pexels": {"media": mode, "retries": 0, "timeout": 5}}}
    return _engine(project, extra, providers=providers)


def test_pexels_broll_is_downloaded_cached_and_credited(project, fake_pexels):
    result = _pexels_engine(project, fake_pexels).run()
    shots = {s["id"]: s["shots"] for s in result.report["timeline"]["scenes"]}
    assert shots["s02"][0]["origin"] == "pexels" and shots["s02"][0]["kind"] == "video"
    assert shots["s01"][0]["kind"] == "procedural"                      # no query -> no API call
    # the only clip is already used by s02, so s03 gets the photo (stock items are never repeated)
    assert (shots["s03"][0]["origin"], shots["s03"][0]["kind"]) == ("pexels", "image")
    credits = json.loads((project / "output" / "visual_credits.json").read_text(encoding="utf-8"))
    assert credits[0]["provider"] == "Pexels" and credits[0]["author"] == "Test Author"
    assert result.report["status"] == "ok"

    _FakePexels.requests = []
    _pexels_engine(project, fake_pexels).run()                           # cached: no network at all
    assert _FakePexels.requests == []


def test_pexels_failures_never_stop_the_render(project, fake_pexels):
    _FakePexels.mode = "error"
    result = _pexels_engine(project, fake_pexels).run()
    assert result.report["status"] == "ok"
    assert any("Pexels search failed" in d for d in result.degradations)
    assert all(s["shots"][0]["kind"] == "procedural" for s in result.report["timeline"]["scenes"])

    _FakePexels.mode, _FakePexels.requests = "unauthorized", []
    shutil.rmtree(project / "cache", ignore_errors=True)
    result = _pexels_engine(project, fake_pexels).run()
    assert result.report["status"] == "ok"
    assert len([r for r in _FakePexels.requests if "search" in r]) == 1      # bad key: disabled after one try

    result = _pexels_engine(project, fake_pexels, key="").run()             # no key at all
    assert result.report["providers"]["pexels"] == {"available": False, "reason": "PEXELS_API_KEY is not set"}
