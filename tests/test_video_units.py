"""Fast, FFmpeg-free unit tests of the visual engine's planning logic."""

import os
from fractions import Fraction
from pathlib import Path

import pytest

from docuforge.core.env import load_dotenv, parse_dotenv
from docuforge.video.config import build_video_config
from docuforge.video.motion import ease, plan_move
from docuforge.video.overlays import (RLM, Caption, ass_color, ass_time, build_captions, caption_text, chunk_words,
                                      escape, split_lines)
from docuforge.video.providers.base import Shot
from docuforge.video.providers.local import scene_files
from docuforge.video.render import plan_track, scrim_mask
from docuforge.video.timeline import VideoTimeline, VisualHints, VScene, Word, parse_visual


def _words(text: str, start: float = 0.0, dur: float = 0.3, gap: float = 0.05, pauses: dict | None = None):
    out, t = [], start
    for i, w in enumerate(text.split()):
        t += (pauses or {}).get(i, 0.0)
        out.append(Word(w, t, t + dur))
        t += dur + gap
    return out


def test_ass_colours_times_and_escaping():
    assert ass_color("#062C29") == "&H00292C06" and ass_color("#C9E94D", 0x80) == "&H804DE9C9"
    assert ass_time(0) == "0:00:00.00" and ass_time(3725.456) == "1:02:05.46"
    assert escape("a{\\b}c") == "a(∖b)c"


def test_chunks_break_at_punctuation_and_pauses():
    words = _words("قبل أكثر من ألفي عام، على شاطئ البحر المتوسط، وُلد حلمٌ جريء: أن تُجمع معارف العالم كلها",
                   pauses={9: 0.8})
    chunks = chunk_words(words, line_chars=20, max_lines=2, max_duration=6.0)
    assert sum(len(c) for c in chunks) == len(words)
    assert all(sum(len(w.text) + 1 for w in c) - 1 <= 40 for c in chunks)
    assert chunks[0][-1].text.endswith("،")                     # natural break after the comma
    assert any(c[0].text == words[9].text for c in chunks)       # the long pause starts a new phrase


def test_lines_are_balanced():
    words = _words("واليوم تقف مكتبة الإسكندرية الجديدة على الشاطئ نفسه")
    lines = split_lines(words, line_chars=30, max_lines=2)
    assert len(lines) == 2
    lengths = [sum(len(words[k].text) + 1 for k in idx) for idx in lines]
    assert abs(lengths[0] - lengths[1]) <= 12


def test_captions_never_overlap_and_highlight_is_rtl():
    scene = _scene("s01", 0, 0.0, 10.0, _words("كلمة " * 30, start=1.0))
    caps = build_captions([scene], 20, 2, 4.0, 0.8, programme_end=12.0)
    for a, b in zip(caps, caps[1:]):
        assert a.end <= b.start and a.end - a.start >= 0.05
    cap = Caption(0, 1, _words("هذه جملةٌ، تجريبية."), [[0, 1, 2]])
    text = caption_text(cap, 1, "#C9E94D", "#FFFFFF")
    assert text.startswith(RLM) and "{\\c&H4DE9C9&}جملةٌ،{\\c&HFFFFFF&}" in text
    assert text.endswith("تجريبية")                              # trailing period dropped


def test_visual_hints_are_validated_softly():
    hints, problems = parse_visual({"file": "a.jpg", "motion": "zoom_in", "focus": [0.2, 1.4],
                                    "card": {"type": "date", "text": "٢٨٨ ق.م"}, "bogus": 1}, "s01")
    assert hints.files == ["a.jpg"] and hints.motion == "zoom_in" and hints.focus == (0.2, 1.0)
    assert hints.cards[0].type == "date" and any("bogus" in p for p in problems)
    hints, problems = parse_visual({"motion": "spin", "card": {"text": ""}}, "s02")
    assert hints.motion == "auto" and not hints.cards and len(problems) == 2


@pytest.mark.parametrize("size", [(4000, 3000), (1920, 1080), (800, 2000), (6000, 1500)])
@pytest.mark.parametrize("canvas", [(1920, 1080), (1080, 1920)])
@pytest.mark.parametrize("motion", ["auto", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up",
                                    "pan_down", "static", "drift"])
def test_camera_stays_inside_the_image(size, canvas, motion):
    W, H = canvas
    start, end, chosen = plan_move(motion, size[0], size[1], W, H, 0.12, 0.10, (0.5, 0.4), index=3)
    s = max(W / size[0], H / size[1])
    cw, ch = size[0] * s, size[1] * s
    for cam in (start, end):
        assert cam.z >= 1.0
        assert W / (2 * cam.z) - 1e-6 <= cam.cx <= cw - W / (2 * cam.z) + 1e-6
        assert H / (2 * cam.z) - 1e-6 <= cam.cy <= ch - H / (2 * cam.z) + 1e-6
    if motion == "auto" and canvas == (1080, 1920) and size[0] > size[1]:
        assert chosen.startswith("pan_")                         # landscape still in a vertical frame: pan


def test_easing_is_monotonic():
    for kind in ("linear", "gentle", "ease_in_out"):
        values = [ease(i / 50, kind) for i in range(51)]
        assert values[0] == 0 and abs(values[-1] - 1) < 1e-9
        assert all(b >= a for a, b in zip(values, values[1:]))


def _scene(sid, index, start, end, words=None, frame_start=0, frame_end=0, visual=None):
    return VScene(sid, index, "", "neutral", start, end, start, end, words or [], visual or VisualHints(),
                  frame_start, frame_end)


def test_track_covers_every_frame_with_at_most_two_layers():
    fps = Fraction(30)
    scenes, bounds = [], [0, 300, 420, 900]
    for i in range(3):
        words = _words("أ " * 20, start=bounds[i] / 30 + 0.1, dur=0.25, gap=0.1)
        scenes.append(_scene(f"s{i}", i, bounds[i] / 30, bounds[i + 1] / 30, words, bounds[i], bounds[i + 1]))
    scenes[2].visual.transition = "dip"
    tl = VideoTimeline(Path("."), "", "", fps, 30.0, 1440000, 48000, 900, True, Path("a.wav"), scenes)
    still = Shot("image", "local", Path("x.jpg"), identity="x")
    shots = {"s0": [still, still], "s1": [Shot("procedural", "procedural", style="grid", identity="p")],
             "s2": [still, still, still]}
    entries = plan_track(tl, shots, build_video_config())
    for g in range(900):
        active = [e for e in entries if e.g0 <= g < e.g1]
        assert 1 <= len(active) <= 2, g
    first_of = {e.scene_id: e for e in reversed(entries)}
    assert first_of["s1"].g0 + first_of["s1"].t_in == 300 and first_of["s1"].t_in == 24   # 0.8 s dissolve
    assert first_of["s2"].kind_in == "dip"
    assert entries[0].g0 == 0 and entries[0].t_in == 0 and entries[-1].g1 == 900
    assert len([e for e in entries if e.scene_id == "s2"]) == 3


def test_scene_files_natural_order(tmp_path):
    for name in ("s01_10.jpg", "s01.png", "s01_2.mp4", "s010.jpg", "notes.txt", "s01-3.webp"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "s01").mkdir()
    (tmp_path / "s01" / "b.jpg").write_bytes(b"x")
    names = [p.name for p in scene_files(tmp_path, "s01")]
    assert names == ["s01.png", "s01_2.mp4", "s01-3.webp", "s01_10.jpg", "b.jpg"]


def test_dotenv(tmp_path, monkeypatch):
    text = '# comment\nexport PEXELS_API_KEY="abc 123"\nEMPTY=\nX=1 # trailing\nbad line\n'
    assert parse_dotenv(text) == {"PEXELS_API_KEY": "abc 123", "EMPTY": "", "X": "1"}
    env = tmp_path / ".env"
    env.write_text(text, encoding="utf-8")
    monkeypatch.setenv("X", "keep")
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    loaded = load_dotenv([env])
    assert "X" not in loaded and "PEXELS_API_KEY" in loaded           # real environment wins
    assert os.environ["X"] == "keep" and os.environ["PEXELS_API_KEY"] == "abc 123"


def test_config_rejects_typos_and_bad_values():
    with pytest.raises(ValueError, match="Unknown video config key: captions.colour"):
        build_video_config({"captions": {"colour": "#fff"}})
    with pytest.raises(ValueError):
        build_video_config({"formats": ["square"]})
    with pytest.raises(ValueError):
        build_video_config({"captions": {"highlight_color": "lime"}})
    cfg = build_video_config({"formats": "landscape,vertical", "providers": {"order": ["local"]}})
    assert cfg.formats == ["landscape", "vertical"] and cfg.providers.order[-1] == "procedural"
    assert cfg.size("vertical") == (1080, 1920)


@pytest.mark.parametrize("fmt,canvas", [("landscape", (320, 180)), ("vertical", (180, 320))])
def test_caption_scrim_darkens_only_the_caption_area(fmt, canvas):
    W, H = canvas
    mask = scrim_mask(build_video_config(), fmt, canvas)
    column = [mask.getpixel((W // 2, y)) for y in range(H)]
    assert column[0] == 0 and column[-1] == round(255 * 0.45)
    assert all(b >= a for a, b in zip(column, column[1:]))           # smooth ramp, no bands
    caption_line = int(H * (1 - (0.25 if fmt == "vertical" else 0.075))) - 2
    assert column[caption_line] == column[-1]                          # fully under the text
    assert scrim_mask(build_video_config({"captions": {"scrim": 0}}), fmt, canvas) is None
    assert scrim_mask(build_video_config({"captions": {"box": True}}), fmt, canvas) is None
    assert scrim_mask(build_video_config({"captions": {"mode": "off"}}), fmt, canvas) is None


def test_plate_cache_is_safe_under_parallel_segments(tmp_path):
    """Neighbouring segments rendered by different workers open the same plate at once."""
    from concurrent.futures import ThreadPoolExecutor

    from docuforge.video.procedural import cached_plate
    with ThreadPoolExecutor(8) as pool:
        plates = list(pool.map(lambda _: cached_plate(tmp_path, 160, 90, "grid", 7, "#062C29", "#C9E94D"),
                               range(16)))
    assert len({p.tobytes() for p in plates}) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["plate_v1_grid_7_160x90_062C29_C9E94D.png"]
