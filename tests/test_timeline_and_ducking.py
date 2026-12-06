import re
from pathlib import Path

from docuforge.audio.config import DuckingConfig, build_config
from docuforge.audio.ducking import SpeechRegion, build_envelope, envelope_expression, gain_at, merge_regions
from docuforge.audio.script import parse_script
from docuforge.audio.voiceover import SceneAudio, build_timeline, frame_align_padding, frame_unit_samples


def _audio(scene_id, seconds, lead, trail, sr=48000):
    return SceneAudio(scene_id, Path(f"{scene_id}.wav"), Path("x"), int(seconds * sr), sr,
                      int(lead * sr), int(trail * sr))


def test_pause_after_is_exact_gap_between_audible_samples(demo_scenes):
    cfg = build_config({"intro_padding": 1.5, "outro_padding": 2.0, "frame_align_fps": 0})
    scenes = parse_script(demo_scenes).scenes
    audios = {
        "s01": _audio("s01", 3.0, 0.05, 0.10), "s02": _audio("s02", 2.0, 0.05, 0.10),
        "s03": _audio("s03", 2.5, 0.02, 0.08), "s04": _audio("s04", 1.5, 0.05, 0.10),
    }
    tl = build_timeline(scenes, audios, cfg)
    sr = tl.sample_rate
    assert tl.slots[0].speech_start == round(1.5 * sr)            # intro measured to first audible sample
    for scene, a, b in zip(scenes, tl.slots, tl.slots[1:]):
        assert b.speech_start - a.speech_end == round(scene.pause_after * sr)
        assert a.pause_end == b.speech_start
    last = tl.slots[-1]
    assert tl.total_samples - last.speech_end == round((1.0 + 2.0) * sr)  # last pause + outro
    assert sum(s.clip_samples + s.silence_after for s in tl.slots) + tl.silence_before == tl.total_samples


def test_programme_is_frame_aligned(demo_scenes):
    scenes = parse_script(demo_scenes).scenes
    audios = {s.id: _audio(s.id, 2.0 + i * 0.3337, 0.05, 0.10) for i, s in enumerate(scenes)}
    base = build_timeline(scenes, audios, build_config({"frame_align_fps": 0}))
    for fps, unit in ((30, 1600), (25, 1920), (24, 2000), (29.97, 8008)):
        tl = build_timeline(scenes, audios, build_config({"frame_align_fps": fps}))
        assert tl.total_samples % unit == 0
        assert 0 <= tl.total_samples - base.total_samples < unit       # only the outro grows
        assert [s.speech_start for s in tl.slots] == [s.speech_start for s in base.slots]
    assert frame_unit_samples(44100, 30) == 1470 and frame_align_padding(1600 * 7, 48000, 30) == 0


def test_pause_shorter_than_padding_never_overlaps(demo_scenes):
    demo_scenes[0]["pause_after"] = 0.0
    scenes = parse_script(demo_scenes).scenes
    audios = {s.id: _audio(s.id, 2.0, 0.05, 0.10) for s in scenes}
    tl = build_timeline(scenes, audios, build_config())
    assert tl.slots[0].silence_after == 0
    assert tl.slots[1].clip_start == tl.slots[0].clip_start + tl.slots[0].clip_samples


def test_short_gaps_stay_ducked():
    merged = merge_regions([SpeechRegion(1, 3), SpeechRegion(3.5, 5), SpeechRegion(8, 9)], min_gap=1.6)
    assert [(r.start, r.end) for r in merged] == [(1, 5), (8, 9)]


def test_envelope_shape():
    cfg = DuckingConfig(music_db=-10, ducked_db=-24, attack=0.5, release=1.0, min_gap=1.6)
    pts = build_envelope([SpeechRegion(2.0, 5.0), SpeechRegion(8.0, 10.0, swell_after_db=3.0)], 14.0, cfg)
    assert gain_at(pts, 1.0) == -10                       # intro: full music
    assert abs(gain_at(pts, 1.75) - (-17)) < 1e-9         # half-way through the look-ahead attack
    assert gain_at(pts, 2.0) == -24 and gain_at(pts, 4.9) == -24
    assert abs(gain_at(pts, 5.5) - (-17)) < 1e-9          # half-way through release
    assert gain_at(pts, 7.0) == -10                       # dramatic pause: music back up
    assert gain_at(pts, 12.0) == -7                       # mood swell after scene 2
    times = [t for t, _ in pts]
    assert times == sorted(times) and times[-1] == 14.0


def test_expression_is_flat_and_safe():
    pts = build_envelope([SpeechRegion(i * 4.0 + 1, i * 4.0 + 3) for i in range(300)], 1210.0, DuckingConfig())
    expr = envelope_expression(pts)
    assert "if(" not in expr                 # no nesting depth growth with scene count
    assert not re.search(r"\*-\d", expr)     # negative numbers are parenthesised
    assert 0 < expr.count("gte(") <= len(pts)  # one gated term per segment
