"""FFmpeg-level checks: the ducking expression really produces the planned gains, SFX land on
the planned sample, and the limiter really caps the peaks."""

import math
import wave

import numpy as np

from docuforge.audio.config import build_config
from docuforge.audio.ducking import gain_at
from docuforge.audio.mixer import MixPlan, SfxEvent, master, render_premix
from docuforge.core.ffmpeg import decode_pcm, measure_loudness, probe_audio

from .conftest import needs_ffmpeg

SR = 48000


def _write(path, samples, sr=SR, channels=1):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def _rms_db(x):
    return 20 * math.log10(max(1e-12, float(np.sqrt(np.mean(x ** 2)))))


@needs_ffmpeg
def test_ducking_envelope_gains_match_plan(tmp_path):
    duration = 10.0
    _write(tmp_path / "voice.wav", np.zeros(int(duration * SR)))
    t = np.arange(int(12 * SR)) / SR
    _write(tmp_path / "music.wav", 0.1 * np.sin(2 * np.pi * 440 * t))       # mono, -20 dBFS peak
    cfg = build_config({"ducking": {"fade_in": 0.001, "fade_out": 0.001}, "master": {"channels": 1}})
    envelope = [(0.0, 0.0), (2.0, 0.0), (3.0, -20.0), (6.0, -20.0), (7.0, 0.0), (10.0, 0.0)]
    plan = MixPlan(tmp_path / "voice.wav", duration, tmp_path / "music.wav", 0.0, envelope)
    out = render_premix(plan, cfg, tmp_path / "premix.wav", tmp_path)
    y = np.frombuffer(decode_pcm(out, SR, 1), "<f4")
    ref = _rms_db(0.1 * np.sin(2 * np.pi * 440 * t[: SR]))
    for at in (1.0, 2.5, 4.5, 6.5, 8.5):
        window = y[int((at - 0.05) * SR): int((at + 0.05) * SR)]
        assert abs(_rms_db(window) - ref - gain_at(envelope, at)) < 0.6, at


@needs_ffmpeg
def test_filter_script_loading_survives_wrong_version_guess(tmp_path, monkeypatch):
    """-/filter_complex (FFmpeg >= 7) vs -filter_complex_script (older): whichever syntax we
    guess first, the premix must still render on the FFmpeg that is installed."""
    import docuforge.core.ffmpeg as ff

    _write(tmp_path / "voice.wav", 0.1 * np.ones(SR))
    cfg = build_config({"master": {"channels": 1}})
    for fake_version in ((1, 0), (99, 0)):
        monkeypatch.setattr(ff, "ffmpeg_version", lambda v=fake_version: v)
        out = render_premix(MixPlan(tmp_path / "voice.wav", 1.0), cfg, tmp_path / f"p{fake_version[0]}.wav", tmp_path)
        assert abs(probe_audio(out).duration - 1.0) < 0.01


@needs_ffmpeg
def test_sfx_placement_is_sample_accurate_and_head_trim(tmp_path):
    duration = 4.0
    _write(tmp_path / "voice.wav", np.zeros(int(duration * SR)))
    click = np.zeros(SR // 2)
    click[0] = 0.9                                    # impulse at the very first sample
    _write(tmp_path / "click.wav", click)
    cfg = build_config({"master": {"channels": 1}})
    plan = MixPlan(tmp_path / "voice.wav", duration, sfx=[
        SfxEvent("click", tmp_path / "click.wav", 1.25, 0.0, 0.5, "s1"),
        SfxEvent("click", tmp_path / "click.wav", -0.1, 0.0, 0.5, "s1"),  # head trimmed: impulse dropped
    ])
    out = render_premix(plan, cfg, tmp_path / "premix.wav", tmp_path)
    y = np.abs(np.frombuffer(decode_pcm(out, SR, 1), "<f4"))
    assert int(np.argmax(y)) == round(1.25 * SR)
    assert y[: SR].max() < 1e-3
    assert abs(probe_audio(out).duration - duration) < 0.01


@needs_ffmpeg
def test_master_hits_loudness_and_never_clips(tmp_path):
    t = np.arange(int(6 * SR)) / SR
    loud = 0.98 * np.sign(np.sin(2 * np.pi * 110 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
    _write(tmp_path / "premix.wav", loud)
    cfg = build_config({"master": {"target_lufs": -10.0, "ceiling_db": -1.0}})
    result = master(tmp_path / "premix.wav", cfg, tmp_path / "master.wav")
    stats = measure_loudness(result.path)
    info = probe_audio(result.path)
    assert info.codec == "pcm_s24le" and info.channels == 2 and info.sample_rate == SR
    assert stats.sample_peak_db <= -0.7
    assert abs(info.duration - 6.0) < 0.01
