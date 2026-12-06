"""Real CC0 audio assets (with the synthesiser as fallback) and the external voiceover mode."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from docuforge.audio import AudioEngine, build_config, parse_script
from docuforge.audio import engine as engine_mod
from docuforge.audio.alignment import RecognizedWord, tokenize_script
from docuforge.audio.assets import AssetLibrary
from docuforge.audio.external import build_external_timeline, quiet_threshold_db, split_voiceover
from docuforge.audio.pcm import load_mono
from docuforge.audio.state import StateStore
from docuforge.core.ffmpeg import probe_audio

from .conftest import needs_ffmpeg

REPO_ASSETS = Path(__file__).resolve().parents[1] / "assets"
SR = 48000
WORD, GAP = 0.22, 0.06
SCENE_PAUSES = (0.9, 0.5, 1.6)     # the "speaker's" pauses, deliberately not the script's pause_after


def _write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _narration(path: Path, scenes: list[dict], lead: float = 0.6, tail: float = 0.8):
    """One tone burst per word, short gaps inside a scene, longer pauses between scenes.
    Returns per-scene (speech_start, speech_end) and per-word (start, end) in file seconds."""
    chunks = [np.zeros(int(lead * SR), dtype=np.float32)]
    t, spans, words = lead, [], []
    for i, scene in enumerate(scenes):
        tokens = tokenize_script(scene["text"])
        start = t
        for k, _token in enumerate(tokens):
            n = int(WORD * SR)
            tt = np.arange(n) / SR
            burst = 0.5 * np.sin(2 * math.pi * (180 + 30 * (k % 5)) * tt) * np.hanning(n)
            chunks.append(burst.astype(np.float32))
            words.append((t, t + WORD))
            t += WORD
            if k + 1 < len(tokens):
                chunks.append(np.zeros(int(GAP * SR), dtype=np.float32))
                t += GAP
        spans.append((start, t))
        pause = SCENE_PAUSES[i] if i < len(SCENE_PAUSES) else tail
        chunks.append(np.zeros(int(pause * SR), dtype=np.float32))
        t += pause
    _write_wav(path, np.concatenate(chunks))
    return spans, words


class FakeWhisper:
    """Stands in for faster-whisper: 'hears' every burst as the next script word, with the
    edges 0.12 s late like a sloppy real model, so the pause snapping is exercised."""

    tokens: list[str] = []
    calls = 0

    def __init__(self, cfg=None):
        self.available = True
        self.load_error = None
        self.load_seconds = 0.0
        self.label = "fake-whisper"

    def fingerprint_part(self) -> dict:
        return {"fake": 1}

    def transcribe(self, wav_path, prompt):
        type(self).calls += 1
        x = load_mono(Path(wav_path), 16000)
        block = 160
        loud = np.abs(x[: len(x) // block * block]).reshape(-1, block).max(axis=1) > 0.05
        edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
        bursts = [(a * block / 16000, b * block / 16000) for a, b in zip(edges[::2], edges[1::2])]
        words = [RecognizedWord(tok, s + 0.12, e + 0.12, 0.9) for tok, (s, e) in zip(type(self).tokens, bursts)]
        return words, " ".join(type(self).tokens)


def _all_tokens(scenes):
    return [t for s in scenes for t in tokenize_script(s["text"])]


# --------------------------------------------------------------------------- shipped assets

@needs_ffmpeg
@pytest.mark.parametrize("kind,name,file,min_s,max_s", [
    ("sfx", "whoosh", "whoosh.ogg", 1.2, 2.0),
    ("sfx", "boom", "boom.ogg", 2.0, 6.0),
    ("sfx", "impact", "boom.ogg", 2.0, 6.0),      # alias: the built-in name uses the real recording
    ("sfx", "tension", "tension.ogg", 8.0, 14.0),
    ("music", "doc_drone", "doc_drone.ogg", 30.0, 120.0),
])
def test_shipped_cc0_assets_are_preferred(kind, name, file, min_s, max_s):
    path, origin = AssetLibrary(REPO_ASSETS).resolve(kind, name)
    assert origin == "user" and path.name == file
    info = probe_audio(path)
    assert info.sample_rate == 48000 and info.channels == 2 and min_s <= info.duration <= max_s
    credits = (REPO_ASSETS / "AUDIO_CREDITS.md").read_text(encoding="utf-8")
    assert f"{kind}/{file}" in credits and "CC0" in credits


@needs_ffmpeg
def test_shipped_whoosh_peaks_at_one_second():
    x = load_mono(REPO_ASSETS / "sfx" / "whoosh.ogg", SR)
    env = np.convolve(np.abs(x), np.ones(2400) / 2400, mode="same")
    assert 0.8 <= np.argmax(env) / SR <= 1.15          # the built-in placement assumes this
    assert 20 * np.log10(np.abs(x).max()) <= -2.5      # headroom like the placeholders


def test_user_files_alias_and_placeholder_fallback(tmp_path, monkeypatch):
    lib = AssetLibrary(tmp_path)
    (tmp_path / "sfx").mkdir()
    monkeypatch.setattr(AssetLibrary, "ensure_placeholder", lambda self, name, force=False: Path(f"synth/{name}.wav"))
    assert lib.resolve("sfx", "impact") == (Path("synth/impact.wav"), "placeholder")
    assert lib.resolve("sfx", "boom") == (Path("synth/boom.wav"), "placeholder")
    boom = _write_wav(tmp_path / "sfx" / "boom.wav", np.zeros(4800))
    assert lib.resolve("sfx", "impact") == (boom, "user")            # alias
    impact = _write_wav(tmp_path / "sfx" / "impact.wav", np.zeros(4800))
    assert lib.resolve("sfx", "impact") == (impact, "user")          # own name wins
    assert lib.resolve("sfx", "boom") == (boom, "user")
    assert lib.resolve("sfx", "whoosh") == (Path("synth/whoosh.wav"), "placeholder")
    assert lib.resolve("sfx", "nothing") == (None, "missing")
    assert lib.sfx_defaults("impact").at == "end" and lib.sfx_defaults("boom").at == "start"


# --------------------------------------------------------------------------- external voiceover

def test_config_external_mode():
    with pytest.raises(ValueError, match="--voiceover"):
        build_config({"voice": {"provider": "external"}})
    cfg = build_config({"voiceover": "narration.wav"})
    assert cfg.voice.provider == "external" and cfg.voiceover == "narration.wav"
    with pytest.raises(ValueError, match="file path"):
        build_config({"voiceover": 5})


def test_cli_voiceover_flag(tmp_path):
    from docuforge.cli import _build_parser, _cli_overrides

    args = _build_parser().parse_args(["audio", "build", "s.json", "--voiceover", "vo.mp3"])
    assert _cli_overrides(args)["voiceover"] == "vo.mp3"
    full = _build_parser().parse_args(["build", "s.json", "--voiceover", "vo.wav"])
    assert full.voiceover == Path("vo.wav")


def test_quiet_threshold_adapts_to_room_tone():
    clean = np.array([-120.0] * 50 + [-6.0] * 50)
    noisy = np.array([-40.0] * 50 + [-6.0] * 50)
    assert quiet_threshold_db(clean, -45.0) == -45.0
    assert -33.0 <= quiet_threshold_db(noisy, -45.0) <= -31.0


def _split(tmp_path, demo_scenes, aligner):
    voice = tmp_path / "narration.wav"
    spans, _ = _narration(voice, demo_scenes)
    script = parse_script(demo_scenes)
    cfg = build_config({"voiceover": str(voice), "music": None})
    for d in ("scenes", "work"):
        (tmp_path / d).mkdir(exist_ok=True)
    degradations: list[str] = []
    split = split_voiceover(voice, script.scenes, cfg, tmp_path / "scenes", tmp_path / "work",
                            StateStore(tmp_path / "state.json"), aligner, degradations)
    timeline = build_external_timeline(script.scenes, split.audios, cfg)
    # programme time = file time shifted so the first word lands on intro_padding
    shift = cfg.intro_padding - spans[0][0]
    return split, timeline, spans, shift, degradations, cfg


@needs_ffmpeg
@pytest.mark.parametrize("use_whisper", [True, False])
def test_split_finds_scenes_at_the_real_pauses(tmp_path, demo_scenes, use_whisper):
    FakeWhisper.tokens, FakeWhisper.calls = _all_tokens(demo_scenes), 0
    split, timeline, spans, shift, degradations, cfg = _split(
        tmp_path, demo_scenes, FakeWhisper() if use_whisper else None)
    assert degradations == []
    sr = timeline.sample_rate
    for slot, (start, end) in zip(timeline.slots, spans):
        assert abs(slot.speech_start / sr - (start + shift)) < 0.03
        assert abs(slot.speech_end / sr - (end + shift)) < 0.03
    for slot, pause in zip(timeline.slots, SCENE_PAUSES):
        assert abs(slot.pause_after - pause) < 0.04             # the speaker's pause, not the script's
    assert timeline.total_samples % 1600 == 0                    # whole 30 fps frames
    stems = sum(a.samples for a in split.audios.values())
    assert timeline.total_samples >= stems + round(cfg.outro_padding * sr)
    source = "whisper" if use_whisper else "estimated"
    assert split.info["scene_split"] == source
    for scene in demo_scenes:
        timing = split.timings[scene["id"]]
        assert timing.source == source and len(timing.words) == len(tokenize_script(scene["text"]))
        starts = [w["start"] for w in timing.words]
        assert starts == sorted(starts) and starts[0] >= 0
        if use_whisper:
            assert timing.match_ratio == 1.0


@needs_ffmpeg
def test_split_reuses_the_transcription_checkpoint(tmp_path, demo_scenes):
    FakeWhisper.tokens, FakeWhisper.calls = _all_tokens(demo_scenes), 0
    _split(tmp_path, demo_scenes, FakeWhisper())
    _split(tmp_path, demo_scenes, FakeWhisper())
    assert FakeWhisper.calls == 1


@needs_ffmpeg
def test_split_rejects_silence_and_missing_files(tmp_path, demo_scenes):
    from docuforge.audio.external import ExternalVoiceoverError

    script = parse_script(demo_scenes)
    cfg = build_config({"music": None})
    state = StateStore(tmp_path / "state.json")
    with pytest.raises(ExternalVoiceoverError, match="not found"):
        split_voiceover(tmp_path / "nope.wav", script.scenes, cfg, tmp_path, tmp_path, state, None, [])
    silent = _write_wav(tmp_path / "silent.wav", np.zeros(SR * 3))
    with pytest.raises(ExternalVoiceoverError, match="silent"):
        split_voiceover(silent, script.scenes, cfg, tmp_path, tmp_path, state, None, [])


@needs_ffmpeg
def test_engine_with_external_voiceover(tmp_path, asset_root, demo_scenes, monkeypatch):
    voice = tmp_path / "narration.mp3"
    wav = tmp_path / "narration_src.wav"
    spans, _ = _narration(wav, demo_scenes)
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-ac", "2", "-ar", "44100", str(voice)], check=True)
    FakeWhisper.tokens, FakeWhisper.calls = _all_tokens(demo_scenes), 0
    monkeypatch.setattr(engine_mod, "WhisperAligner", FakeWhisper)

    def no_tts(*_a, **_k):
        raise AssertionError("TTS must not be used with an external voiceover")

    monkeypatch.setattr(engine_mod, "create_provider", no_tts)
    cfg = build_config({"voiceover": str(voice)})
    result = AudioEngine(tmp_path / "proj", cfg, assets=AssetLibrary(asset_root)).run(parse_script(demo_scenes))
    assert result.degradations == []
    ts = json.loads(result.timestamps_path.read_text(encoding="utf-8"))
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert ts["narration"] == {"source": "external", "file": "narration.mp3", "scene_split": "whisper"}
    assert report["narration"]["source"] == "external" and report["status"] == "ok"
    shift = cfg.intro_padding - spans[0][0]
    for scene, (start, end) in zip(ts["scenes"], spans):
        assert abs(scene["speech_start"] - (start + shift)) < 0.04
        assert abs(scene["speech_end"] - (end + shift)) < 0.04
        assert scene["timing_source"] == "whisper" and scene["voice"]["provider"] == "external"
        assert scene["words"][0]["start"] >= scene["segment_start"] - 1e-6
    assert [round(s["pause_after"], 1) for s in ts["scenes"][:3]] == list(SCENE_PAUSES)
    impact = ts["scenes"][2]["sfx"][0]
    assert impact["name"] == "impact" and abs(impact["start"] - (ts["scenes"][2]["speech_end"] + 0.1)) < 0.01
    assert abs(probe_audio(result.master_path).duration - ts["audio"]["duration"]) < 0.01
    assert FakeWhisper.calls == 1


class CollapsedWhisper(FakeWhisper):
    """Hears every word at the same instant (a model that lost the plot)."""

    def transcribe(self, wav_path, prompt):
        type(self).calls += 1
        return [RecognizedWord(tok, 1.0, 1.01, 0.5) for tok in type(self).tokens], ""


@needs_ffmpeg
def test_split_falls_back_when_whisper_cannot_place_scenes(tmp_path, demo_scenes):
    CollapsedWhisper.tokens = _all_tokens(demo_scenes)
    split, timeline, spans, shift, degradations, _cfg = _split(tmp_path, demo_scenes, CollapsedWhisper())
    assert split.info["scene_split"] == "estimated" and any("every scene" in d for d in degradations)
    sr = timeline.sample_rate
    for slot, (start, _end) in zip(timeline.slots, spans):
        assert abs(slot.speech_start / sr - (start + shift)) < 0.03
