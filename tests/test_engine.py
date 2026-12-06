"""End-to-end engine runs with the fake 'tone' provider: outputs, checkpoint resume,
integrity checks and every graceful-fallback path."""

import json

import pytest

from docuforge.audio import AudioEngine, EngineError, build_config, parse_script
from docuforge.audio import engine as engine_mod
from docuforge.audio.alignment import WhisperAligner
from docuforge.audio.assets import AssetLibrary
from docuforge.audio.tts import TTSError, TTSProvider, available_providers, create_provider
from docuforge.core.ffmpeg import FFmpegError, probe_audio, probe_json

from .conftest import ToneTTSProvider, needs_ffmpeg

pytestmark = needs_ffmpeg


def _engine(tmp_path, asset_root, provider, **overrides):
    cfg = build_config({"voice": {"provider": "tone"}, "whisper": {"enabled": False}}, overrides)
    return AudioEngine(tmp_path / "proj", cfg, provider=provider, assets=AssetLibrary(asset_root))


def test_registry_is_pluggable():
    assert "tone" in available_providers() and "edge" in available_providers()
    assert isinstance(create_provider("tone"), TTSProvider)
    with pytest.raises(TTSError, match="Unknown TTS provider"):
        create_provider("does-not-exist")


def test_full_run_outputs(tmp_path, asset_root, tone_provider, demo_scenes):
    result = _engine(tmp_path, asset_root, tone_provider).run(parse_script(demo_scenes))
    assert result.degradations == []
    info = probe_audio(result.master_path)
    assert abs(info.duration - result.duration) < 0.05
    frames = probe_json(result.master_path, "-show_entries", "stream=duration_ts")["streams"][0]["duration_ts"]
    assert frames % 1600 == 0                                 # whole 30 fps video frames, sample-exact
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert all(c["ok"] for c in report["checks"] if c["fatal"])
    ts = json.loads(result.timestamps_path.read_text(encoding="utf-8"))
    assert [s["id"] for s in ts["scenes"]] == ["s01", "s02", "s03", "s04"]
    s1, s2 = ts["scenes"][0], ts["scenes"][1]
    assert abs((s2["speech_start"] - s1["speech_end"]) - 1.2) < 0.002     # exact dramatic pause
    assert s1["segment_start"] == 0.0 and ts["scenes"][-1]["segment_end"] == ts["audio"]["duration"]
    assert [w["word"] for w in s1["words"]] == s1["text"].split()
    assert all(s1["speech_start"] - 0.01 <= w["start"] <= s1["speech_end"] + 0.01 for w in s1["words"])
    assert s1["timing_source"] == "tts" and s1["sfx"][0]["name"] == "whoosh"
    assert ts["scenes"][2]["sfx"][0]["name"] == "impact"
    for name in ("engine.log", "errors.log"):
        assert (tmp_path / "proj" / "logs" / name).is_file()


def test_resume_reuses_checkpoints_and_detects_changes(tmp_path, asset_root, tone_provider, demo_scenes):
    engine = _engine(tmp_path, asset_root, tone_provider)
    engine.run(parse_script(demo_scenes))
    assert len(ToneTTSProvider.calls) == 4

    ToneTTSProvider.calls.clear()
    engine.run(parse_script(demo_scenes))
    assert ToneTTSProvider.calls == []                       # nothing re-rendered

    demo_scenes[1]["text"] += " جديدة"
    engine.run(parse_script(demo_scenes))
    assert ToneTTSProvider.calls == [demo_scenes[1]["text"]]  # only the edited scene

    ToneTTSProvider.calls.clear()
    stem = tmp_path / "proj" / "scenes" / "s03.wav"
    stem.write_bytes(stem.read_bytes()[:-1000])               # corrupt a finished stem
    engine.run(parse_script(demo_scenes))
    assert len(ToneTTSProvider.calls) == 1                     # integrity check caught it


class FlakyProvider(ToneTTSProvider):
    name = "flaky"
    fail_ids: set = set()

    def synthesize(self, text, voice, output_path):
        if any(text.startswith(p) for p in self.fail_ids):
            raise TTSError("simulated network outage")
        return super().synthesize(text, voice, output_path)


def test_tts_failure_keeps_finished_scenes(tmp_path, asset_root, demo_scenes):
    FlakyProvider.calls = []
    FlakyProvider.fail_ids = {"لكن"}                          # scene s03 fails
    engine = _engine(tmp_path, asset_root, FlakyProvider())
    with pytest.raises(EngineError, match="s03"):
        engine.run(parse_script(demo_scenes))
    state = json.loads((tmp_path / "proj" / "state.json").read_text(encoding="utf-8"))
    assert set(state["scenes"]) == {"s01", "s02", "s04"}
    FlakyProvider.calls = []
    FlakyProvider.fail_ids = set()
    engine.run(parse_script(demo_scenes))
    assert len(FlakyProvider.calls) == 1                       # resumed: only s03 rendered


def test_whisper_failure_falls_back_to_tts_timings(tmp_path, asset_root, tone_provider, demo_scenes, monkeypatch):
    def boom(self, wav_path, prompt):
        self.load_error = "RuntimeError: model download failed"
        raise RuntimeError("model download failed")
    monkeypatch.setattr(WhisperAligner, "transcribe", boom)
    cfg_whisper = {"whisper": {"enabled": True}}
    engine = AudioEngine(tmp_path / "proj", build_config({"voice": {"provider": "tone"}}, cfg_whisper),
                         provider=tone_provider, assets=AssetLibrary(asset_root))
    result = engine.run(parse_script(demo_scenes))
    ts = json.loads(result.timestamps_path.read_text(encoding="utf-8"))
    assert {s["timing_source"] for s in ts["scenes"]} == {"tts"}
    assert any("Whisper unavailable" in d for d in result.degradations)
    assert result.master_path.is_file()


def test_bad_assets_degrade_but_master_survives(tmp_path, asset_root, tone_provider, demo_scenes):
    lib = tmp_path / "lib"
    (lib / "sfx").mkdir(parents=True)
    (lib / "music").mkdir()
    (lib / "sfx" / "whoosh.wav").write_bytes(b"RIFF....garbage" * 50)
    (lib / "music" / "doc_drone.mp3").write_bytes(b"\x00" * 3000)
    demo_scenes[1]["sfx"] = ["no_such_sound"]
    cfg = build_config({"voice": {"provider": "tone"}, "whisper": {"enabled": False}})
    result = AudioEngine(tmp_path / "proj", cfg, provider=tone_provider, assets=AssetLibrary(lib)).run(
        parse_script(demo_scenes))
    text = "\n".join(result.degradations)
    assert "music disabled" in text and "'whoosh' skipped" in text and "'no_such_sound' skipped" in text
    assert result.report["status"] == "ok"
    assert len(result.report["sfx"]) == 2                     # impact + shimmer still placed


def test_mix_failure_cascades_to_simpler_mix(tmp_path, asset_root, tone_provider, demo_scenes, monkeypatch):
    real = engine_mod.render_premix

    def fail_with_music(plan, cfg, out, work):
        if plan.music_path is not None:
            raise FFmpegError("simulated filter failure")
        return real(plan, cfg, out, work)
    monkeypatch.setattr(engine_mod, "render_premix", fail_with_music)
    result = _engine(tmp_path, asset_root, tone_provider).run(parse_script(demo_scenes))
    assert result.report["master"]["mix"] == "without_music"
    assert any("fallback mix 'without_music'" in d for d in result.degradations)
    assert result.report["status"] == "ok"
