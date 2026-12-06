"""Shared fixtures. The suite is fully offline: a fake 'tone' TTS provider stands in for
edge-tts and Whisper is disabled or monkeypatched, so it runs on any CI runner with FFmpeg."""

from __future__ import annotations

import math
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from docuforge.audio.assets import AssetLibrary
from docuforge.audio.tts import TTSProvider, TTSResult, VoiceSettings, WordTiming, register_provider

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg not installed"
)


@register_provider
class ToneTTSProvider(TTSProvider):
    """Deterministic fake TTS: one tone burst per word, with TTS-like silence at both ends."""

    name = "tone"
    audio_extension = ".wav"
    calls: list[str] = []

    def synthesize(self, text: str, voice: VoiceSettings, output_path: Path) -> TTSResult:
        type(self).calls.append(text)
        sr = 24000
        word_len, gap, lead, tail = 0.22, 0.06, 0.20, 0.35
        words = text.split()
        chunks = [np.zeros(int(lead * sr), dtype=np.float32)]
        timings, t = [], lead
        for i, word in enumerate(words):
            n = int(word_len * sr)
            tt = np.arange(n) / sr
            freq = 200 + 40 * (i % 6) + max(-50, min(50, voice.pitch * 5))
            burst = 0.5 * np.sin(2 * math.pi * freq * tt) * np.hanning(n)
            chunks += [burst.astype(np.float32), np.zeros(int(gap * sr), dtype=np.float32)]
            timings.append(WordTiming(word, t, t + word_len))
            t += word_len + gap
        chunks.append(np.zeros(int(tail * sr), dtype=np.float32))
        audio = np.concatenate(chunks)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((audio * 32767).astype("<i2").tobytes())
        return TTSResult(output_path, timings, {"fake": True})


@pytest.fixture
def tone_provider():
    ToneTTSProvider.calls = []
    return ToneTTSProvider()


@pytest.fixture(scope="session")
def asset_root(tmp_path_factory) -> Path:
    """Placeholder library generated once per test session."""
    root = tmp_path_factory.mktemp("assets")
    if shutil.which("ffmpeg"):
        AssetLibrary(root).generate_all()
    return root


@pytest.fixture
def demo_scenes() -> list[dict]:
    return [
        {"id": "s01", "text": "قبل أكثر من ألفي عام وُلد حلمٌ جريء", "mood": "mysterious",
         "pause_after": 1.2, "sfx": ["whoosh"]},
        {"id": "s02", "text": "هنا في الإسكندرية كانت السفن تفتش", "mood": "informative",
         "pause_after": 0.6, "sfx": []},
        {"id": "s03", "text": "لكن الحرائق والحروب توالت عليها", "mood": "dramatic",
         "pause_after": 2.0, "sfx": [{"name": "impact", "at": "end", "offset": 0.1}]},
        {"id": "s04", "text": "واليوم تعود المكتبة من جديد", "mood": "hopeful",
         "pause_after": 1.0, "sfx": "shimmer"},
    ]
