"""Scene rendering (TTS -> normalised stem) and programme assembly (stems + exact pauses)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from docuforge.core.ffmpeg import FFmpegError, probe_audio
from docuforge.core.fsutil import sha256_file, sha256_json

from .config import AudioConfig, mood_preset
from .pcm import StreamingWavWriter, TrimResult, load_mono, trim_silence, wav_frames, write_wav_mono16
from .script import Scene
from .state import StateStore
from .tts import TTSError, TTSProvider, VoiceSettings, WordTiming

log = logging.getLogger(__name__)

# Bump when stem processing changes in a way that must invalidate existing checkpoints.
STEM_PIPELINE_VERSION = 1
MIN_SPEECH_SECONDS = 0.2


@dataclass
class SceneAudio:
    scene_id: str
    wav_path: Path
    raw_path: Path
    samples: int
    sample_rate: int
    lead: int                 # samples of padding before the first audible sample
    trail: int                # samples of padding after the last audible sample
    tts_words: list[WordTiming] = field(default_factory=list)  # relative to stem start
    voice: dict = field(default_factory=dict)
    sha256: str = ""
    cached: bool = False

    @property
    def duration(self) -> float:
        return self.samples / self.sample_rate


class SceneRenderer:
    def __init__(self, provider: TTSProvider, cfg: AudioConfig, scenes_dir: Path, state: StateStore):
        self.provider = provider
        self.cfg = cfg
        self.scenes_dir = Path(scenes_dir)
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        self.state = state

    def voice_for(self, scene: Scene) -> VoiceSettings:
        preset = mood_preset(scene.mood)
        vc = self.cfg.voice
        return VoiceSettings(
            voice=vc.voice,
            rate=int(vc.rate) + preset.rate,
            pitch=int(vc.pitch) + preset.pitch,
            volume=int(vc.volume) + preset.volume,
        )

    def fingerprint(self, scene: Scene, voice: VoiceSettings) -> str:
        cfg = self.cfg
        return sha256_json({
            "pipeline": STEM_PIPELINE_VERSION,
            "tts": self.provider.identity(),
            "voice": voice.to_dict(),
            "text": scene.text,
            "stem": {
                "sr": cfg.stem_sample_rate, "trim": cfg.trim_silence, "thr": cfg.trim_threshold_db,
                "head": cfg.head_pad, "tail": cfg.tail_pad,
            },
        })

    def render(self, scene: Scene, force: bool = False) -> SceneAudio:
        voice = self.voice_for(scene)
        fingerprint = self.fingerprint(scene, voice)
        if not force:
            cached = self._load_cached(scene.id, fingerprint)
            if cached is not None:
                log.info("[%s] checkpoint hit: reusing %.2fs stem", scene.id, cached.duration)
                return cached

        sr = self.cfg.stem_sample_rate
        raw_path = self.scenes_dir / f"{scene.id}.tts{self.provider.audio_extension}"
        wav_path = self.scenes_dir / f"{scene.id}.wav"
        log.info("[%s] synthesising %d chars (voice=%s rate=%+d%% pitch=%+dHz mood=%s)",
                 scene.id, len(scene.text), voice.voice, voice.rate, voice.pitch, scene.mood)
        result = self.provider.synthesize(scene.text, voice, raw_path)

        try:
            info = probe_audio(raw_path)
        except FFmpegError as exc:
            raise TTSError(f"[{scene.id}] provider wrote an unreadable file: {exc}") from exc
        if info.duration < MIN_SPEECH_SECONDS:
            raise TTSError(f"[{scene.id}] provider audio is too short ({info.duration:.2f}s)")

        samples = load_mono(raw_path, sr)
        if self.cfg.trim_silence:
            trimmed = trim_silence(samples, sr, self.cfg.trim_threshold_db, self.cfg.head_pad, self.cfg.tail_pad)
        else:
            trimmed = TrimResult(samples, 0, 0, 0, bool(np.any(np.abs(samples) > 1e-4)))
        if not trimmed.audible or len(trimmed.samples) < MIN_SPEECH_SECONDS * sr:
            raise TTSError(f"[{scene.id}] provider returned silence")

        write_wav_mono16(wav_path, trimmed.samples, sr)
        n = len(trimmed.samples)
        shift = trimmed.removed_head / sr
        stem_seconds = n / sr
        words = [
            WordTiming(w.word, min(max(0.0, w.start - shift), stem_seconds), min(max(0.0, w.end - shift), stem_seconds))
            for w in result.words
        ]
        audio = SceneAudio(
            scene_id=scene.id, wav_path=wav_path, raw_path=raw_path, samples=n, sample_rate=sr,
            lead=trimmed.lead, trail=trimmed.trail, tts_words=words, voice=voice.to_dict(),
            sha256=sha256_file(wav_path), cached=False,
        )
        self.state.put("scenes", scene.id, {
            "fingerprint": fingerprint,
            "status": "done",
            "wav": wav_path.name,
            "raw": raw_path.name,
            "samples": n,
            "sample_rate": sr,
            "lead": trimmed.lead,
            "trail": trimmed.trail,
            "duration": round(stem_seconds, 4),
            "raw_duration": round(info.duration, 4),
            "sha256": audio.sha256,
            "voice": voice.to_dict(),
            "provider": self.provider.identity(),
            "tts_words": [w.to_dict() for w in words],
            "tts_meta": result.meta,
        })
        log.info("[%s] rendered %.2fs stem (raw %.2fs, trimmed head %.3fs)",
                 scene.id, stem_seconds, info.duration, shift)
        return audio

    def _load_cached(self, scene_id: str, fingerprint: str) -> SceneAudio | None:
        record = self.state.get("scenes", scene_id)
        if not record or record.get("status") != "done" or record.get("fingerprint") != fingerprint:
            return None
        wav_path = self.scenes_dir / record["wav"]
        try:
            frames, sr, channels = wav_frames(wav_path)
            if frames != record["samples"] or sr != record["sample_rate"] or channels != 1:
                raise ValueError("header mismatch")
            if sha256_file(wav_path) != record["sha256"]:
                raise ValueError("checksum mismatch")
        except (OSError, ValueError, EOFError, KeyError) as exc:
            log.warning("[%s] checkpoint invalid (%s): re-rendering", scene_id, exc)
            return None
        return SceneAudio(
            scene_id=scene_id, wav_path=wav_path, raw_path=self.scenes_dir / record.get("raw", ""),
            samples=frames, sample_rate=sr, lead=int(record.get("lead", 0)), trail=int(record.get("trail", 0)),
            tts_words=[WordTiming(w["word"], w["start"], w["end"]) for w in record.get("tts_words", [])],
            voice=record.get("voice", {}), sha256=record["sha256"], cached=True,
        )


# --------------------------------------------------------------------------- timeline

@dataclass
class SceneSlot:
    scene_id: str
    mood: str
    pause_after: float
    clip_start: int      # programme sample where the stem begins
    clip_samples: int
    speech_start: int    # first audible sample (programme time)
    speech_end: int      # last audible sample
    pause_end: int       # next scene's first audible sample (or end of the pause for the last scene)
    silence_after: int   # samples of digital silence inserted after the stem


@dataclass
class Timeline:
    sample_rate: int
    silence_before: int
    slots: list[SceneSlot]
    total_samples: int

    @property
    def duration(self) -> float:
        return self.total_samples / self.sample_rate

    def sec(self, samples: int) -> float:
        return samples / self.sample_rate


def build_timeline(scenes: list[Scene], audios: dict[str, SceneAudio], cfg: AudioConfig) -> Timeline:
    """Place stems so that ``pause_after`` is the exact gap between the last audible sample
    of a scene and the first audible sample of the next one."""
    sr = cfg.stem_sample_rate
    first = audios[scenes[0].id]
    silence_before = max(0, round(cfg.intro_padding * sr) - first.lead)
    pos = silence_before
    slots: list[SceneSlot] = []
    for i, scene in enumerate(scenes):
        audio = audios[scene.id]
        clip_start = pos
        speech_start = clip_start + audio.lead
        speech_end = clip_start + audio.samples - audio.trail
        gap = round(scene.pause_after * sr)
        if i + 1 < len(scenes):
            nxt = audios[scenes[i + 1].id]
            silence_after = max(0, gap - audio.trail - nxt.lead)
            if gap < audio.trail + nxt.lead:
                log.debug("[%s] pause_after %.3fs is shorter than the stem padding; using %.3fs",
                          scene.id, scene.pause_after, (audio.trail + nxt.lead) / sr)
        else:
            silence_after = max(0, gap - audio.trail) + round(cfg.outro_padding * sr)
        pos = clip_start + audio.samples + silence_after
        slots.append(SceneSlot(
            scene_id=scene.id, mood=scene.mood, pause_after=scene.pause_after,
            clip_start=clip_start, clip_samples=audio.samples, speech_start=speech_start,
            speech_end=speech_end, pause_end=speech_end + gap,
            silence_after=silence_after,
        ))
    pad = frame_align_padding(pos, sr, cfg.frame_align_fps)
    if pad:
        slots[-1].silence_after += pad
        pos += pad
    for slot, nxt in zip(slots, slots[1:]):  # real gap, even when the pause was shorter than the pads
        slot.pause_end = nxt.speech_start
    slots[-1].pause_end = min(slots[-1].pause_end, pos)
    return Timeline(sample_rate=sr, silence_before=silence_before, slots=slots, total_samples=pos)


def video_rate(fps: float) -> Fraction:
    """Exact frame rate; NTSC-style values (29.97, 23.976, 59.94) map to N*1000/1001."""
    ntsc = round(fps * 1.001)
    if abs(fps - round(fps)) > 1e-6 and abs(fps * 1.001 - ntsc) < 0.005:
        return Fraction(ntsc * 1000, 1001)
    return Fraction(fps).limit_denominator(1001)


def frame_unit_samples(sample_rate: int, fps: float) -> int:
    """Smallest sample count that is also a whole number of video frames (1600 at 48k/30fps)."""
    per_frame = Fraction(sample_rate) / video_rate(fps)
    return per_frame.numerator  # k frames span k*per_frame samples; integral when k % denominator == 0


def frame_align_padding(total_samples: int, sample_rate: int, fps: float | None) -> int:
    if not fps or not math.isfinite(fps) or fps <= 0:
        return 0
    unit = frame_unit_samples(sample_rate, fps)
    if unit > 4 * sample_rate:
        log.warning("frame_align_fps=%s needs %d-sample steps; outro not frame-aligned", fps, unit)
        return 0
    return (-total_samples) % unit


def write_voice_track(timeline: Timeline, audios: dict[str, SceneAudio], path: Path) -> int:
    writer = StreamingWavWriter(path, timeline.sample_rate)
    try:
        writer.write_silence(timeline.silence_before)
        for slot in timeline.slots:
            written = writer.write_wav(audios[slot.scene_id].wav_path)
            if written != slot.clip_samples:
                raise ValueError(f"[{slot.scene_id}] stem length changed while assembling")
            writer.write_silence(slot.silence_after)
        writer.close()
    except BaseException:
        writer.abort()
        raise
    if writer.frames != timeline.total_samples:
        raise ValueError(f"voice track has {writer.frames} samples, timeline expects {timeline.total_samples}")
    return writer.frames
