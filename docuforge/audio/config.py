"""Audio engine configuration.

All values have production defaults; override them with a JSON file (``--config``), the
``"audio"`` section of a script, or CLI flags. Unknown keys are rejected so typos surface
immediately instead of being silently ignored.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docuforge.core.fsutil import read_json

log = logging.getLogger(__name__)


@dataclass
class VoiceConfig:
    provider: str = "edge"
    voice: str = "ar-EG-ShakirNeural"
    rate: int = -4        # percent, applied to every scene before the mood offset
    pitch: int = 0        # Hz
    volume: int = 0       # percent
    options: dict = field(default_factory=dict)  # provider-specific (e.g. proxy, retries)


@dataclass
class WhisperConfig:
    enabled: bool = True
    model: str = "small"          # tiny | base | small | medium | large-v3 | local path
    compute_type: str = "int8"    # int8 is the fastest accurate choice on CPU
    cpu_threads: int = 0          # 0 = let CTranslate2 decide
    beam_size: int = 5
    language: str = "ar"
    use_script_prompt: bool = True  # bias recognition towards the known script text
    download_root: str | None = None


@dataclass
class DuckingConfig:
    """Music level is expressed in LU relative to the narration loudness."""
    music_db: float = -7.0     # music level when nobody is speaking
    ducked_db: float = -19.5   # music level under narration (felt, never competing with the voice)
    attack: float = 0.45       # seconds the duck starts *before* speech (look-ahead)
    release: float = 1.1       # seconds to swell back after speech ends
    min_gap: float = 1.6       # shorter silences keep the music ducked (no pumping)
    fade_in: float = 1.5
    fade_out: float = 2.5
    # Sound effects: full level in the pauses (where transitions and impacts land), lowered
    # under narration so a whoosh or riser never masks a word. 0 disables. Effects marked
    # ``duck: false`` (low beds such as "tension") are not touched.
    sfx_ducked_db: float = -8.0
    sfx_attack: float = 0.15   # look-ahead before speech
    sfx_release: float = 0.15  # back to full level after speech (an impact right after a line keeps its punch)


@dataclass
class SoundDesignConfig:
    """Scene-aware cinematic sound design (docuforge/audio/sound_design.py). Levels are in LU
    relative to the narration, like the music."""
    enabled: bool = True
    ambience: bool = True              # continuous location bed, cross-faded between scenes
    ambience_db: float = -25.0         # ambience level in pauses
    ambience_ducked_db: float = -31.0  # ambience level under narration
    transitions: bool = True           # whoosh / riser / reverse impact / sweep / falling at chosen cuts
    transition_density: float = 0.7   # at most this share of cuts gets a transition effect
    impacts: bool = True               # sub drops and booms at reveals, climaxes and openings
    beds: bool = True                  # tension (drone, pulse, metallic) and emotional (pad, piano) layers
    micro: bool = True                 # small details from the scene (footsteps, water, door, fire...)
    music_supervisor: bool = True      # mystery / emotional / epic music cues by scene (default music only)
    music_crossfade: float = 3.5
    ambience_crossfade: float = 2.5
    swell_db: float = 3.5              # music swell in the pause before a reveal or climax
    voice_fx: bool = True              # narration polish: 70 Hz high-pass, gentle 2.5:1 compression, presence


@dataclass
class MasterConfig:
    sample_rate: int = 48000
    channels: int = 2
    codec: str = "pcm_s24le"
    target_lufs: float = -16.0      # online documentary delivery
    ceiling_db: float = -1.0        # limiter ceiling (sample peak, oversampled)
    oversample: int = 4             # limiter runs at 4x rate to catch inter-sample peaks
    limiter_attack_ms: float = 5.0
    limiter_release_ms: float = 60.0


@dataclass
class AudioConfig:
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    ducking: DuckingConfig = field(default_factory=DuckingConfig)
    master: MasterConfig = field(default_factory=MasterConfig)
    sound_design: SoundDesignConfig = field(default_factory=SoundDesignConfig)
    # Ready-made narration file (wav/mp3/m4a/...) used instead of TTS; scenes are found in it with
    # Whisper. Same as voice.provider "external" + --voiceover FILE on the command line.
    voiceover: str | None = None
    music: str | None = "doc_drone"    # asset name or file path; None disables music
    sfx_enabled: bool = True
    intro_padding: float = 1.5         # silence (music only) before the first word
    outro_padding: float = 2.5         # music tail after the last pause
    stem_sample_rate: int = 48000      # narration stems: mono PCM at this rate
    trim_silence: bool = True          # trim TTS leading/trailing silence so pauses are exact
    trim_threshold_db: float = -45.0
    head_pad: float = 0.05             # kept before the first audible sample of a scene
    tail_pad: float = 0.10             # kept after the last audible sample
    max_pause: float = 30.0
    tts_workers: int = 2
    # Pad the outro so the programme lasts a whole number of video frames at this rate
    # (0 disables). The video engine then matches the master's duration exactly.
    frame_align_fps: float = 30.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class MoodPreset:
    rate: int = 0          # percent added to VoiceConfig.rate
    pitch: int = 0         # Hz added to VoiceConfig.pitch
    volume: int = 0        # percent added to VoiceConfig.volume
    music_swell_db: float = 0.0  # extra music level in the silence after the scene


MOOD_PRESETS: dict[str, MoodPreset] = {
    "neutral": MoodPreset(),
    "informative": MoodPreset(),
    "calm": MoodPreset(rate=-4, pitch=-1),
    "mysterious": MoodPreset(rate=-8, pitch=-3, music_swell_db=2.0),
    "dramatic": MoodPreset(rate=-6, pitch=-2, volume=5, music_swell_db=3.0),
    "tense": MoodPreset(rate=4, music_swell_db=1.0),
    "epic": MoodPreset(rate=-3, pitch=-2, volume=5, music_swell_db=4.0),
    "sad": MoodPreset(rate=-10, pitch=-3, volume=-5, music_swell_db=1.0),
    "hopeful": MoodPreset(rate=-2, pitch=2, music_swell_db=2.0),
    "inspiring": MoodPreset(rate=-2, pitch=1, volume=3, music_swell_db=3.0),
}


def mood_preset(mood: str) -> MoodPreset:
    preset = MOOD_PRESETS.get((mood or "neutral").strip().lower())
    if preset is None:
        log.warning("Unknown mood '%s': using 'neutral' (known: %s)", mood, ", ".join(MOOD_PRESETS))
        return MOOD_PRESETS["neutral"]
    return preset


def _merge_into(instance: Any, overrides: dict, path: str = "") -> Any:
    known = {f.name: f for f in dataclasses.fields(instance)}
    for key, value in overrides.items():
        if key not in known:
            raise ValueError(f"Unknown audio config key: {path}{key}")
        current = getattr(instance, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge_into(current, value, f"{path}{key}.")
        else:
            setattr(instance, key, value)
    return instance


def build_config(*overrides: dict | None) -> AudioConfig:
    """Defaults, then each override dict in order (later wins)."""
    cfg = AudioConfig()
    for override in overrides:
        if override:
            _merge_into(cfg, override)
    _validate(cfg)
    return cfg


def load_config_file(path: str | Path | None) -> dict:
    if not path:
        return {}
    data = read_json(Path(path))
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")
    return data


def _validate(cfg: AudioConfig) -> None:
    if cfg.master.sample_rate not in (44100, 48000, 96000):
        raise ValueError("master.sample_rate must be 44100, 48000 or 96000")
    if cfg.master.channels not in (1, 2):
        raise ValueError("master.channels must be 1 or 2")
    if not -12.0 <= cfg.master.ceiling_db <= 0.0:
        raise ValueError("master.ceiling_db must be between -12 and 0 dBFS")
    if cfg.master.oversample not in (1, 2, 4, 8):
        raise ValueError("master.oversample must be 1, 2, 4 or 8")
    if cfg.ducking.min_gap < cfg.ducking.attack + cfg.ducking.release:
        log.debug("ducking.min_gap raised to attack+release to avoid overlapping ramps")
        cfg.ducking.min_gap = cfg.ducking.attack + cfg.ducking.release
    if not -40.0 <= cfg.ducking.sfx_ducked_db <= 0.0:
        raise ValueError("ducking.sfx_ducked_db must be between -40 and 0 dB (0 disables)")
    if cfg.ducking.sfx_attack < 0 or cfg.ducking.sfx_release < 0:
        raise ValueError("ducking.sfx_attack and ducking.sfx_release must be >= 0")
    if cfg.voiceover is not None and not isinstance(cfg.voiceover, str):
        raise ValueError("voiceover must be a file path")
    if cfg.voice.provider == "external" and not cfg.voiceover:
        raise ValueError('voice.provider "external" needs a narration file: --voiceover FILE '
                         '(or "voiceover": "path/to/narration.wav" in the audio config)')
    if cfg.voiceover:
        cfg.voice.provider = "external"
    sd = cfg.sound_design
    if not 0.0 <= float(sd.transition_density) <= 1.0:
        raise ValueError("sound_design.transition_density must be between 0 and 1")
    if not -60.0 <= sd.ambience_db <= 0.0 or not -60.0 <= sd.ambience_ducked_db <= 0.0:
        raise ValueError("sound_design.ambience_db / ambience_ducked_db must be between -60 and 0 LU")
    if not -40.0 <= cfg.ducking.ducked_db <= 0.0:
        raise ValueError("ducking.ducked_db must be between -40 and 0 LU")
    if cfg.tts_workers < 1:
        cfg.tts_workers = 1
    if cfg.frame_align_fps and not 1.0 <= float(cfg.frame_align_fps) <= 240.0:
        raise ValueError("frame_align_fps must be 0 (off) or between 1 and 240")
