"""The TTS provider contract.

The engine only ever talks to :class:`TTSProvider`. A new backend (Gemini TTS, a local
model, ...) is one subclass + one ``register_provider`` call; the engine, checkpointing,
alignment and mixing code do not change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar


class TTSError(RuntimeError):
    """Synthesis failed (after the provider's own retries)."""


@dataclass(frozen=True)
class VoiceSettings:
    voice: str
    rate: int = 0     # percent (+/-)
    pitch: int = 0    # Hz (+/-)
    volume: int = 0   # percent (+/-)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WordTiming:
    word: str
    start: float   # seconds, relative to the start of the provider's audio file
    end: float

    def to_dict(self) -> dict:
        return {"word": self.word, "start": round(self.start, 3), "end": round(self.end, 3)}


@dataclass
class TTSResult:
    audio_path: Path
    words: list[WordTiming] = field(default_factory=list)  # provider word boundaries, if any
    meta: dict = field(default_factory=dict)


class TTSProvider(ABC):
    #: registry key, e.g. "edge"
    name: ClassVar[str] = ""
    #: extension of the files ``synthesize`` writes (FFmpeg decodes any of them)
    audio_extension: ClassVar[str] = ".wav"

    def __init__(self, **options):
        self.options = options

    @abstractmethod
    def synthesize(self, text: str, voice: VoiceSettings, output_path: Path) -> TTSResult:
        """Render ``text`` to ``output_path`` (written atomically) or raise :class:`TTSError`."""

    def identity(self) -> dict:
        """Everything that changes the rendered audio. Part of each scene's checkpoint
        fingerprint, so changing it re-renders scenes instead of reusing stale audio."""
        return {"provider": self.name}

    def close(self) -> None:
        """Release network sessions / models. Called once at the end of a run."""
