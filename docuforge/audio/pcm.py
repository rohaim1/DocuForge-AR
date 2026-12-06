"""Sample-accurate PCM helpers (numpy).

Scene stems are stored as mono 16-bit PCM WAV at one fixed rate. All timeline maths is done
in integer sample counts, never in MP3 durations, so pauses land exactly where the script
says and timestamps do not drift over a long documentary.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from docuforge.core.ffmpeg import decode_pcm
from docuforge.core.fsutil import temp_path_for


def load_mono(path: Path, sample_rate: int) -> np.ndarray:
    raw = decode_pcm(path, sample_rate=sample_rate, channels=1, fmt="f32le")
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)


def to_int16(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    return (np.round(clipped * 32767.0)).astype("<i2").tobytes()


def write_wav_mono16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    tmp = temp_path_for(path)
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(to_int16(samples))
    tmp.replace(path)


def wav_frames(path: Path) -> tuple[int, int, int]:
    """(frames, sample_rate, channels) from a PCM WAV header."""
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes(), wf.getframerate(), wf.getnchannels()


@dataclass
class TrimResult:
    samples: np.ndarray
    removed_head: int    # samples cut from the start of the original
    lead: int            # padding kept before the first audible sample
    trail: int           # padding kept after the last audible sample
    audible: bool


def trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    threshold_db: float,
    head_pad: float,
    tail_pad: float,
) -> TrimResult:
    """Cut leading/trailing silence, keeping small pads so consonants are not clipped.

    Detection uses the peak of 5 ms blocks, so an isolated click does not count as speech.
    """
    total = len(samples)
    if total == 0:
        return TrimResult(samples, 0, 0, 0, False)
    block = max(1, int(sample_rate * 0.005))
    n_blocks = int(np.ceil(total / block))
    padded = np.zeros(n_blocks * block, dtype=np.float32)
    padded[:total] = np.abs(samples)
    peaks = padded.reshape(n_blocks, block).max(axis=1)
    threshold = 10.0 ** (threshold_db / 20.0)
    loud = np.nonzero(peaks >= threshold)[0]
    if loud.size == 0:
        return TrimResult(samples, 0, 0, 0, False)

    first = int(loud[0]) * block
    last = min(total, (int(loud[-1]) + 1) * block)
    start = max(0, first - int(round(head_pad * sample_rate)))
    end = min(total, last + int(round(tail_pad * sample_rate)))
    return TrimResult(
        samples=samples[start:end].copy(),
        removed_head=start,
        lead=first - start,
        trail=end - last,
        audible=True,
    )


class StreamingWavWriter:
    """Append mono int16 audio scene by scene without holding the whole programme in memory."""

    def __init__(self, path: Path, sample_rate: int):
        self.path = Path(path)
        self.tmp = temp_path_for(self.path)
        self.sample_rate = sample_rate
        self.frames = 0
        self._wf = wave.open(str(self.tmp), "wb")
        self._wf.setnchannels(1)
        self._wf.setsampwidth(2)
        self._wf.setframerate(sample_rate)

    def write_silence(self, n_samples: int) -> None:
        chunk = 1 << 16
        zeros = b"\x00\x00" * chunk
        remaining = max(0, int(n_samples))
        while remaining > 0:
            take = min(chunk, remaining)
            self._wf.writeframes(zeros[: take * 2])
            remaining -= take
        self.frames += max(0, int(n_samples))

    def write_wav(self, path: Path) -> int:
        with wave.open(str(path), "rb") as src:
            if src.getframerate() != self.sample_rate or src.getnchannels() != 1 or src.getsampwidth() != 2:
                raise ValueError(f"{path}: expected mono 16-bit {self.sample_rate} Hz")
            n = src.getnframes()
            self._wf.writeframes(src.readframes(n))
        self.frames += n
        return n

    def close(self) -> None:
        self._wf.close()
        self.tmp.replace(self.path)

    def abort(self) -> None:
        try:
            self._wf.close()
        finally:
            if self.tmp.exists():
                self.tmp.unlink()
