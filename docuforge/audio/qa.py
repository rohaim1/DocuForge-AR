"""Output verification: the master must decode, have the planned length, never clip,
contain signal, and hit the loudness target."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from docuforge.core.ffmpeg import FFmpegError, measure_loudness, probe_audio

from .config import AudioConfig

log = logging.getLogger(__name__)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fatal: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def check_master(path: Path, expected_duration: float, cfg: AudioConfig) -> tuple[list[Check], dict]:
    m = cfg.master
    checks: list[Check] = []
    stats: dict = {}
    try:
        info = probe_audio(path)
    except FFmpegError as exc:
        return [Check("decodable", False, str(exc).splitlines()[0])], stats
    stats["probe"] = info.to_dict()
    checks.append(Check("decodable", True, f"{info.codec} {info.sample_rate} Hz {info.channels} ch"))
    checks.append(Check("format", info.sample_rate == m.sample_rate and info.channels == m.channels
                        and info.codec == m.codec,
                        f"expected {m.codec} {m.sample_rate} Hz {m.channels} ch"))

    tolerance = max(0.05, expected_duration * 0.001)
    drift = info.duration - expected_duration
    checks.append(Check("duration", abs(drift) <= tolerance,
                        f"{info.duration:.3f}s vs planned {expected_duration:.3f}s (drift {drift * 1000:+.1f} ms)"))

    try:
        loud = measure_loudness(path)
    except FFmpegError as exc:
        checks.append(Check("levels", False, f"could not measure: {str(exc).splitlines()[0]}"))
        return checks, stats
    stats["loudness"] = loud.to_dict()
    checks.append(Check("not_silent", loud.mean_volume_db > -60.0, f"mean volume {loud.mean_volume_db:.1f} dB"))
    checks.append(Check("no_clipping", loud.sample_peak_db <= -0.1,
                        f"sample peak {loud.sample_peak_db:.2f} dBFS (ceiling {m.ceiling_db:.1f})"))
    checks.append(Check("ceiling", loud.sample_peak_db <= m.ceiling_db + 0.3,
                        f"sample peak {loud.sample_peak_db:.2f} dBFS, true peak {loud.true_peak_dbtp:.2f} dBTP",
                        fatal=False))
    checks.append(Check("loudness", abs(loud.integrated_lufs - m.target_lufs) <= 1.0,
                        f"{loud.integrated_lufs:.1f} LUFS (target {m.target_lufs:.1f})", fatal=False))
    return checks, stats


def check_scene_stem(path: Path, expected_samples: int, sample_rate: int) -> Check:
    try:
        info = probe_audio(path)
    except FFmpegError as exc:
        return Check(f"stem:{path.name}", False, str(exc).splitlines()[0])
    expected = expected_samples / sample_rate
    ok = abs(info.duration - expected) <= 0.002 and info.sample_rate == sample_rate
    return Check(f"stem:{path.name}", ok, f"{info.duration:.3f}s (expected {expected:.3f}s)")
