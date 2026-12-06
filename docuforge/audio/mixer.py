"""Mixing and mastering with FFmpeg.

Stage 1 (premix, 32-bit float so nothing clips yet):
    narration + ducked, faded music bed + time-placed SFX  ->  ``premix.wav``
    (the SFX that may be lowered under narration share one bus with their own gain envelope)
Stage 2 (master):
    static gain to the loudness target (EBU R128 measurement)
    -> oversampled brick-wall limiter (``alimiter``) at the ceiling  ->  ``master_audio.wav``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from docuforge.core.ffmpeg import (
    FFmpegError, LoudnessStats, filter_script_variants, is_option_error, measure_loudness, run_ffmpeg,
)
from docuforge.core.fsutil import temp_path_for

from .config import AudioConfig
from .ducking import envelope_expression

log = logging.getLogger(__name__)

ENVELOPE_BLOCK = 256  # samples per gain update (~5 ms at 48 kHz)


@dataclass
class SfxEvent:
    name: str
    path: Path
    time: float          # programme seconds where the file starts (may be < 0: head is trimmed)
    gain_db: float
    duration: float
    scene_id: str
    origin: str = "placeholder"
    duck: bool = True            # lowered under narration (with MixPlan.sfx_envelope)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "scene_id": self.scene_id, "start": round(max(0.0, self.time), 3),
            "file_offset": round(max(0.0, -self.time), 3), "duration": round(self.duration, 3),
            "gain_db": round(self.gain_db, 2), "duck": self.duck, "source": self.origin, "file": str(self.path),
        }


@dataclass
class MixPlan:
    voice_path: Path
    duration: float
    music_path: Path | None = None
    music_gain_db: float = 0.0
    envelope: list[tuple[float, float]] = field(default_factory=list)
    sfx: list[SfxEvent] = field(default_factory=list)
    sfx_envelope: list[tuple[float, float]] = field(default_factory=list)   # empty: SFX not ducked


def _layout(channels: int) -> str:
    return "stereo" if channels == 2 else "mono"


def build_premix_graph(plan: MixPlan, cfg: AudioConfig) -> tuple[list[str], str]:
    """Return (ffmpeg input args, filter_complex graph text)."""
    sr, layout = cfg.master.sample_rate, _layout(cfg.master.channels)
    fmt = f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts={layout}"
    total = plan.duration
    inputs: list[str] = ["-i", str(plan.voice_path)]
    chains: list[str] = []
    labels: list[str] = ["[voice]"]

    upmix = ",pan=stereo|c0=c0|c1=c0" if layout == "stereo" else ""
    chains.append(f"[0:a]aresample={sr}{upmix},{fmt}[voice]")

    idx = 1
    if plan.music_path is not None:
        inputs += ["-stream_loop", "-1", "-i", str(plan.music_path)]
        d = cfg.ducking
        fade_in = min(d.fade_in, total / 2)
        fade_out = min(d.fade_out, total / 2)
        expr = envelope_expression(plan.envelope)
        chains.append(
            f"[{idx}:a]{fmt},atrim=duration={total:.6f},asetpts=N/SR/TB,"
            f"volume={plan.music_gain_db:.3f}dB,asetnsamples=n={ENVELOPE_BLOCK}:p=0,"
            f"volume=volume='pow(10,({expr})/20)':eval=frame,"
            f"afade=t=in:st=0:d={fade_in:.3f},afade=t=out:st={max(0.0, total - fade_out):.3f}:d={fade_out:.3f}"
            f"[music]"
        )
        labels.append("[music]")
        idx += 1

    for n, event in enumerate(plan.sfx):
        inputs += ["-i", str(event.path)]
        head = max(0.0, -event.time)            # cue starts before 0: drop the head, keep its sync
        start = max(0.0, event.time)
        remaining = total - start
        length = max(0.0, event.duration - head)
        parts = [f"[{idx}:a]{fmt}"]
        if head > 0:
            parts.append(f"atrim=start={head:.6f},asetpts=N/SR/TB")
        if length > remaining:                  # would run past the end: trim with a short fade
            fade = min(0.05, remaining / 2)
            parts.append(f"atrim=duration={remaining:.6f},afade=t=out:st={max(0.0, remaining - fade):.6f}:d={fade:.6f}")
        parts.append(f"volume={event.gain_db:.3f}dB")
        parts.append(f"adelay=delays={round(start * sr)}S:all=1")
        chains.append(",".join(parts) + f"[sfx{n}]")
        idx += 1

    ducked = [f"[sfx{n}]" for n, e in enumerate(plan.sfx) if e.duck and plan.sfx_envelope]
    labels += [f"[sfx{n}]" for n, e in enumerate(plan.sfx) if not (e.duck and plan.sfx_envelope)]
    if ducked:
        bus = (f"{''.join(ducked)}amix=inputs={len(ducked)}:duration=longest:dropout_transition=0:normalize=0,"
               if len(ducked) > 1 else f"{ducked[0]}anull,")
        chains.append(
            f"{bus}asetnsamples=n={ENVELOPE_BLOCK}:p=0,"
            f"volume=volume='pow(10,({envelope_expression(plan.sfx_envelope)})/20)':eval=frame[sfxbus]"
        )
        labels.append("[sfxbus]")

    if len(labels) == 1:
        chains.append("[voice]anull[mix]")
    else:
        chains.append(
            f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0[mix]"
        )
    return inputs, ";\n".join(chains)


def render_premix(plan: MixPlan, cfg: AudioConfig, out_path: Path, work_dir: Path) -> Path:
    inputs, graph = build_premix_graph(plan, cfg)
    script = Path(work_dir) / "premix_filtergraph.txt"
    script.write_text(graph + "\n", encoding="utf-8")
    tmp = temp_path_for(out_path)
    variants = filter_script_variants(script)
    try:
        for n, script_args in enumerate(variants):
            try:
                run_ffmpeg(
                    [*inputs, *script_args, "-map", "[mix]",
                     "-ar", str(cfg.master.sample_rate), "-c:a", "pcm_f32le", str(tmp)],
                    desc="premix",
                )
                break
            except FFmpegError as exc:
                if n + 1 < len(variants) and is_option_error(exc):
                    log.warning("FFmpeg rejected '%s'; retrying with '%s'", script_args[0], variants[n + 1][0])
                    continue
                raise
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path


@dataclass
class MasterResult:
    path: Path
    gain_db: float
    premix: LoudnessStats
    limiter: str


def master(premix_path: Path, cfg: AudioConfig, out_path: Path, duration: float | None = None) -> MasterResult:
    """Loudness-normalise and limit. Never writes a clipped file.

    With ``duration`` the output has exactly ``round(duration * sample_rate)`` samples, so a
    frame-aligned programme stays frame-aligned through the resampling limiter."""
    m = cfg.master
    exact = f",apad=whole_len={round(duration * m.sample_rate)},atrim=end_sample={round(duration * m.sample_rate)}" \
        if duration else ""
    before = measure_loudness(premix_path)
    gain = 0.0 if before.integrated_lufs <= -70.0 else m.target_lufs - before.integrated_lufs
    ceiling = 10.0 ** (m.ceiling_db / 20.0)
    layout = _layout(m.channels)
    os_rate = m.sample_rate * m.oversample
    attempts = [
        ("oversampled", f"aresample={os_rate},alimiter=limit={ceiling:.6f}:attack={m.limiter_attack_ms}:"
                        f"release={m.limiter_release_ms}:level=disabled:latency=1,aresample={m.sample_rate}"),
        # older FFmpeg builds lack alimiter's latency option: same limiter, 5 ms look-ahead delay
        ("basic", f"alimiter=limit={ceiling:.6f}:attack={m.limiter_attack_ms}:"
                  f"release={m.limiter_release_ms}:level=disabled"),
    ]
    tmp = temp_path_for(out_path)
    last_error: FFmpegError | None = None
    for name, limiter in attempts:
        chain = f"volume={gain:.3f}dB,{limiter},aformat=sample_rates={m.sample_rate}:channel_layouts={layout}{exact}"
        try:
            run_ffmpeg(
                ["-i", str(premix_path), "-af", chain, "-ar", str(m.sample_rate), "-ac", str(m.channels),
                 "-c:a", m.codec, str(tmp)],
                desc=f"master ({name} limiter)",
            )
            tmp.replace(out_path)
            log.info("Mastered: gain %+.2f dB, %s limiter at %.1f dBFS", gain, name, m.ceiling_db)
            return MasterResult(out_path, gain, before, name)
        except FFmpegError as exc:
            last_error = exc
            log.warning("Mastering with the %s limiter failed: %s", name, exc)
        finally:
            if tmp.exists():
                tmp.unlink()
    raise last_error or FFmpegError("mastering failed")
