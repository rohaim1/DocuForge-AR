"""Cinematic sound design synthesised from scratch (numpy): no samples, no downloads, no rights.

Every sound is built from layers the way a sound designer stacks them:

* ``whoosh``    - pink noise through a band-pass that sweeps up and back down (the "pass-by"),
                  panned left -> right, with a sub-bass swell for weight and a small room.
* ``impact``    - deep cinematic boom: a 100 -> 30 Hz sub drop, soft-saturated so its
                  harmonics are audible on phone speakers, a low thump, a short crack for
                  definition, and a dark 3 s hall tail.
* ``riser``     - noise sweep 300 Hz -> 7 kHz, a rising tone with accelerating tremolo and a
                  reversed cymbal; it ends exactly on its anchor (lead into a cut or a boom).
* ``tension``   - 10 s drone: sub-bass, a bowed minor-second cluster that slowly opens,
                  eerie high partials, breathing air noise and a slow throb.
* ``shimmer``   - bell partials (A5, E6, A6 arpeggio) in a bright hall, for reveals.
* ``heartbeat`` - three "lub-dub" beats with a pitched low thump.
* ``doc_drone`` - 64 s documentary music bed: a warm pad over Dm - Bb - F - C, sub-bass,
                  a slow felt-piano ostinato and air, in a large hall. Every partial completes
                  a whole number of cycles in 64 s and the reverb is applied circularly, so
                  the loop point is seamless. A gentle 1.5-4 kHz dip leaves room for the voice.

Phase 3 adds the layers of the sound design engine (see sound_design.py): sub drops, rumbles,
reverse impacts, sweeps, fast/soft whooshes, falling transitions, precise hits, debris, drips,
doors, machines, footsteps and fire; loopable tension and emotional beds (low drone, pulse,
metallic, pad, felt piano, orchestral swell); an emotional music bed; and ambience loops
(space, deep atmosphere, industrial, lab, wind, ocean, water, forest, fire). Recordings in
``assets/`` take precedence wherever they exist.

All generators are deterministic (fixed seeds) and return float32 arrays of shape (n, 2).
"""

from __future__ import annotations

import functools

import wave
from pathlib import Path

import numpy as np

SR = 48000


# --------------------------------------------------------------------------- building blocks

def _t(seconds: float, sr: int = SR) -> np.ndarray:
    return np.arange(int(round(seconds * sr))) / sr


def _next_fast(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    """White, pink (-3 dB/oct) or brown (-6 dB/oct) noise, unit RMS."""
    white = rng.standard_normal(n)
    if color == "white":
        out = white
    else:
        spec = np.fft.rfft(white)
        f = np.fft.rfftfreq(n, 1.0 / SR)
        f[0] = f[1]
        spec *= (1.0 / np.sqrt(f)) if color == "pink" else (1.0 / f)
        spec[0] = 0.0
        out = np.fft.irfft(spec, n)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12)


def fft_filter(x: np.ndarray, lp: float | None = None, hp: float | None = None, order: int = 2,
               circular: bool = False) -> np.ndarray:
    """Zero-phase Butterworth-magnitude low/high-pass (any shape: (n,) or (n, ch))."""
    n = x.shape[0]
    size = n if circular else _next_fast(n + SR // 5)
    spec = np.fft.rfft(x, size, axis=0)
    f = np.fft.rfftfreq(size, 1.0 / SR)
    gain = np.ones_like(f)
    if lp:
        gain /= np.sqrt(1.0 + (f / lp) ** (2 * order))
    if hp:
        gain /= np.sqrt(1.0 + (hp / np.maximum(f, 1e-3)) ** (2 * order))
    if x.ndim == 2:
        gain = gain[:, None]
    return np.fft.irfft(spec * gain, size, axis=0)[:n]


def bell_eq(x: np.ndarray, centre: float, octaves: float, db: float, circular: bool = False) -> np.ndarray:
    """Broad zero-phase peaking EQ (log-gaussian) - used to carve a pocket for the voice."""
    n = x.shape[0]
    size = n if circular else _next_fast(n + SR // 5)
    spec = np.fft.rfft(x, size, axis=0)
    f = np.maximum(np.fft.rfftfreq(size, 1.0 / SR), 1.0)
    gain = 10 ** (db / 20 * np.exp(-0.5 * (np.log2(f / centre) / octaves) ** 2))
    if x.ndim == 2:
        gain = gain[:, None]
    return np.fft.irfft(spec * gain, size, axis=0)[:n]


def sweep_bandpass(x: np.ndarray, centre: np.ndarray, width_oct: float, frame: int = 2048) -> np.ndarray:
    """Band-pass whose centre frequency follows ``centre`` (Hz per sample), via STFT."""
    hop = frame // 4
    n = len(x)
    win = np.hanning(frame + 1)[:-1]
    padded = np.concatenate([np.zeros(frame), x, np.zeros(frame)])
    f = np.maximum(np.fft.rfftfreq(frame, 1.0 / SR), 1.0)
    out = np.zeros_like(padded)
    norm = np.zeros_like(padded)
    for start in range(0, len(padded) - frame, hop):
        mid = min(max(start + frame // 2 - frame, 0), n - 1)
        spec = np.fft.rfft(padded[start:start + frame] * win)
        spec *= np.exp(-0.5 * (np.log2(f / centre[mid]) / width_oct) ** 2)
        out[start:start + frame] += np.fft.irfft(spec, frame) * win
        norm[start:start + frame] += win ** 2
    return (out / np.maximum(norm, 1e-6))[frame:frame + n]


def saturate(x: np.ndarray, drive: float) -> np.ndarray:
    return np.tanh(drive * x) / np.tanh(drive)


def pan(mono: np.ndarray, position: np.ndarray | float) -> np.ndarray:
    """Constant-power pan, position -1 (left) .. +1 (right)."""
    p = (np.asarray(position, dtype=float) + 1.0) * np.pi / 4
    return np.stack([mono * np.cos(p), mono * np.sin(p)], axis=1)


def reverb_ir(rt60: float, seconds: float, damping: float, predelay: float, seed: int) -> np.ndarray:
    """Stereo, decorrelated, exponentially decaying noise IR with high-frequency damping."""
    rng = np.random.default_rng(seed)
    t = _t(seconds)
    ir = rng.standard_normal((len(t), 2)) * np.exp(-6.91 * t / rt60)[:, None]
    ir = fft_filter(ir, lp=damping, order=1)
    ir[: int(predelay * SR)] = 0.0
    return ir / np.sqrt(np.sum(ir ** 2) / 2)


def convolve(x: np.ndarray, ir: np.ndarray, circular: bool = False) -> np.ndarray:
    """Stereo convolution (mono input feeds both IR channels). ``circular`` wraps the tail."""
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n = x.shape[0]
    size = n if circular else _next_fast(n + ir.shape[0])
    out = np.fft.irfft(np.fft.rfft(x, size, axis=0) * np.fft.rfft(ir, size, axis=0), size, axis=0)
    return out[:n]


def reverb(x: np.ndarray, rt60: float, wet: float, damping: float = 5000.0, predelay: float = 0.02,
           seed: int = 1, circular: bool = False) -> np.ndarray:
    ir = reverb_ir(rt60, min(rt60 * 1.2, 8.0), damping, predelay, seed)
    if circular and ir.shape[0] > x.shape[0]:
        ir = ir[: x.shape[0]]
    dry = x if x.ndim == 2 else np.stack([x, x], axis=1)
    wet_sig = convolve(x, ir, circular=circular) * 0.35
    return (1.0 - wet) * dry + wet * wet_sig


def fades(x: np.ndarray, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    n = x.shape[0]
    env = np.ones(n)
    if fade_in > 0:
        k = min(n, int(fade_in * SR))
        env[:k] = np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    if fade_out > 0:
        k = min(n, int(fade_out * SR))
        env[n - k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    return x * (env[:, None] if x.ndim == 2 else env)


def normalise(x: np.ndarray, peak_db: float) -> np.ndarray:
    peak = float(np.max(np.abs(x))) or 1.0
    return (x / peak * 10 ** (peak_db / 20)).astype(np.float32)


def _sweep_phase(freq: np.ndarray) -> np.ndarray:
    return 2 * np.pi * np.cumsum(freq) / SR


# --------------------------------------------------------------------------- sounds

def whoosh(peak_at: float = 1.0, seconds: float = 1.9) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = _t(seconds)
    rise = np.clip(t / peak_at, 0, 1) ** 3
    fall = np.exp(-np.maximum(t - peak_at, 0) / 0.2)
    env = np.where(t < peak_at, rise, fall)
    shape = np.exp(-0.5 * ((t - peak_at) / 0.33) ** 2)            # where the sweep is brightest
    centre = 320.0 * (5200.0 / 320.0) ** shape
    air = sweep_bandpass(noise(len(t), "pink", rng), centre, width_oct=0.9) * env
    body = fft_filter(noise(len(t), "brown", rng), lp=140, order=3) * env ** 1.6 * 0.9
    swish = np.sin(_sweep_phase(220 - 120 * np.clip(t / seconds, 0, 1))) * env ** 2 * 0.12
    position = 0.85 * np.tanh((t - peak_at) / 0.28)
    stereo = pan(air / (np.max(np.abs(air)) + 1e-9) + swish, position) + pan(body / (np.max(np.abs(body)) + 1e-9), 0.0) * 0.55
    stereo = reverb(stereo, rt60=0.7, wet=0.22, damping=6000, seed=11)
    return normalise(fades(stereo, 0.0, 0.08), -1.0)


def impact(seconds: float = 5.0) -> np.ndarray:
    rng = np.random.default_rng(3)
    t = _t(seconds)
    freq = 30.0 + 72.0 * np.exp(-t / 0.16)                         # ~100 Hz -> 30 Hz drop
    attack = np.clip(t / 0.004, 0, 1)
    sub = saturate(np.sin(_sweep_phase(freq)) * attack * np.exp(-t / 0.95), 2.4)
    body = (0.6 * np.sin(2 * np.pi * 55 * t) + 0.35 * np.sin(2 * np.pi * 82.5 * t)) * attack * np.exp(-t / 0.35)
    thump = fft_filter(noise(len(t), "brown", rng), lp=380, order=2) * np.exp(-t / 0.11) * 0.9
    crack = fft_filter(noise(len(t), "white", rng), hp=1800, order=2) * np.exp(-t / 0.012) * 0.45
    mono = sub + 0.5 * saturate(body, 1.5) + thump + crack
    stereo = reverb(mono, rt60=3.2, wet=0.42, damping=2200, predelay=0.03, seed=5)
    return normalise(fades(stereo, 0.0, 0.6), -1.0)


def riser(seconds: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(11)
    t = _t(seconds)
    p = t / seconds
    centre = 300.0 * (7000.0 / 300.0) ** (p ** 1.6)
    sweep = sweep_bandpass(noise(len(t), "pink", rng), centre, width_oct=1.1) * p ** 2.2
    tone_f = 110.0 * 8.0 ** (p ** 1.4)
    tremolo = 0.6 + 0.4 * np.sin(_sweep_phase(4.0 + 14.0 * p ** 2))
    tone = saturate(np.sin(_sweep_phase(tone_f)), 1.8) * tremolo * p ** 2.5 * 0.35
    cymbal = fft_filter(noise(len(t), "white", rng), hp=3500, order=2) * np.exp(-(seconds - t) / 0.6)  # reversed
    mono = sweep / (np.max(np.abs(sweep)) + 1e-9) + tone + 0.35 * cymbal / (np.max(np.abs(cymbal)) + 1e-9)
    stereo = pan(mono, 0.25 * np.sin(2 * np.pi * 0.7 * t))
    stereo = reverb(stereo, rt60=1.2, wet=0.18, damping=7000, seed=13)
    return normalise(fades(stereo, 0.05, 0.02), -1.0)


def tension(seconds: float = 10.0) -> np.ndarray:
    rng = np.random.default_rng(17)
    t = _t(seconds)
    swell = 0.55 + 0.45 * np.sin(np.pi * t / seconds) ** 2
    sub = np.sin(2 * np.pi * 36.71 * t) * 0.8
    opening = np.clip(t / (seconds * 0.8), 0, 1)
    voices = []
    for k, (f0, detune) in enumerate(((73.42, 0.7), (77.78, -0.6), (110.0, 0.4))):
        partials = np.zeros_like(t)
        vib = 1 + 0.0025 * np.sin(2 * np.pi * (0.13 + 0.05 * k) * t + k)
        for h in range(1, 13):
            bright = np.exp(-((h * f0) / (260 + 900 * opening)) ** 2)
            partials += np.sin(_sweep_phase(h * (f0 + detune) * vib) + h * k) / h * bright
        voices.append(pan(partials, (-0.6, 0.6, 0.0)[k]))
    cluster = sum(voices) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.5 * t))[:, None]      # slow throb
    eerie = (np.sin(2 * np.pi * 587.33 * t) + 0.7 * np.sin(2 * np.pi * 622.25 * t)) \
        * (0.5 + 0.5 * np.sin(2 * np.pi * 0.23 * t)) * 0.05
    air = fft_filter(noise(len(t), "pink", rng), hp=2500, lp=7000) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t)) * 0.06
    mix = cluster / (np.max(np.abs(cluster)) + 1e-9) + pan(sub + eerie + air, 0.0)
    stereo = reverb(mix * swell[:, None], rt60=3.5, wet=0.35, damping=4000, seed=19)
    return normalise(fades(stereo, 2.5, 3.0), -1.0)


def shimmer(seconds: float = 3.2) -> np.ndarray:
    t = _t(seconds)
    mono = np.zeros_like(t)
    for i, f0 in enumerate((880.0, 1318.51, 1760.0)):
        onset = 0.12 * i
        tt = np.maximum(t - onset, 0)
        gate = (t >= onset).astype(float)
        for ratio, amp, decay in ((1.0, 1.0, 1.4), (2.76, 0.45, 0.6), (5.40, 0.25, 0.3), (8.93, 0.12, 0.18)):
            mono += gate * amp * np.sin(2 * np.pi * f0 * ratio * tt) * np.exp(-tt / decay) * np.clip(tt / 0.004, 0, 1)
    mono *= 0.85 + 0.15 * np.sin(2 * np.pi * 5.5 * t)
    stereo = pan(mono, 0.4 * np.sin(2 * np.pi * 0.6 * t))
    stereo = reverb(fft_filter(stereo, hp=400), rt60=3.0, wet=0.5, damping=9000, seed=23)
    return normalise(fades(stereo, 0.0, 0.5), -1.0)


def heartbeat(seconds: float = 3.4) -> np.ndarray:
    rng = np.random.default_rng(29)
    t = _t(seconds)
    mono = np.zeros_like(t)
    for start, amp in ((0.0, 1.0), (0.27, 0.7), (1.1, 1.0), (1.37, 0.7), (2.2, 1.0), (2.47, 0.7)):
        tt = np.maximum(t - start, 0)
        gate = (t >= start).astype(float)
        f = 44.0 + 22.0 * np.exp(-tt / 0.04)
        mono += gate * amp * np.sin(_sweep_phase(f * gate)) * np.exp(-tt / 0.075) * np.clip(tt / 0.003, 0, 1)
    mono = saturate(mono, 2.0) + fft_filter(noise(len(t), "brown", rng), lp=200) * 0.05
    stereo = reverb(fft_filter(mono, lp=320), rt60=0.8, wet=0.15, damping=1500, seed=31)
    return normalise(fades(stereo, 0.0, 0.3), -1.0)


# --------------------------------------------------------------------------- music bed

def _q(f: float, period: float) -> float:
    """Quantise a frequency so it completes a whole number of cycles per loop period."""
    return round(f * period) / period


def doc_drone(period: float = 64.0) -> np.ndarray:
    rng = np.random.default_rng(37)
    t = _t(period)
    n = len(t)
    chords = [  # Dm, Bb, F, C (root notes in Hz)
        (73.42, [146.83, 174.61, 220.00, 293.66]),
        (58.27, [116.54, 174.61, 233.08, 293.66]),
        (87.31, [130.81, 174.61, 220.00, 261.63]),
        (65.41, [130.81, 164.81, 196.00, 261.63]),
    ]
    seg = period / len(chords)
    brightness = 0.5 + 0.5 * np.sin(2 * np.pi * t / period * 2) ** 2          # breathing filter
    left = np.zeros(n)
    right = np.zeros(n)
    sub = np.zeros(n)
    plucks = np.zeros(n)
    for i, (root, notes) in enumerate(chords):
        centre = (i + 0.5) * seg
        dist = (t - centre + period / 2) % period - period / 2               # circular distance
        window = np.clip(1.25 - np.abs(dist) / (seg / 2), 0, 1)              # crossfaded, wraps around
        window = np.sin(window * np.pi / 2) ** 2
        for note in notes:
            for side, cents in ((0, -7.0), (1, 7.0)):
                f0 = note * 2 ** (cents / 1200)
                voice = np.zeros(n)
                for h in range(1, 11):
                    amp = 1.0 / h * np.exp(-((h * f0) / 1500.0) ** 2)
                    voice += amp * (1 + 0.6 * (h > 2) * (brightness - 0.5)) * np.sin(2 * np.pi * _q(h * f0, period) * t + h)
                (left if side == 0 else right)[:] += voice * window
        sub += np.sin(2 * np.pi * _q(root, period) * t) * window
        for b in range(int(seg / 2)):                                         # felt-piano ostinato
            onset = (i * seg + b * 2.0) % period
            tt = (t - onset) % period
            note = (root * 4, root * 6, root * 4, root * 5)[b % 4] if b % 2 == 0 else root * 3
            env = np.exp(-tt / 1.6) * np.clip(tt / 0.006, 0, 1) * (tt < 6.0)
            plucks += env * (np.sin(2 * np.pi * _q(note, period) * t) + 0.3 * np.sin(2 * np.pi * _q(2 * note, period) * t))
    pad = np.stack([left, right], axis=1)
    pad = pad / (np.max(np.abs(pad)) + 1e-9)
    air = fft_filter(noise(n, "pink", rng), hp=3000, lp=9000, circular=True)
    air = air / (np.max(np.abs(air)) + 1e-9) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t / period))
    mix = (pad * 0.75 + pan(sub / (np.max(np.abs(sub)) + 1e-9), 0.0) * 0.55
           + pan(fft_filter(plucks, lp=1800, circular=True) / (np.max(np.abs(plucks)) + 1e-9), 0.15) * 0.22
           + pan(air, 0.0) * 0.035)
    mix = reverb(mix, rt60=4.0, wet=0.4, damping=3500, predelay=0.04, seed=41, circular=True)
    mix = bell_eq(mix, centre=2500.0, octaves=0.7, db=-4.0, circular=True)    # room for the narration
    mix = fft_filter(mix, hp=28.0, order=2, circular=True)
    return normalise(mix, -4.0)


# --------------------------------------------------------------------------- cinematic layers (Phase 3)
# Transitions, impacts, tension/emotional beds, micro details and ambience loops. Beds and
# ambiences are built circularly (every partial completes whole cycles, circular filters and
# reverb), so they loop without a seam when the mixer repeats them under a long scene.

def _circ_noise(n: int, color: str, seed: int) -> np.ndarray:
    return noise(n, color, np.random.default_rng(seed))


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.max(np.abs(x)) + 1e-9)


def _slow_lfo(t: np.ndarray, period: float, cycles: int, phase: float = 0.0) -> np.ndarray:
    """0..1 LFO completing ``cycles`` whole cycles over a loop of ``period`` seconds."""
    return 0.5 + 0.5 * np.sin(2 * np.pi * cycles * t / period + phase)


def sub_drop(seconds: float = 2.6) -> np.ndarray:
    t = _t(seconds)
    freq = 26.0 + 52.0 * np.exp(-t / 0.35)
    body = saturate(np.sin(_sweep_phase(freq)) * np.clip(t / 0.01, 0, 1) * np.exp(-t / 1.1), 2.0)
    click = fft_filter(_circ_noise(len(t), "pink", 43), lp=900) * np.exp(-t / 0.02) * 0.25
    return normalise(fades(reverb(body + click, rt60=1.6, wet=0.2, damping=900, seed=44), 0.0, 0.4), -1.0)


def rumble(seconds: float = 4.5) -> np.ndarray:
    t = _t(seconds)
    env = np.clip(t / 0.4, 0, 1) * np.exp(-np.maximum(t - 0.4, 0) / 1.4)
    low = fft_filter(_circ_noise(len(t), "brown", 47), lp=110, order=3) * env
    grit = fft_filter(_circ_noise(len(t), "pink", 48), hp=150, lp=600) * env ** 2 * 0.15
    stereo = pan(_norm(low), 0.0) + pan(grit, 0.3 * np.sin(2 * np.pi * 0.4 * t))
    return normalise(fades(reverb(stereo, rt60=2.2, wet=0.3, damping=800, seed=49), 0.02, 0.8), -1.0)


def reverse_impact(seconds: float = 2.6) -> np.ndarray:
    """A boom's hall tail played backwards: swells up and stops dead on its anchor."""
    hit = impact(seconds + 0.4)[: int(seconds * SR)][::-1]
    t = _t(seconds)
    air = sweep_bandpass(_circ_noise(len(t), "pink", 53), 400 * (6000 / 400) ** (t / seconds) ** 2, 1.0)
    out = hit + pan(_norm(air) * (t / seconds) ** 3 * 0.35, 0.0)
    return normalise(fades(out, 0.3, 0.004), -1.0)


def sweep(seconds: float = 1.8, up: bool = True) -> np.ndarray:
    """Soft filtered-noise sweep: the gentle transition between related scenes."""
    t = _t(seconds)
    p = t / seconds if up else 1 - t / seconds
    centre = 250.0 * (6500.0 / 250.0) ** (p ** 1.3)
    env = np.sin(np.pi * np.clip(t / seconds, 0, 1)) ** 1.5
    air = sweep_bandpass(_circ_noise(len(t), "pink", 59 if up else 61), centre, 0.8) * env
    stereo = pan(_norm(air), 0.7 * (2 * t / seconds - 1))
    return normalise(fades(reverb(stereo, rt60=0.9, wet=0.25, damping=7000, seed=62), 0.05, 0.1), -1.0)


def whoosh_fast() -> np.ndarray:
    return whoosh(peak_at=0.45, seconds=0.95)


def whoosh_soft(seconds: float = 2.2) -> np.ndarray:
    t = _t(seconds)
    peak = 1.2
    env = np.where(t < peak, np.clip(t / peak, 0, 1) ** 2, np.exp(-(t - peak) / 0.35))
    centre = 300.0 * (2200.0 / 300.0) ** np.exp(-0.5 * ((t - peak) / 0.4) ** 2)
    air = sweep_bandpass(_circ_noise(len(t), "pink", 67), centre, 1.2) * env
    stereo = pan(_norm(air), 0.6 * np.tanh((t - peak) / 0.4))
    return normalise(fades(reverb(stereo, rt60=1.4, wet=0.35, damping=5000, seed=68), 0.0, 0.2), -1.0)


def falling(seconds: float = 2.4) -> np.ndarray:
    """Downward transition (after a climax): pitch and filter fall, energy drains away."""
    t = _t(seconds)
    p = t / seconds
    tone = saturate(np.sin(_sweep_phase(420.0 * (55.0 / 420.0) ** p)), 1.6) * (1 - p) ** 1.2 * 0.5
    air = sweep_bandpass(_circ_noise(len(t), "pink", 71), 5000.0 * (200.0 / 5000.0) ** p, 1.0) * (1 - p) ** 0.8
    stereo = pan(_norm(air) + tone, -0.5 * p)
    return normalise(fades(reverb(stereo, rt60=2.5, wet=0.35, damping=3000, seed=72), 0.02, 0.4), -1.0)


def hit_precise(seconds: float = 1.2) -> np.ndarray:
    """Tight, clean hit for science/technology: click, mid thump, short metallic ring."""
    t = _t(seconds)
    click = fft_filter(_circ_noise(len(t), "white", 73), hp=2500) * np.exp(-t / 0.004)
    thump = np.sin(_sweep_phase(160 * np.exp(-t / 0.05) + 60)) * np.exp(-t / 0.09)
    ring = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((1870, 0.3), (2930, 0.2), (4410, 0.12))) * np.exp(-t / 0.25)
    mono = 0.6 * click + thump + ring
    return normalise(fades(reverb(mono, rt60=0.8, wet=0.2, damping=8000, seed=74), 0.0, 0.2), -1.0)


def debris(seconds: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(79)
    t = _t(seconds)
    mono = np.zeros_like(t)
    for _ in range(140):
        at = seconds * rng.random() ** 1.8
        i = int(at * SR)
        n = int(rng.uniform(0.01, 0.06) * SR)
        if i + n >= len(t):
            continue
        grain = fft_filter(rng.standard_normal(n), hp=rng.uniform(300, 2500), lp=rng.uniform(3000, 9000))
        mono[i:i + n] += grain * np.exp(-np.arange(n) / (0.2 * n)) * (1 - at / seconds) * rng.uniform(0.2, 1)
    stereo = pan(mono, np.sin(2 * np.pi * 0.7 * t) * 0.5)
    return normalise(fades(reverb(stereo, rt60=1.5, wet=0.3, damping=6000, seed=80), 0.0, 0.3), -1.0)


def water_drip(seconds: float = 3.2) -> np.ndarray:
    t = _t(seconds)
    mono = np.zeros_like(t)
    for at, f0, a in ((0.15, 1250, 1.0), (0.9, 1580, 0.7), (1.55, 1100, 0.9), (2.4, 1420, 0.6)):
        tt = np.maximum(t - at, 0)
        gate = t >= at
        mono += gate * a * np.sin(_sweep_phase(gate * (f0 + 900 * np.exp(-tt / 0.012)))) * np.exp(-tt / 0.05)
    return normalise(reverb(pan(mono, 0.2), rt60=2.0, wet=0.45, damping=6000, seed=82), -1.0)


def door(seconds: float = 2.6) -> np.ndarray:
    """Old door: a creak (stick-slip resonance) then the latch thud."""
    rng = np.random.default_rng(83)
    t = _t(seconds)
    creak_t = t < 1.7
    f = 180 + 60 * np.sin(2 * np.pi * 0.9 * t) + 25 * rng.standard_normal(len(t)).cumsum() / np.sqrt(len(t))
    pulses = (np.sin(_sweep_phase(f)) > 0.97).astype(float)
    body = fft_filter(pulses, hp=200, lp=2500) * np.sin(np.pi * np.clip(t / 1.7, 0, 1)) * creak_t
    thud_t = np.maximum(t - 1.85, 0)
    thud = (t >= 1.85) * (np.sin(2 * np.pi * 70 * thud_t) * np.exp(-thud_t / 0.08)
                          + fft_filter(rng.standard_normal(len(t)), lp=1200) * np.exp(-thud_t / 0.02) * 0.4)
    return normalise(reverb(_norm(body) * 0.8 + thud, rt60=1.0, wet=0.25, damping=4000, seed=84), -1.0)


def machine(seconds: float = 3.2) -> np.ndarray:
    t = _t(seconds)
    gears = np.zeros_like(t)
    for k in range(int(seconds / 0.18)):
        tt = np.maximum(t - k * 0.18, 0)
        gears += (t >= k * 0.18) * fft_filter(_circ_noise(len(t), "white", 85 + k % 3), hp=1500) * np.exp(-tt / 0.006)
    servo = np.sin(_sweep_phase(600 + 250 * np.sin(2 * np.pi * 0.6 * t))) * 0.08
    hum = np.sin(2 * np.pi * 100 * t) * 0.1
    env = np.clip(t / 0.2, 0, 1) * np.clip((seconds - t) / 0.4, 0, 1)
    return normalise(reverb((0.5 * _norm(gears) + servo + hum) * env, rt60=0.9, wet=0.2, damping=6000, seed=86), -1.0)


def footsteps(seconds: float = 3.6) -> np.ndarray:
    rng = np.random.default_rng(89)
    t = _t(seconds)
    mono = np.zeros_like(t)
    for k, at in enumerate(np.arange(0.1, seconds - 0.4, 0.55)):
        tt = np.maximum(t - at, 0)
        gate = t >= at
        mono += gate * (np.sin(2 * np.pi * 90 * tt) * np.exp(-tt / 0.03) * 0.6
                        + fft_filter(rng.standard_normal(len(t)), hp=800, lp=5000) * np.exp(-tt / 0.045) * 0.5)
    return normalise(reverb(pan(mono, 0.1), rt60=0.7, wet=0.2, damping=5000, seed=90), -1.0)


def fire_crackle(seconds: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(91)
    t = _t(seconds)
    bed = fft_filter(rng.standard_normal(len(t)), lp=500) * 0.2
    pops = np.zeros_like(t)
    for at in rng.uniform(0, seconds - 0.05, 60):
        i = int(at * SR)
        n = int(0.004 * SR)
        pops[i:i + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (0.3 * n)) * rng.uniform(0.2, 1)
    mono = bed + fft_filter(pops, hp=1200)
    return normalise(fades(pan(mono, 0.0), 0.1, 0.3), -1.0)


# ---- beds (loopable)

def drone_low(period: float = 16.0) -> np.ndarray:
    t = _t(period)
    mono = np.zeros_like(t)
    for f, a in ((_q(36.71, period), 1.0), (_q(55.0, period), 0.55), (_q(73.42, period), 0.35), (_q(77.78, period), 0.2)):
        mono += a * np.sin(2 * np.pi * f * t + f)
    mono *= 0.75 + 0.25 * _slow_lfo(t, period, 2)
    air = fft_filter(_circ_noise(len(t), "brown", 93), lp=180, circular=True) * 0.3
    stereo = pan(saturate(_norm(mono), 1.3) + _norm(air) * 0.3, 0.0)
    return normalise(reverb(stereo, rt60=3.0, wet=0.3, damping=1500, seed=94, circular=True), -1.0)


def pulse(period: float = 7.2) -> np.ndarray:
    """Heartbeat-like low pulse (~67 bpm) for danger scenes; loops seamlessly."""
    t = _t(period)
    mono = np.zeros_like(t)
    for start in np.arange(0, period, 0.9):
        for off, a in ((0.0, 1.0), (0.22, 0.6)):
            tt = (t - start - off) % period
            mono += a * np.sin(2 * np.pi * (46 + 18 * np.exp(-tt / 0.04)) * tt) * np.exp(-tt / 0.09) * (tt < 0.6)
    stereo = pan(saturate(mono, 1.8), 0.0)
    return normalise(reverb(fft_filter(stereo, lp=300, circular=True), rt60=1.2, wet=0.2, damping=1200, seed=96,
                            circular=True), -1.0)


def metallic(period: float = 12.0) -> np.ndarray:
    """Bowed-metal tension: inharmonic partials beating slowly, with a faint scrape."""
    t = _t(period)
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for k, (f, a) in enumerate(((210.0, 1.0), (213.5, 0.8), (577.0, 0.45), (1131.0, 0.3), (1874.0, 0.18), (2683.0, 0.1))):
        fq = _q(f, period)
        swell = _slow_lfo(t, period, 1 + k % 2, phase=k)
        (left if k % 2 == 0 else right)[:] += a * np.sin(2 * np.pi * fq * t + k) * swell
    scrape = fft_filter(_circ_noise(len(t), "pink", 97), hp=2000, lp=6000, circular=True) * _slow_lfo(t, period, 3) * 0.08
    stereo = np.stack([left, right], axis=1) / 2.2 + pan(scrape, 0.0)
    return normalise(reverb(stereo, rt60=4.0, wet=0.45, damping=6000, seed=98, circular=True), -1.0)


def swell(seconds: float = 4.0) -> np.ndarray:
    """Orchestral-style crescendo (string ensemble, brightening) that ends on its anchor."""
    t = _t(seconds)
    p = t / seconds
    env = p ** 2.2
    mono_l = np.zeros_like(t)
    mono_r = np.zeros_like(t)
    for i, f0 in enumerate((110.0, 164.81, 220.0, 261.63, 329.63)):
        for side, det in ((0, -4.0), (1, 4.0)):
            f = f0 * 2 ** (det / 1200) * (1 + 0.003 * np.sin(2 * np.pi * 5.2 * t + i))
            voice = sum(np.sin(_sweep_phase(h * f)) / h * np.exp(-((h * f0) / (500 + 2500 * p)) ** 2) for h in range(1, 12))
            (mono_l if side == 0 else mono_r)[:] += voice
    stereo = np.stack([mono_l, mono_r], axis=1) * env[:, None]
    stereo = reverb(stereo / (np.max(np.abs(stereo)) + 1e-9), rt60=2.8, wet=0.35, damping=5000, seed=100)
    return normalise(fades(stereo, 0.2, 0.02), -1.0)


def pad(period: float = 24.0) -> np.ndarray:
    """Warm emotional pad (Am - F - C - G), loops seamlessly."""
    t = _t(period)
    chords = ((220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (196.0, 261.63, 329.63), (196.0, 246.94, 293.66))
    seg = period / len(chords)
    out = np.zeros((len(t), 2))
    for i, notes in enumerate(chords):
        dist = (t - (i + 0.5) * seg + period / 2) % period - period / 2
        window = np.sin(np.clip(1.3 - np.abs(dist) / (seg / 2), 0, 1) * np.pi / 2) ** 2
        for j, f0 in enumerate(notes):
            for side, cents in ((0, -6.0), (1, 6.0)):
                f = _q(f0 * 2 ** (cents / 1200), period)
                v = sum(np.sin(2 * np.pi * _q(h * f, period) * t + h + j) / h ** 1.5 for h in range(1, 7))
                out[:, side] += v * window
    out = fft_filter(out, lp=2200, circular=True)
    return normalise(reverb(out / np.max(np.abs(out)), rt60=4.0, wet=0.45, damping=3500, seed=102, circular=True), -1.0)


def _piano_note(t: np.ndarray, f: float, at: float, period: float, decay: float = 2.2) -> np.ndarray:
    tt = (t - at) % period
    env = np.exp(-tt / decay) * np.clip(tt / 0.004, 0, 1) * (tt < 7.0)
    partials = sum(a * np.sin(2 * np.pi * _q(f * h * (1 + 0.0004 * h * h), period) * t) for h, a in
                   ((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.1), (5, 0.05)))
    return partials * env


def piano(period: float = 16.0) -> np.ndarray:
    """Soft felt-piano texture: a sparse A-minor figure, far back in a warm room; loops."""
    t = _t(period)
    mono = np.zeros_like(t)
    figure = ((0.0, 440.0), (1.0, 523.25), (2.0, 659.25), (4.0, 587.33), (6.0, 523.25),
              (8.0, 349.23), (9.0, 440.0), (10.0, 523.25), (12.0, 493.88), (14.0, 392.0))
    for at, f in figure:
        mono += _piano_note(t, f, at, period) + 0.5 * _piano_note(t, f / 2, at, period, 3.0)
    stereo = pan(fft_filter(mono, lp=2600, circular=True), 0.15)
    return normalise(reverb(stereo, rt60=2.6, wet=0.4, damping=4000, seed=104, circular=True), -1.0)


def music_emotional(period: float = 48.0) -> np.ndarray:
    """Emotional music bed: the warm pad under the felt piano, with a soft sub; seamless loop."""
    t = _t(period)
    p = pad(period / 2)
    p = np.concatenate([p, p])[: len(t)]
    k = piano(period / 3)
    k = np.concatenate([k, k, k])[: len(t)]
    sub = pan(np.sin(2 * np.pi * _q(55.0, period) * t) * (0.6 + 0.4 * _slow_lfo(t, period, 4)), 0.0) * 0.25
    mix = 0.7 * p + 0.55 * k + sub
    mix = bell_eq(mix, centre=2500.0, octaves=0.7, db=-4.0, circular=True)
    return normalise(mix, -4.0)


# ---- ambience loops (synthetic; recordings in assets/ambience take precedence)

def amb_space(period: float = 30.0) -> np.ndarray:
    t = _t(period)
    drone = sum(a * np.sin(2 * np.pi * _q(f, period) * t + f) for f, a in ((32.7, 1.0), (49.0, 0.5), (65.4, 0.25)))
    drone *= 0.7 + 0.3 * _slow_lfo(t, period, 1)
    cosmic = sweep_bandpass(_circ_noise(len(t), "pink", 107), 250 * (900 / 250) ** _slow_lfo(t, period, 2), 0.7)
    glints = sum(np.sin(2 * np.pi * _q(f, period) * t) * np.clip(np.sin(2 * np.pi * c * t / period + f), 0, 1) ** 8
                 for f, c in ((1760.0, 3), (2349.3, 2), (2637.0, 5))) * 0.05
    stereo = pan(_norm(drone) * 0.8, 0.0) + pan(_norm(cosmic) * 0.35, 0.5 * np.sin(2 * np.pi * t / period)) \
        + pan(glints, -0.4)
    return normalise(reverb(stereo, rt60=6.0, wet=0.5, damping=4000, seed=108, circular=True), -1.0)


def amb_deep(period: float = 30.0) -> np.ndarray:
    t = _t(period)
    rumble_ = fft_filter(_circ_noise(len(t), "brown", 109), lp=160, order=3, circular=True)
    air = fft_filter(_circ_noise(len(t), "pink", 110), hp=300, lp=1500, circular=True) * 0.15
    drone = (np.sin(2 * np.pi * _q(55.0, period) * t) + 0.5 * np.sin(2 * np.pi * _q(82.4, period) * t)) * 0.3
    mono = (_norm(rumble_) + air + drone) * (0.7 + 0.3 * _slow_lfo(t, period, 2))
    return normalise(reverb(pan(mono, 0.0), rt60=4.5, wet=0.4, damping=1800, seed=111, circular=True), -1.0)


def amb_industrial(period: float = 24.0) -> np.ndarray:
    t = _t(period)
    hum = sum(a * np.sin(2 * np.pi * _q(f, period) * t) for f, a in ((50, 1.0), (100, 0.6), (150, 0.3), (250, 0.12)))
    machinery = fft_filter(_circ_noise(len(t), "brown", 113), hp=80, lp=900, circular=True) * (0.6 + 0.4 * _slow_lfo(t, period, 6))
    clank = np.zeros_like(t)
    for at in np.arange(0.0, period, 1.5):
        tt = (t - at) % period
        clank += fft_filter(_circ_noise(len(t), "white", 114), hp=900, lp=4000, circular=True) * np.exp(-tt / 0.03) * 0.25
    stereo = pan(_norm(hum) * 0.4 + _norm(machinery) * 0.6, 0.0) + pan(clank, 0.4)
    return normalise(reverb(stereo, rt60=2.5, wet=0.4, damping=3000, seed=115, circular=True), -1.0)


def amb_lab(period: float = 20.0) -> np.ndarray:
    """Subtle mechanical/electronic room tone: ventilation, faint mains hum, soft ticking."""
    t = _t(period)
    vent = fft_filter(_circ_noise(len(t), "pink", 117), hp=120, lp=1600, circular=True)
    hum = (np.sin(2 * np.pi * 60 * t) + 0.4 * np.sin(2 * np.pi * 120 * t)) * 0.08
    whine = np.sin(2 * np.pi * _q(9500, period) * t) * 0.006
    ticks = np.zeros_like(t)
    for at in np.arange(0.0, period, 0.5):
        tt = (t - at) % period
        ticks += np.sin(2 * np.pi * 3200 * tt) * np.exp(-tt / 0.002) * 0.12
    stereo = pan(_norm(vent) * 0.5 + hum + whine, 0.0) + pan(ticks, 0.5)
    return normalise(reverb(stereo, rt60=0.9, wet=0.2, damping=6000, seed=118, circular=True), -1.0)


def amb_wind(period: float = 30.0) -> np.ndarray:
    t = _t(period)
    gust = 0.35 + 0.65 * _slow_lfo(t, period, 3) * _slow_lfo(t, period, 5, 1.0)
    centre = 350 * (1400 / 350) ** gust
    left = sweep_bandpass(_circ_noise(len(t), "pink", 119), centre, 1.3)
    right = sweep_bandpass(_circ_noise(len(t), "pink", 120), centre, 1.3)
    stereo = np.stack([left, right], axis=1) * gust[:, None]
    return normalise(stereo, -1.0)


def amb_ocean(period: float = 32.0) -> np.ndarray:
    t = _t(period)
    swell_ = _slow_lfo(t, period, 5) ** 2
    surf = fft_filter(_circ_noise(len(t), "pink", 121), lp=600 + 2400 * swell_.mean(), circular=True) * (0.3 + 0.7 * swell_)
    hiss = fft_filter(_circ_noise(len(t), "white", 122), hp=2500, lp=8000, circular=True) * swell_ ** 3 * 0.15
    return normalise(pan(_norm(surf) + hiss, 0.2 * np.sin(2 * np.pi * t / period)), -1.0)


def amb_water(period: float = 24.0) -> np.ndarray:
    t = _t(period)
    flow = fft_filter(_circ_noise(len(t), "white", 123), hp=400, lp=5000, circular=True) * (0.8 + 0.2 * _slow_lfo(t, period, 7))
    return normalise(reverb(pan(_norm(flow) * 0.6, 0.0), rt60=0.8, wet=0.2, damping=7000, seed=124, circular=True), -1.0)


def amb_forest(period: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(125)
    t = _t(period)
    base = amb_wind(period) * 0.35
    chirps = np.zeros_like(t)
    for at in rng.uniform(0, period, 18):
        tt = (t - at) % period
        f = rng.uniform(2500, 4500)
        chirps += np.sin(_sweep_phase(f + 800 * np.sin(2 * np.pi * 18 * tt))) * np.exp(-tt / 0.06) * (tt < 0.3) * rng.uniform(0.2, 0.6)
    return normalise(base + reverb(pan(chirps * 0.3, 0.3), rt60=1.5, wet=0.4, damping=8000, seed=126, circular=True), -1.0)


def amb_fire(period: float = 20.0) -> np.ndarray:
    t = _t(period)
    crackle = np.concatenate([fire_crackle(4.0)] * int(np.ceil(period / 4.0)))[: len(t)]
    roar = fft_filter(_circ_noise(len(t), "brown", 127), lp=300, circular=True) * 0.5
    return normalise(crackle + pan(_norm(roar) * 0.5, 0.0), -1.0)


_doc_drone_once = functools.lru_cache(maxsize=1)(doc_drone)   # music_epic's fallback is the same bed

SOUNDS = {
    "whoosh": whoosh, "impact": impact, "boom": impact, "riser": riser, "tension": tension,
    "shimmer": shimmer, "heartbeat": heartbeat, "doc_drone": _doc_drone_once,
    # impacts / transitions
    "sub_drop": sub_drop, "rumble": rumble, "reverse_impact": reverse_impact, "sweep": sweep,
    "whoosh_fast": whoosh_fast, "whoosh_soft": whoosh_soft, "falling": falling, "hit_precise": hit_precise,
    # micro details
    "debris": debris, "water_drip": water_drip, "door": door, "machine": machine, "footsteps": footsteps,
    "fire": fire_crackle,
    # tension / emotional beds and one-shots
    "drone_low": drone_low, "pulse": pulse, "metallic": metallic, "swell": swell, "pad": pad, "piano": piano,
    # music
    "music_emotional": music_emotional, "music_epic": _doc_drone_once,
    # ambience loops
    "amb_space": amb_space, "amb_deep": amb_deep, "amb_industrial": amb_industrial, "amb_lab": amb_lab,
    "amb_wind": amb_wind, "amb_ocean": amb_ocean, "amb_river": amb_water, "amb_cave": amb_deep,
    "amb_forest": amb_forest, "amb_fire": amb_fire,
}


def write_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    """24-bit PCM WAV (stereo float input in -1..1)."""
    data = np.clip(np.round(np.asarray(audio, dtype=np.float64) * 8388607.0), -8388608, 8388607).astype("<i4")
    raw = data.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(audio.shape[1] if audio.ndim == 2 else 1)
        fh.setsampwidth(3)
        fh.setframerate(sr)
        fh.writeframes(raw)
