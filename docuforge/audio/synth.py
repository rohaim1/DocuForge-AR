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

All generators are deterministic (fixed seeds) and return float32 arrays of shape (n, 2).
"""

from __future__ import annotations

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


SOUNDS = {
    "whoosh": whoosh, "impact": impact, "boom": impact, "riser": riser, "tension": tension,
    "shimmer": shimmer, "heartbeat": heartbeat, "doc_drone": doc_drone,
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
