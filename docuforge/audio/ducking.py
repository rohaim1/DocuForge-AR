"""Deterministic, look-ahead auto-ducking.

We know exactly when narration happens (from the timeline), so instead of a reactive
sidechain compressor we draw a gain envelope for the music:

* the duck starts ``attack`` seconds *before* each line (a compressor cannot look ahead),
* the music swells back over ``release`` seconds in dramatic pauses,
* gaps shorter than ``min_gap`` stay ducked, so short breaths do not make the music pump,
* each scene's mood can lift the swell in the pause that follows it, and the sound designer can
  set the music a little higher (climax) or lower (emotional pause) under a scene's narration.

Ramps are linear in dB (perceptually smooth). The envelope becomes an FFmpeg ``volume``
expression evaluated every 256 samples (~5 ms at 48 kHz), so there is no zipper noise.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import DuckingConfig


@dataclass
class SpeechRegion:
    start: float
    end: float
    swell_after_db: float = 0.0
    duck_offset_db: float = 0.0     # added to the ducked level under this region (music only)


def merge_regions(regions: list[SpeechRegion], min_gap: float) -> list[SpeechRegion]:
    merged: list[SpeechRegion] = []
    for region in sorted(regions, key=lambda r: r.start):
        if merged and region.start - merged[-1].end < min_gap:
            last = merged[-1]
            merged[-1] = SpeechRegion(last.start, max(last.end, region.end), region.swell_after_db,
                                      max(last.duck_offset_db, region.duck_offset_db))
        else:
            merged.append(SpeechRegion(region.start, region.end, region.swell_after_db, region.duck_offset_db))
    return merged


def build_envelope(regions: list[SpeechRegion], duration: float, cfg: DuckingConfig) -> list[tuple[float, float]]:
    """Breakpoints ``(time_s, gain_db)`` of a piecewise-linear music gain curve."""
    return duck_points(regions, duration, open_db=cfg.music_db, ducked_db=cfg.ducked_db, attack=cfg.attack,
                       release=cfg.release, min_gap=cfg.min_gap, swell=True)


def build_sfx_envelope(regions: list[SpeechRegion], duration: float,
                       cfg: DuckingConfig) -> list[tuple[float, float]]:
    """Gain curve of the sound-effects bus: 0 dB in pauses, ``sfx_ducked_db`` under narration."""
    return duck_points(regions, duration, open_db=0.0, ducked_db=cfg.sfx_ducked_db, attack=cfg.sfx_attack,
                       release=cfg.sfx_release, min_gap=cfg.min_gap, swell=False)


def _groups(regions: list[SpeechRegion], min_gap: float) -> list[list[SpeechRegion]]:
    """Regions closer than ``min_gap`` stay in one ducked group (no pumping on short breaths)."""
    groups: list[list[SpeechRegion]] = []
    for region in sorted(regions, key=lambda r: r.start):
        if groups and region.start - max(r.end for r in groups[-1]) < min_gap:
            groups[-1].append(region)
        else:
            groups.append([region])
    return groups


def duck_points(regions: list[SpeechRegion], duration: float, *, open_db: float, ducked_db: float, attack: float,
                release: float, min_gap: float, swell: bool) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = [(0.0, open_db)]
    level = open_db
    for group in _groups(regions, min_gap):
        first = group[0]
        duck_from = max(points[-1][0], first.start - attack)
        duck_at = max(duck_from, first.start)
        points.append((duck_from, level))
        end = duck_at
        for k, region in enumerate(group):
            under = min(open_db, ducked_db + (region.duck_offset_db if swell else 0.0))
            start = duck_at if k == 0 else max(end, region.start)
            points.append((start, under))          # within a group the level glides across the short gap
            end = max(start, region.end)
            points.append((end, under))
        level = open_db + (group[-1].swell_after_db if swell else 0.0)
        points.append((min(duration, end + release), level))
    points.append((duration, level))

    cleaned: list[tuple[float, float]] = []
    for t, db in points:
        t = min(max(0.0, t), duration)
        if cleaned and t < cleaned[-1][0]:
            t = cleaned[-1][0]
        if cleaned and abs(t - cleaned[-1][0]) < 1e-9 and abs(db - cleaned[-1][1]) < 1e-9:
            continue
        cleaned.append((t, db))
    return cleaned


def gain_at(points: list[tuple[float, float]], t: float) -> float:
    """Reference evaluation of the envelope (used by tests and QA)."""
    if t >= points[-1][0]:
        return points[-1][1]
    for (t0, d0), (t1, d1) in zip(points, points[1:]):
        if t0 <= t < t1:
            return d0 + (d1 - d0) * (t - t0) / (t1 - t0)
    return points[0][1]


def _num(x: float) -> str:
    text = f"{x:.4f}".rstrip("0").rstrip(".")
    text = "0" if text in ("-0", "") else text
    return f"({text})" if text.startswith("-") else text


def envelope_expression(points: list[tuple[float, float]]) -> str:
    """FFmpeg expression of the envelope in dB: a flat sum of gated segments.

    A flat sum (not nested ``if()``) keeps the parser's recursion depth constant, so a
    two-hour documentary with hundreds of scenes is as safe as a 40-second test.
    """
    terms: list[str] = []
    for (t0, d0), (t1, d1) in zip(points, points[1:]):
        if t1 - t0 <= 1e-9:
            continue
        gate = f"gte(t,{_num(t0)})*lt(t,{_num(t1)})"
        if abs(d1 - d0) < 1e-9:
            terms.append(f"{gate}*{_num(d0)}")
        else:
            slope = (d1 - d0) / (t1 - t0)
            terms.append(f"{gate}*({_num(d0)}+{_num(slope)}*(t-{_num(t0)}))")
    t_last, d_last = points[-1]
    terms.append(f"gte(t,{_num(t_last)})*{_num(d_last)}")
    return "+".join(terms)
