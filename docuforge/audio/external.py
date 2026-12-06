"""External voiceover: a ready-made narration file (Google AI Studio, ElevenLabs, a human
recording...) instead of TTS.

The whole file is transcribed once with faster-whisper (word timestamps) and aligned onto the
script's words, which tells where every scene starts and ends. The file is then cut at the real
pauses between scenes into one stem per scene, so the rest of the engine (ducking, music, SFX,
mastering, QA, ``timestamps.json``) runs exactly as with TTS. The speaker's own pacing is kept:
``pause_after`` from the script is not imposed between scenes (only after the last one).

Without Whisper the file is split at the silences closest to where each scene should end by
text length, and word timings are estimated inside each scene.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from docuforge.core.ffmpeg import probe_audio
from docuforge.core.fsutil import sha256_file, sha256_json

from .alignment import AlignedWord, RecognizedWord, WhisperAligner, align_to_script, estimate_words, tokenize_script
from .config import AudioConfig
from .pcm import load_mono, trim_silence, write_wav_mono16
from .script import Scene
from .state import StateStore
from .voiceover import MIN_SPEECH_SECONDS, SceneAudio, SceneSlot, Timeline, frame_align_padding

log = logging.getLogger(__name__)

EXTERNAL_VERSION = 1
BLOCK_SECONDS = 0.01          # resolution of the pause search
MIN_SCENE_GAP = 0.08          # shortest silence treated as the pause between two scenes
FALLBACK_MIN_GAP = 0.25       # without Whisper only clear pauses are scene-boundary candidates
GAP_SEARCH = 0.6              # seconds searched around Whisper's boundary for the real pause
PROMPT_CHARS = 400            # Whisper's initial prompt only conditions the first 30 s window


class ExternalVoiceoverError(RuntimeError):
    pass


@dataclass
class ExternalTiming:
    words: list[dict]          # stem-relative seconds, per-scene indices
    source: str                # whisper | estimated
    match_ratio: float
    transcript: str = ""


@dataclass
class ExternalSplit:
    audios: dict[str, SceneAudio]
    timings: dict[str, ExternalTiming]
    info: dict = field(default_factory=dict)


def _block_peaks_db(samples: np.ndarray, sr: int) -> np.ndarray:
    block = max(1, int(sr * BLOCK_SECONDS))
    n = int(np.ceil(len(samples) / block))
    padded = np.zeros(n * block, dtype=np.float32)
    padded[: len(samples)] = np.abs(samples)
    peaks = padded.reshape(n, block).max(axis=1)
    return 20.0 * np.log10(np.maximum(peaks, 1e-9))


def quiet_threshold_db(peaks_db: np.ndarray, floor_db: float) -> float:
    """Silence threshold that also works for recordings with room tone: 8 dB over the noise
    floor (10th percentile of block peaks), never below ``floor_db`` and at least 20 dB under
    the loud parts of the voice."""
    if peaks_db.size == 0:
        return floor_db
    noise = float(np.percentile(peaks_db, 10))
    loud = float(np.percentile(peaks_db, 95))
    return min(max(floor_db, noise + 8.0), loud - 20.0)


def quiet_runs(peaks_db: np.ndarray, threshold_db: float, min_blocks: int) -> list[tuple[int, int]]:
    """[start, end) block ranges at least ``min_blocks`` long whose peaks stay under the threshold."""
    quiet = np.concatenate([[False], peaks_db < threshold_db, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    runs = list(zip(edges[::2].tolist(), edges[1::2].tolist()))
    return [(a, b) for a, b in runs if b - a >= min_blocks]


def _best_gap(runs: list[tuple[int, int]], lo: int, hi: int, target: float) -> tuple[int, int] | None:
    """The quiet run with the most blocks inside [lo, hi) (ties: closest to ``target``), whole:
    a long pause can reach past the search window, and its real edges are the scene edges."""
    best, best_key = None, None
    for a, b in runs:
        a2, b2 = max(a, lo), min(b, hi)
        if b2 <= a2:
            continue
        key = (b2 - a2, -abs((a + b) / 2 - target))
        if best_key is None or key > best_key:
            best, best_key = (a, b), key
    return best


def split_voiceover(path: Path, scenes: list[Scene], cfg: AudioConfig, scenes_dir: Path, work_dir: Path,
                    state: StateStore, aligner: WhisperAligner | None, degradations: list[str]) -> ExternalSplit:
    path = Path(path)
    if not path.is_file():
        raise ExternalVoiceoverError(f"voiceover file not found: {path}")
    sr = cfg.stem_sample_rate
    started = time.monotonic()
    try:
        info = probe_audio(path)
        samples = load_mono(path, sr)
    except Exception as exc:
        raise ExternalVoiceoverError(f"cannot decode voiceover {path.name}: {exc}") from exc
    file_sha = sha256_file(path)

    peaks = _block_peaks_db(samples, sr)
    threshold = quiet_threshold_db(peaks, cfg.trim_threshold_db)
    trimmed = trim_silence(samples, sr, threshold, cfg.head_pad, cfg.tail_pad)
    if not trimmed.audible or len(trimmed.samples) < MIN_SPEECH_SECONDS * sr:
        raise ExternalVoiceoverError(f"voiceover {path.name} is silent")
    body = trimmed.samples
    body_path = work_dir / "external_voice.wav"
    write_wav_mono16(body_path, body, sr)
    span = (trimmed.lead / sr, (len(body) - trimmed.trail) / sr)
    log.info("External voiceover %s: %.2fs (%s, %d Hz, %d ch), speech %.2fs after trimming, "
             "silence threshold %.1f dBFS", path.name, info.duration, info.codec, info.sample_rate,
             info.channels, span[1] - span[0], threshold)

    per_scene = [tokenize_script(s.text) for s in scenes]
    if any(not tokens for tokens in per_scene):
        empty = [s.id for s, t in zip(scenes, per_scene) if not t]
        raise ExternalVoiceoverError(f"scene(s) without words cannot be located in a voiceover: {', '.join(empty)}")
    all_tokens = [t for tokens in per_scene for t in tokens]
    owner = np.repeat(np.arange(len(scenes)), [len(t) for t in per_scene])

    recognized, transcript = _transcribe(body_path, scenes, cfg, state, aligner, file_sha, threshold,
                                         degradations)
    body_peaks = _block_peaks_db(body, sr)
    runs = quiet_runs(body_peaks, threshold, max(1, round(MIN_SCENE_GAP / BLOCK_SECONDS)))
    starts = np.zeros(len(scenes))
    ends = np.zeros(len(scenes))
    if recognized:
        words, ratio = align_to_script(all_tokens, recognized, *span)
        source = "whisper"
        for i in range(len(scenes)):
            idx = np.flatnonzero(owner == i)
            starts[i], ends[i] = words[idx[0]].start, words[idx[-1]].end
        _snap_to_pauses(starts, ends, runs, span)
        if np.min(np.diff(np.r_[starts, span[1]])) < MIN_SPEECH_SECONDS:
            # Whisper missed a whole scene (e.g. the recording skips or reorders it): a stem of
            # nothing would break the timeline, so split at the pauses instead.
            degradations.append("Whisper could not locate every scene in the voiceover; scenes split at "
                                "pauses by text length")
            log.warning("Whisper left a scene with no audio; splitting the voiceover at its pauses instead")
            source, words = "estimated", []
            _split_by_silence(starts, ends, per_scene, body_peaks, threshold, span)
        if ratio < 0.3:
            degradations.append(f"voiceover matched only {ratio:.0%} of the script words; check that "
                                "the recording reads this script")
            log.warning("Whisper/script agreement is low (%.0f%%). Heard: %s", ratio * 100, transcript[:300])
    else:
        source, ratio, words = "estimated", 0.0, []
        _split_by_silence(starts, ends, per_scene, body_peaks, threshold, span)
    starts[0], ends[-1] = span[0], span[1]   # energy-based ends of the whole narration

    # Contiguous cuts in the middle of each pause; every stem keeps its share of the silence.
    cuts = [0] + [int(round((ends[i] + starts[i + 1]) / 2 * sr)) for i in range(len(scenes) - 1)] + [len(body)]
    audios: dict[str, SceneAudio] = {}
    timings: dict[str, ExternalTiming] = {}
    for i, scene in enumerate(scenes):
        a, b = cuts[i], cuts[i + 1]
        stem = body[a:b]
        wav_path = scenes_dir / f"{scene.id}.wav"
        write_wav_mono16(wav_path, stem, sr)
        lead = min(max(0, int(round(starts[i] * sr)) - a), len(stem))
        trail = min(max(0, b - int(round(ends[i] * sr))), len(stem) - lead)
        audios[scene.id] = SceneAudio(
            scene_id=scene.id, wav_path=wav_path, raw_path=path, samples=len(stem), sample_rate=sr,
            lead=lead, trail=trail, voice={"provider": "external", "file": path.name},
            sha256=sha256_file(wav_path), cached=False,
        )
        offset = a / sr
        s0, s1 = starts[i], ends[i]
        if words:
            mine = [words[j] for j in np.flatnonzero(owner == i)]
            scene_words = [_clamped(k, w, s0, s1) for k, w in enumerate(mine)]
            matched = sum(1 for w in mine if w.source == "matched") / len(mine)
        else:
            scene_words = estimate_words(per_scene[i], s0, s1)
            matched = 0.0
        heard = " ".join(w.word for w in recognized if a / sr <= w.start < b / sr)
        timings[scene.id] = ExternalTiming([w.to_dict(-offset) for w in scene_words], source, matched, heard)
        log.info("[%s] voiceover %.2f-%.2fs (speech %.2f-%.2fs), %d words, %.0f%% matched",
                 scene.id, a / sr, b / sr, s0, s1, len(scene_words), matched * 100)

    split_info = {
        "source": "external", "file": path.name, "path": str(path.resolve()), "sha256": file_sha,
        "duration": round(info.duration, 3), "speech": [round(span[0], 3), round(span[1], 3)], "silence_threshold_db": round(threshold, 1),
        "scene_split": source, "match_ratio": round(ratio, 3), "seconds": round(time.monotonic() - started, 2),
    }
    return ExternalSplit(audios, timings, split_info)


def _clamped(index: int, w: AlignedWord, lo: float, hi: float) -> AlignedWord:
    s = min(max(w.start, lo), hi)
    return AlignedWord(index, w.word, s, min(max(w.end, s), hi), w.source, w.confidence)


def _transcribe(body_path: Path, scenes: list[Scene], cfg: AudioConfig, state: StateStore,
                aligner: WhisperAligner | None, file_sha: str, threshold: float,
                degradations: list[str]) -> tuple[list[RecognizedWord], str]:
    if aligner is None:
        log.info("Whisper disabled: splitting the voiceover at its pauses by text length")
        return [], ""
    prompt = " ".join(s.text for s in scenes)[:PROMPT_CHARS]
    key = sha256_json({"v": EXTERNAL_VERSION, "file": file_sha, "sr": cfg.stem_sample_rate,
                       "trim": [round(threshold, 2), cfg.head_pad, cfg.tail_pad],
                       "whisper": aligner.fingerprint_part(),
                       "prompt": prompt if cfg.whisper.use_script_prompt else None})
    cached = state.get("external", "transcription")
    if cached and cached.get("key") == key:
        log.info("Voiceover transcription from checkpoint (%d words)", len(cached["words"]))
        return [RecognizedWord(**w) for w in cached["words"]], cached.get("transcript", "")
    try:
        t = time.monotonic()
        words, transcript = aligner.transcribe(body_path, prompt)
        log.info("Whisper: %d words recognised in the voiceover (%.1fs)", len(words), time.monotonic() - t)
    except Exception as exc:
        reason = aligner.load_error or f"{type(exc).__name__}: {exc}"
        degradations.append(f"Whisper unavailable for the voiceover ({reason}); scenes split at pauses "
                            "by text length")
        log.warning("Whisper failed on the voiceover: %s", reason)
        return [], ""
    state.put("external", "transcription", {
        "key": key, "transcript": transcript,
        "words": [{"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
                   "probability": None if w.probability is None else round(w.probability, 4)} for w in words],
    })
    return words, transcript


def _snap_to_pauses(starts: np.ndarray, ends: np.ndarray, runs: list[tuple[int, int]],
                    span: tuple[float, float]) -> None:
    """Move each Whisper boundary onto the real pause next to it (Whisper's word edges are
    often 0.1-0.3 s off); boundaries with no pause stay where Whisper put them."""
    for i in range(len(starts) - 1):
        e, s = ends[i], max(starts[i + 1], ends[i])
        lo = int((max(span[0], e - GAP_SEARCH)) / BLOCK_SECONDS)
        hi = int(np.ceil(min(span[1], s + GAP_SEARCH) / BLOCK_SECONDS))
        gap = _best_gap(runs, lo, hi, (e + s) / 2 / BLOCK_SECONDS)
        if gap is not None:
            ends[i], starts[i + 1] = gap[0] * BLOCK_SECONDS, gap[1] * BLOCK_SECONDS
        else:
            mid = (e + s) / 2
            ends[i], starts[i + 1] = min(e, mid), max(s, mid)
    for i in range(len(starts)):  # keep every scene non-empty and in order
        if i:
            starts[i] = max(starts[i], ends[i - 1])
        ends[i] = max(ends[i], starts[i])


def _split_by_silence(starts: np.ndarray, ends: np.ndarray, per_scene: list[list[str]], peaks_db: np.ndarray,
                      threshold: float, span: tuple[float, float]) -> None:
    """No Whisper: put each boundary in the clear pause closest to where it falls by text length."""
    weights = np.array([sum(max(1, len(t)) for t in tokens) for tokens in per_scene], dtype=float)
    targets = span[0] + (span[1] - span[0]) * np.cumsum(weights)[:-1] / weights.sum()
    runs = quiet_runs(peaks_db, threshold, max(1, round(FALLBACK_MIN_GAP / BLOCK_SECONDS)))
    runs = [(a, b) for a, b in runs if a * BLOCK_SECONDS > span[0] and b * BLOCK_SECONDS < span[1]]
    used = -1
    for i, target in enumerate(targets):
        best = None
        for k, (a, b) in enumerate(runs):
            if k <= used:
                continue
            mid = (a + b) / 2 * BLOCK_SECONDS
            if best is None or abs(mid - target) < abs(best[1] - target):
                best = (k, mid)
        if best is not None and abs(best[1] - target) < (span[1] - span[0]) / (2 * len(per_scene)):
            used = best[0]
            a, b = runs[used]
            ends[i], starts[i + 1] = a * BLOCK_SECONDS, b * BLOCK_SECONDS
        else:
            ends[i] = starts[i + 1] = float(target)
    for i in range(1, len(starts)):
        starts[i] = max(starts[i], ends[i - 1])
        ends[i - 1] = min(ends[i - 1], starts[i])


def build_external_timeline(scenes: list[Scene], audios: dict[str, SceneAudio], cfg: AudioConfig) -> Timeline:
    """Stems back to back (the pauses are inside them), intro/outro padding around the narration."""
    sr = cfg.stem_sample_rate
    first = audios[scenes[0].id]
    silence_before = max(0, round(cfg.intro_padding * sr) - first.lead)
    pos = silence_before
    slots: list[SceneSlot] = []
    for i, scene in enumerate(scenes):
        audio = audios[scene.id]
        clip_start = pos
        speech_end = clip_start + audio.samples - audio.trail
        silence_after = 0
        if i + 1 == len(scenes):
            silence_after = max(0, round(scene.pause_after * sr) - audio.trail) + round(cfg.outro_padding * sr)
        pos = clip_start + audio.samples + silence_after
        slots.append(SceneSlot(
            scene_id=scene.id, mood=scene.mood, pause_after=scene.pause_after, clip_start=clip_start,
            clip_samples=audio.samples, speech_start=clip_start + audio.lead, speech_end=speech_end,
            pause_end=speech_end + round(scene.pause_after * sr), silence_after=silence_after,
        ))
    pad = frame_align_padding(pos, sr, cfg.frame_align_fps)
    if pad:
        slots[-1].silence_after += pad
        pos += pad
    for slot, nxt in zip(slots, slots[1:]):  # the speaker's real pause
        slot.pause_end = nxt.speech_start
        slot.pause_after = round((nxt.speech_start - slot.speech_end) / sr, 3)
    slots[-1].pause_end = min(slots[-1].pause_end, pos)
    return Timeline(sample_rate=sr, silence_before=silence_before, slots=slots, total_samples=pos)
