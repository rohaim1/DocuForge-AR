"""Word timing: faster-whisper on CPU, aligned back onto the *script* words.

Whisper's own transcript is only used for its timings. Each script word gets a time from
the matching recognised word; script words Whisper missed or misspelled are interpolated
between their neighbours. The output therefore always lists exactly the words of the
script (what subtitles need), whatever Whisper heard.

Fallback chain per scene (never blocks the master audio):
    whisper  ->  TTS provider word boundaries  ->  proportional estimate
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .config import WhisperConfig
from .pcm import load_mono
from .tts import WordTiming

log = logging.getLogger(__name__)

ALIGNER_VERSION = 2   # part of the alignment checkpoint fingerprint
WHISPER_PAD_SECONDS = 0.5

_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # tashkeel + tatweel
_NON_WORD = re.compile(r"[^\w]", flags=re.UNICODE)
_CHAR_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})


def normalize_token(token: str) -> str:
    text = _DIACRITICS.sub("", token).translate(_CHAR_MAP)
    return _NON_WORD.sub("", text).replace("_", "").lower()


def tokenize_script(text: str) -> list[str]:
    """Whitespace tokens; punctuation-only tokens (…, —) are glued to the previous word."""
    tokens: list[str] = []
    for raw in text.split():
        if not normalize_token(raw) and tokens:
            tokens[-1] = f"{tokens[-1]} {raw}"
        elif normalize_token(raw):
            tokens.append(raw)
    return tokens


@dataclass
class RecognizedWord:
    word: str
    start: float
    end: float
    probability: float | None = None


@dataclass
class AlignedWord:
    index: int
    word: str
    start: float
    end: float
    source: str                     # matched | fuzzy | distributed | interpolated | estimated
    confidence: float | None = None

    def to_dict(self, offset: float = 0.0) -> dict:
        data = asdict(self)
        data["start"] = round(self.start + offset, 3)
        data["end"] = round(self.end + offset, 3)
        if self.confidence is not None:
            data["confidence"] = round(self.confidence, 3)
        else:
            data.pop("confidence")
        return data


def _weights(tokens: list[str]) -> list[float]:
    return [max(1.0, float(len(normalize_token(t)))) for t in tokens]


def _distribute(tokens: list[str], t0: float, t1: float) -> list[tuple[float, float]]:
    """Split [t0, t1] across tokens proportionally to their letter count."""
    if not tokens:
        return []
    t1 = max(t1, t0)
    weights = _weights(tokens)
    total = sum(weights)
    spans, cursor = [], t0
    for w in weights:
        nxt = cursor + (t1 - t0) * w / total
        spans.append((cursor, nxt))
        cursor = nxt
    return spans


def estimate_words(tokens: list[str], span_start: float, span_end: float) -> list[AlignedWord]:
    return [
        AlignedWord(i, tok, s, e, "estimated")
        for i, (tok, (s, e)) in enumerate(zip(tokens, _distribute(tokens, span_start, span_end)))
    ]


def align_to_script(
    tokens: list[str],
    recognized: list[RecognizedWord],
    span_start: float,
    span_end: float,
) -> tuple[list[AlignedWord], float]:
    """Map recognised word timings onto script tokens. Returns (words, match_ratio)."""
    rec = [w for w in recognized if normalize_token(w.word)]
    if not tokens:
        return [], 0.0
    if not rec:
        return estimate_words(tokens, span_start, span_end), 0.0

    a = [normalize_token(t) for t in tokens]
    b = [normalize_token(w.word) for w in rec]
    slots: list[tuple[float, float, str, float | None] | None] = [None] * len(tokens)

    matcher = SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = rec[j1 + k]
                slots[i1 + k] = (w.start, w.end, "matched", w.probability)
        elif tag == "replace":
            if i2 - i1 == j2 - j1:  # same word count: treat as misrecognised words, 1:1
                for k in range(i2 - i1):
                    w = rec[j1 + k]
                    slots[i1 + k] = (w.start, w.end, "fuzzy", w.probability)
            else:  # different segmentation: share the recognised span by letter count
                for k, (s, e) in enumerate(_distribute(tokens[i1:i2], rec[j1].start, rec[j2 - 1].end)):
                    slots[i1 + k] = (s, e, "distributed", None)
        # "delete": script words with no recognised counterpart -> interpolated below
        # "insert": recognised words not in the script -> ignored

    # Fill unmatched runs between their timed neighbours.
    i = 0
    while i < len(tokens):
        if slots[i] is not None:
            i += 1
            continue
        j = i
        while j < len(tokens) and slots[j] is None:
            j += 1
        left = slots[i - 1][1] if i > 0 else span_start
        right = slots[j][0] if j < len(tokens) else span_end
        for k, (s, e) in enumerate(_distribute(tokens[i:j], left, max(left, right))):
            slots[i + k] = (s, e, "interpolated", None)
        i = j

    words: list[AlignedWord] = []
    for idx, (tok, slot) in enumerate(zip(tokens, slots)):
        s, e, src, conf = slot  # type: ignore[misc]
        s = min(max(s, span_start), span_end)
        if words:
            s = max(s, words[-1].start)  # starts never go backwards
        e = min(max(e, s), span_end)
        words.append(AlignedWord(idx, tok, s, e, src, conf))
    matched = sum(1 for w in words if w.source == "matched")
    return words, matched / len(tokens)


class WhisperAligner:
    """Lazy faster-whisper wrapper. A load failure disables Whisper for the rest of the run
    (instead of retrying a missing model for every scene) and is reported."""

    def __init__(self, cfg: WhisperConfig):
        self.cfg = cfg
        self._model = None
        self.load_error: str | None = None
        self.load_seconds: float = 0.0

    @property
    def label(self) -> str:
        return f"faster-whisper:{self.cfg.model}:{self.cfg.compute_type}"

    def fingerprint_part(self) -> dict:
        return {"model": self.cfg.model, "compute": self.cfg.compute_type, "lang": self.cfg.language,
                "prompt": self.cfg.use_script_prompt, "beam": self.cfg.beam_size, "v": ALIGNER_VERSION}

    @property
    def available(self) -> bool:
        return self.load_error is None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if self.load_error:
            raise RuntimeError(self.load_error)
        started = time.monotonic()
        try:
            from faster_whisper import WhisperModel

            log.info("Loading Whisper model '%s' (%s, CPU)...", self.cfg.model, self.cfg.compute_type)
            self._model = WhisperModel(
                self.cfg.model, device="cpu", compute_type=self.cfg.compute_type,
                cpu_threads=int(self.cfg.cpu_threads or 0), download_root=self.cfg.download_root,
            )
        except Exception as exc:  # ImportError, download/network errors, corrupt model...
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.error("Whisper unavailable, falling back to TTS/estimated timings: %s", self.load_error)
            raise
        self.load_seconds = time.monotonic() - started
        log.info("Whisper model ready in %.1fs", self.load_seconds)
        return self._model

    def transcribe(self, wav_path: Path, prompt: str | None) -> tuple[list[RecognizedWord], str]:
        model = self._ensure_model()
        # Stems are trimmed tight; Whisper tends to drop a first word that starts at sample 0,
        # so give it some silence on both sides and shift the timings back afterwards.
        pad = np.zeros(int(WHISPER_PAD_SECONDS * 16000), dtype=np.float32)
        audio = np.concatenate([pad, load_mono(wav_path, 16000), pad])
        clip_end = len(audio) / 16000 - 2 * WHISPER_PAD_SECONDS
        segments, _info = model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            word_timestamps=True,
            initial_prompt=prompt if self.cfg.use_script_prompt else None,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        words: list[RecognizedWord] = []
        texts: list[str] = []
        for segment in segments:  # generator: decoding happens here
            texts.append(segment.text.strip())
            for w in segment.words or []:
                start = min(max(0.0, float(w.start) - WHISPER_PAD_SECONDS), clip_end)
                end = min(max(start, float(w.end) - WHISPER_PAD_SECONDS), clip_end)
                words.append(RecognizedWord(w.word.strip(), start, end, float(w.probability)))
        return words, " ".join(t for t in texts if t)


def tts_words_as_recognized(words: list[WordTiming]) -> list[RecognizedWord]:
    return [RecognizedWord(w.word, w.start, w.end, None) for w in words]
