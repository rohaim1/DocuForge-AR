"""Microsoft Edge neural voices via the free ``edge-tts`` package (no API key).

Default voice for DocuForge-AR is ``ar-EG-ShakirNeural``. Word boundaries streamed by the
service are kept as a secondary timing source (used if Whisper is unavailable).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from pathlib import Path

import edge_tts

from docuforge.core.fsutil import temp_path_for

from .base import TTSError, TTSProvider, TTSResult, VoiceSettings, WordTiming

log = logging.getLogger(__name__)

_TICKS_PER_SECOND = 10_000_000  # edge-tts offsets are in 100 ns units


class EdgeTTSProvider(TTSProvider):
    name = "edge"
    audio_extension = ".mp3"

    def __init__(
        self,
        proxy: str | None = "auto",
        retries: int = 4,
        retry_backoff: float = 2.0,
        connect_timeout: int = 15,
        receive_timeout: int = 60,
        **options,
    ):
        super().__init__(**options)
        # aiohttp ignores HTTPS_PROXY by default; honour it explicitly so the provider
        # works behind corporate proxies and sandboxed CI the same way as at home.
        if proxy == "auto":
            proxy = (
                os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
                or os.environ.get("ALL_PROXY") or os.environ.get("all_proxy") or None
            )
        self.proxy = proxy
        self.retries = max(1, int(retries))
        self.retry_backoff = float(retry_backoff)
        self.connect_timeout = int(connect_timeout)
        self.receive_timeout = int(receive_timeout)
        self._supported = set(inspect.signature(edge_tts.Communicate).parameters)

    def identity(self) -> dict:
        # Library version is deliberately excluded: upgrading edge-tts must not force a
        # re-render of every finished scene in a long project.
        return {"provider": self.name}

    def synthesize(self, text: str, voice: VoiceSettings, output_path: Path) -> TTSResult:
        output_path = Path(output_path)
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                words = asyncio.run(self._synthesize_once(text, voice, output_path))
                return TTSResult(audio_path=output_path, words=words, meta={"attempts": attempt})
            except Exception as exc:  # network errors, NoAudioReceived, timeouts...
                last_error = exc
                if attempt < self.retries:
                    delay = self.retry_backoff * (2 ** (attempt - 1))
                    log.warning(
                        "edge-tts attempt %d/%d failed (%s: %s); retrying in %.1fs",
                        attempt, self.retries, type(exc).__name__, exc, delay,
                    )
                    time.sleep(delay)
        raise TTSError(f"edge-tts failed after {self.retries} attempts: {last_error}") from last_error

    async def _synthesize_once(self, text: str, voice: VoiceSettings, output_path: Path) -> list[WordTiming]:
        kwargs = {
            "rate": f"{voice.rate:+d}%",
            "pitch": f"{voice.pitch:+d}Hz",
            "volume": f"{voice.volume:+d}%",
            "boundary": "WordBoundary",
            "proxy": self.proxy,
            "connect_timeout": self.connect_timeout,
            "receive_timeout": self.receive_timeout,
        }
        kwargs = {k: v for k, v in kwargs.items() if k in self._supported}
        communicate = edge_tts.Communicate(text, voice.voice, **kwargs)

        tmp = temp_path_for(output_path)
        words: list[WordTiming] = []
        audio_bytes = 0
        try:
            with open(tmp, "wb") as fh:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        fh.write(chunk["data"])
                        audio_bytes += len(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        start = chunk["offset"] / _TICKS_PER_SECOND
                        words.append(WordTiming(chunk["text"], start, start + chunk["duration"] / _TICKS_PER_SECOND))
            if audio_bytes == 0:
                raise TTSError("edge-tts returned no audio")
            os.replace(tmp, output_path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return words
