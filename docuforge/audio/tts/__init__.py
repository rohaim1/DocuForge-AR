"""TTS provider registry.

Built-in providers are imported lazily, so a missing optional dependency (e.g. edge-tts)
only matters if that provider is actually selected. Third-party/future providers::

    from docuforge.audio.tts import TTSProvider, register_provider

    @register_provider
    class GeminiTTSProvider(TTSProvider):
        name = "gemini"
        ...
"""

from __future__ import annotations

import importlib

from .base import TTSError, TTSProvider, TTSResult, VoiceSettings, WordTiming

__all__ = [
    "TTSError", "TTSProvider", "TTSResult", "VoiceSettings", "WordTiming",
    "register_provider", "create_provider", "available_providers",
]

_REGISTRY: dict[str, type[TTSProvider]] = {}

# name -> "module:Class", imported on first use
_BUILTIN: dict[str, str] = {
    "edge": "docuforge.audio.tts.edge:EdgeTTSProvider",
}


def register_provider(cls: type[TTSProvider]) -> type[TTSProvider]:
    if not (isinstance(cls, type) and issubclass(cls, TTSProvider)) or not cls.name:
        raise TypeError("register_provider expects a TTSProvider subclass with a non-empty 'name'")
    _REGISTRY[cls.name] = cls
    return cls


def _resolve(name: str) -> type[TTSProvider]:
    if name in _REGISTRY:
        return _REGISTRY[name]
    spec = _BUILTIN.get(name)
    if spec is None:
        raise TTSError(f"Unknown TTS provider '{name}'. Available: {', '.join(available_providers())}")
    module_name, class_name = spec.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise TTSError(f"TTS provider '{name}' needs a missing dependency: {exc}") from exc
    cls = getattr(module, class_name)
    _REGISTRY.setdefault(name, cls)
    return cls


def create_provider(name: str, **options) -> TTSProvider:
    return _resolve(name)(**options)


def available_providers() -> list[str]:
    return sorted(set(_BUILTIN) | set(_REGISTRY))
