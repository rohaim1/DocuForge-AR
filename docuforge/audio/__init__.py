"""Phase 1: the audio engine (narration, timing, music, SFX, mastering)."""

from .config import AudioConfig, build_config
from .engine import AudioEngine, EngineError, EngineResult
from .script import Scene, Script, ScriptError, load_script, parse_script

__all__ = [
    "AudioConfig", "build_config", "AudioEngine", "EngineError", "EngineResult",
    "Scene", "Script", "ScriptError", "load_script", "parse_script",
]
