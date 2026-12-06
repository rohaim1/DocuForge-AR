"""Visual provider interface.

A provider turns a scene (text, mood, visual hints) into one or more *shots*: a local image,
a local video clip, or a procedural background. Providers are tried in the configured order
(default ``local -> ai -> pexels -> procedural``). The user's own files win outright; otherwise
generated images (``ai``) and stock footage (``pexels``) share the scene's shot budget, and
the procedural backgrounds are used only when nothing else is available. A provider that is
unavailable (no API key, no network) or fails simply returns nothing, so the engine never stops.

Adding a provider (e.g. another stock-footage API) only needs a subclass and the decorator::

    @register_visual_provider
    class MyProvider(VisualProvider):
        name = "mystock"
        def find(self, scene, ctx): ...
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".gif")


@dataclass
class Shot:
    kind: str                       # image | video | procedural
    origin: str                     # e.g. local:assets, pexels, procedural
    path: Path | None = None
    style: str | None = None        # procedural style
    seed: int = 0
    width: int = 0
    height: int = 0
    duration: float | None = None   # seconds (video clips)
    start: float = 0.0              # seconds skipped at the start of a video clip
    credit: dict | None = None
    identity: str = ""              # stable content fingerprint for checkpoints

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "origin": self.origin, "path": str(self.path) if self.path else None,
            "style": self.style, "seed": self.seed, "width": self.width, "height": self.height,
            "duration": self.duration, "start": self.start, "credit": self.credit,
        }


@dataclass
class ProviderContext:
    cfg: object                      # VideoConfig
    project_dir: Path
    search_dirs: list[Path]          # folders searched for <scene_id>.* (first wins)
    base_dirs: list[Path]            # folders relative visual.file paths are resolved against
    cache_dir: Path
    used: set = field(default_factory=set)            # stock ids already used (no repeats)
    degradations: list = field(default_factory=list)  # human readable, end up in the report
    validate: Callable[[Path], Shot | None] | None = None
    budget: int = 0                  # shots this provider may add to the current scene (0 = its own choice)
    seed_salt: dict = field(default_factory=dict)     # scene id -> regeneration count (new AI picture)


class VisualProvider(ABC):
    name: str = "base"

    def available(self) -> tuple[bool, str]:
        """(usable, reason). Unavailable providers are skipped without error."""
        return True, ""

    def wants(self, scene, ctx: ProviderContext) -> bool:
        """Whether this provider would try to supply shots for the scene (used to share a
        scene's shot budget between generated images and stock footage)."""
        return True

    @abstractmethod
    def find(self, scene, ctx: ProviderContext) -> list[Shot]:
        """Shots for this scene, in order, or an empty list to let the next provider try."""


_REGISTRY: dict[str, type[VisualProvider]] = {}


def register_visual_provider(cls: type[VisualProvider]) -> type[VisualProvider]:
    _REGISTRY[cls.name] = cls
    return cls


def visual_provider_names() -> list[str]:
    return sorted(_REGISTRY)


def create_visual_provider(name: str, **kwargs) -> VisualProvider:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown visual provider '{name}' (known: {', '.join(visual_provider_names())})")
    return _REGISTRY[name](**kwargs)
