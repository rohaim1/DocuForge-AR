"""Visual providers: local files, AI images, Pexels (optional), procedural backgrounds."""

from .base import (IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, ProviderContext, Shot, VisualProvider,
                   create_visual_provider, register_visual_provider, visual_provider_names)
from .ai import AIImageError, AIImageProvider
from .local import LocalProvider, inspect_media, scene_files
from .pexels import PexelsProvider
from .procedural import ProceduralProvider

__all__ = [
    "IMAGE_EXTENSIONS", "VIDEO_EXTENSIONS", "ProviderContext", "Shot", "VisualProvider", "LocalProvider",
    "AIImageProvider", "AIImageError",
    "PexelsProvider", "ProceduralProvider", "create_visual_provider", "register_visual_provider",
    "visual_provider_names", "inspect_media", "scene_files",
]
