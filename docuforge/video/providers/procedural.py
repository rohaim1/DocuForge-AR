"""The always-available last resort: a procedural "Dark Technical Grid" background."""

from __future__ import annotations

from ..procedural import PLATE_VERSION, seed_for, style_for
from .base import ProviderContext, Shot, VisualProvider, register_visual_provider


@register_visual_provider
class ProceduralProvider(VisualProvider):
    name = "procedural"

    def find(self, scene, ctx: ProviderContext) -> list[Shot]:
        style = style_for(scene.mood, scene.visual.style)
        seed = seed_for(scene.id, style)
        return [Shot(kind="procedural", origin="procedural", style=style, seed=seed,
                     identity=f"procedural:v{PLATE_VERSION}:{style}:{seed}")]
