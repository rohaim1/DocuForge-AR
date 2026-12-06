"""Per-scene AI pictures outside a full render: preview and single-scene regeneration.

``generate_scene_images`` asks the AI provider (Gemini -> Hugging Face -> Pollinations, falling
through per image) for a scene's pictures with exactly the cache keys the video engine uses, so a
picture approved in the preview is the one the final render shows. ``regenerate=True`` bumps the
scene's counter in ``<project>/image_regen.json``: the next picture gets a new seed (a new image
of the same prompt) and the video engine reads the same counter, so nothing else is re-processed.
"""

from __future__ import annotations

import logging
from pathlib import Path

from docuforge.core.fsutil import atomic_write_json, read_json

from .config import VideoConfig, build_video_config
from .providers.ai import AIImageError, AIImageProvider
from .providers.base import ProviderContext

log = logging.getLogger(__name__)

REGEN_FILE = "image_regen.json"


def load_salts(project_dir: Path) -> dict[str, int]:
    path = Path(project_dir) / REGEN_FILE
    try:
        data = read_json(path) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return {str(k): int(v) for k, v in data.items() if isinstance(v, int) and v >= 0}


def bump_salt(project_dir: Path, scene_id: str) -> int:
    salts = load_salts(project_dir)
    salts[scene_id] = salts.get(scene_id, 0) + 1
    Path(project_dir).mkdir(parents=True, exist_ok=True)
    atomic_write_json(Path(project_dir) / REGEN_FILE, salts)
    return salts[scene_id]


def prompts_of(scene) -> list[str]:
    """English prompts of a script scene: ``visual_prompt`` then ``visual.prompt(s)``."""
    out: list[str] = []
    raw = getattr(scene, "visual_prompt", None)
    out += [raw] if isinstance(raw, str) else list(raw or [])
    visual = getattr(scene, "visual", None) or {}
    extra = visual.get("prompts", visual.get("prompt")) if isinstance(visual, dict) else None
    out += [extra] if isinstance(extra, str) else list(extra or [])
    seen, unique = set(), []
    for p in (x.strip() for x in out if isinstance(x, str) and x.strip()):
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def generate_scene_images(project_dir: Path, scene, cfg: VideoConfig | None = None, *, regenerate: bool = False,
                          limit: int = 1, provider: AIImageProvider | None = None) -> dict:
    """Pictures for one scene. Returns {"images": [...], "errors": [...], "salt": n, "degradations": [...]}"""
    project_dir = Path(project_dir)
    cfg = cfg or build_video_config()
    prompts = prompts_of(scene)
    salt = bump_salt(project_dir, scene.id) if regenerate else load_salts(project_dir).get(scene.id, 0)
    result = {"scene_id": scene.id, "salt": salt, "images": [], "errors": [], "degradations": []}
    if not prompts:
        result["errors"].append("scene has no visual_prompt")
        return result
    ai = provider or AIImageProvider()
    ctx = ProviderContext(cfg, project_dir, [], [], project_dir / "cache", seed_salt={scene.id: salt})
    for index, prompt in enumerate(prompts[:max(1, limit)]):
        try:
            shot = ai.generate(scene.id, prompt, index, "", ctx, salt=salt)
        except AIImageError as exc:
            result["errors"].append(str(exc))
            log.warning("[%s] image %d failed: %s", scene.id, index, exc)
            continue
        result["images"].append({"index": index, "prompt": prompt, "path": str(shot.path),
                                 "width": shot.width, "height": shot.height, "credit": shot.credit})
    result["degradations"] = list(ctx.degradations)
    return result
