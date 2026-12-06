"""Optional Pexels B-roll provider (https://www.pexels.com/api/).

Active only when ``PEXELS_API_KEY`` is set (environment or ``.env``) and the scene has a
``visual.query`` (English keywords work best). Without a key, or when the API or network
fails, it returns nothing and the engine falls back to procedural backgrounds: it never
stops a render.

Search results and downloads are cached in ``projects/<name>/cache/pexels/`` so re-runs
need no network, and every clip used is credited in ``output/visual_credits.json``.
``PEXELS_API_BASE`` overrides the API address (used by the offline tests).
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from docuforge import __version__
from docuforge.core.fsutil import atomic_write_json, read_json, temp_path_for

from .base import ProviderContext, Shot, VisualProvider, register_visual_provider
from .local import inspect_media

log = logging.getLogger(__name__)

API_BASE = "https://api.pexels.com"
MAX_DOWNLOAD_BYTES = 400 * 1024 * 1024
LICENSE_URL = "https://www.pexels.com/license/"


class PexelsError(RuntimeError):
    pass


@register_visual_provider
class PexelsProvider(VisualProvider):
    name = "pexels"

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = (api_key if api_key is not None else os.environ.get("PEXELS_API_KEY", "")).strip()
        self.base_url = (base_url or os.environ.get("PEXELS_API_BASE") or API_BASE).rstrip("/")
        self._disabled_reason = ""

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "PEXELS_API_KEY is not set"
        if self._disabled_reason:
            return False, self._disabled_reason
        return True, ""

    # ------------------------------------------------------------------ search
    def wants(self, scene, ctx: ProviderContext) -> bool:
        return bool(scene.visual.queries) and ctx.cfg.providers.pexels.enabled and self.available()[0]

    def find(self, scene, ctx: ProviderContext) -> list[Shot]:
        ok, _ = self.available()
        pcfg = ctx.cfg.providers.pexels
        if not ok or not pcfg.enabled or not scene.visual.queries:
            return []
        seconds = scene.segment_end - scene.segment_start
        wanted = max(1, min(int(pcfg.max_shots), int(seconds // 5.0) or 1))
        if ctx.budget:
            wanted = min(wanted, ctx.budget)
        cache = ctx.cache_dir / "pexels"
        shots: list[Shot] = []
        for query in scene.visual.queries:
            try:
                candidates = self._candidates(query, ctx, cache)
            except PexelsError as exc:
                ctx.degradations.append(f"[{scene.id}] Pexels search failed for '{query}': {exc}")
                log.warning("[%s] Pexels search failed for '%s': %s", scene.id, query, exc)
                if "401" in str(exc) or "403" in str(exc):
                    self._disabled_reason = f"API key rejected ({exc})"
                    break
                continue
            for item in candidates:
                if len(shots) >= wanted:
                    break
                key = f"{item['kind']}:{item['id']}"
                if key in ctx.used:
                    continue
                try:
                    path = self._download(item, cache)
                    shot = inspect_media(path, "pexels")
                except (PexelsError, ValueError, OSError) as exc:
                    log.warning("[%s] Pexels %s %s unusable: %s", scene.id, item["kind"], item["id"], exc)
                    continue
                shot.credit = {
                    "provider": "Pexels", "id": item["id"], "kind": item["kind"], "query": query,
                    "author": item.get("author"), "author_url": item.get("author_url"),
                    "page_url": item.get("page_url"), "license": LICENSE_URL,
                }
                ctx.used.add(key)
                shots.append(shot)
            if len(shots) >= wanted:
                break
        if shots:
            log.info("[%s] Pexels: %d shot(s) for %s", scene.id, len(shots), scene.visual.queries)
        return shots

    def _candidates(self, query: str, ctx: ProviderContext, cache: Path) -> list[dict]:
        pcfg = ctx.cfg.providers.pexels
        index_path = cache / "index.json"
        index = read_json(index_path) if index_path.is_file() else {}
        key = f"{pcfg.media}|{query.lower()}"
        if key not in index:
            items: list[dict] = []
            if pcfg.media in ("auto", "video"):
                data = self._get("/videos/search", {"query": query, "orientation": "landscape",
                                                     "per_page": pcfg.per_page}, pcfg)
                items += self._parse_videos(data, pcfg.min_video_seconds)
            if pcfg.media in ("auto", "photo"):
                data = self._get("/v1/search", {"query": query, "orientation": "landscape",
                                                 "per_page": pcfg.per_page}, pcfg)
                items += self._parse_photos(data)
            index[key] = items
            atomic_write_json(index_path, index)
        return index[key]

    def _get(self, path: str, params: dict, pcfg) -> dict:
        url = f"{self.base_url}{path}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers={
            "Authorization": self.api_key, "User-Agent": f"DocuForge-AR/{__version__}",
            "Accept": "application/json"})
        last: Exception | None = None
        for attempt in range(int(pcfg.retries) + 1):
            try:
                with urllib.request.urlopen(request, timeout=pcfg.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 401, 403, 404):
                    raise PexelsError(f"HTTP {exc.code}") from exc
                last = exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last = exc
            if attempt < int(pcfg.retries):
                time.sleep(min(8.0, 1.5 * 2 ** attempt))
        raise PexelsError(str(last))

    @staticmethod
    def _parse_videos(data: dict, min_seconds: float) -> list[dict]:
        items = []
        for video in data.get("videos") or []:
            if float(video.get("duration") or 0) < min_seconds:
                continue
            files = [f for f in video.get("video_files") or []
                     if f.get("link") and str(f.get("file_type", "video/mp4")).endswith("mp4") and f.get("width")]
            if not files:
                continue
            # smallest file that is at least Full HD wide, else the largest one available
            hd = sorted((f for f in files if int(f["width"]) >= 1920), key=lambda f: int(f["width"]))
            best = hd[0] if hd else max(files, key=lambda f: int(f["width"]))
            user = video.get("user") or {}
            items.append({"kind": "video", "id": video.get("id"), "url": best["link"], "ext": ".mp4",
                          "width": best.get("width"), "height": best.get("height"),
                          "duration": video.get("duration"), "author": user.get("name"),
                          "author_url": user.get("url"), "page_url": video.get("url")})
        return items

    @staticmethod
    def _parse_photos(data: dict) -> list[dict]:
        items = []
        for photo in data.get("photos") or []:
            src = photo.get("src") or {}
            url = src.get("original") or src.get("large2x")
            if not url:
                continue
            if "?" not in url:
                url += "?auto=compress&cs=tinysrgb&w=2560"
            items.append({"kind": "photo", "id": photo.get("id"), "url": url, "ext": ".jpg",
                          "width": photo.get("width"), "height": photo.get("height"),
                          "author": photo.get("photographer"), "author_url": photo.get("photographer_url"),
                          "page_url": photo.get("url")})
        return items

    # ------------------------------------------------------------------ download
    def _download(self, item: dict, cache: Path) -> Path:
        path = cache / f"pexels_{item['kind']}_{item['id']}{item['ext']}"
        if path.is_file() and path.stat().st_size > 0:
            return path
        cache.mkdir(parents=True, exist_ok=True)
        tmp = temp_path_for(path)
        request = urllib.request.Request(item["url"], headers={"User-Agent": f"DocuForge-AR/{__version__}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as resp, open(tmp, "wb") as fh:
                total = 0
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    total += len(block)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise PexelsError("download exceeds the size limit")
                    fh.write(block)
            os.replace(tmp, path)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PexelsError(f"download failed: {exc}") from exc
        finally:
            if tmp.exists():
                tmp.unlink()
        log.info("Downloaded Pexels %s %s (%.1f MB)", item["kind"], item["id"], path.stat().st_size / 1e6)
        return path
