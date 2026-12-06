"""AI image generation provider: a custom cinematic still for each scene from its ``visual_prompt``.

Backends (chosen automatically, or with ``providers.ai.backend``). ``auto`` tries them in this
order for every image and falls through to the next one when a request fails:

* ``gemini`` - Google Gemini "Nano Banana" (``gemini-2.5-flash-image``) through the Gemini REST
  API, with ``GEMINI_API_KEY`` in the environment or ``.env`` (key from aistudio.google.com).
  Google states that every image it generates carries an invisible SynthID watermark; whether a
  free quota covers image generation depends on your Google account and region.
* ``huggingface`` - Hugging Face Inference (``HF_TOKEN`` in the environment or ``.env``;
  free accounts get a monthly allowance). Default model: FLUX.1-schnell.
* ``pollinations`` - https://pollinations.ai. Works without any key (the free anonymous tier
  serves ~1024x576 images that carry the service's logo); with ``POLLINATIONS_API_KEY``
  (free at enter.pollinations.ai) it uses Flux at full HD without the logo.

Pollinations is always the last automatic fallback; after it the video engine uses stock footage
or the procedural backgrounds. Images are cached in ``projects/<name>/cache/ai/`` (keyed by backend, model, prompt, size and
seed), so re-runs need no network and stay identical. Every generated image is listed in
``output/visual_credits.json`` with its prompt and seed. Any failure (offline, rate limit,
bad response) only means "no image": the engine falls through to stock footage or the
procedural backgrounds and never stops.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from PIL import Image, ImageStat

from docuforge import __version__
from docuforge.core.fsutil import atomic_write_bytes, atomic_write_json, read_json

from .base import ProviderContext, Shot, VisualProvider, register_visual_provider
from .local import inspect_media

log = logging.getLogger(__name__)

POLLINATIONS_ANON = "https://image.pollinations.ai"
POLLINATIONS_API = "https://gen.pollinations.ai"
HF_API = "https://router.huggingface.co/hf-inference/models"
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models"
BACKENDS = ("gemini", "huggingface", "pollinations")
BACKEND_LABELS = {"gemini": "Google Gemini (Nano Banana)", "huggingface": "Hugging Face Inference",
                  "pollinations": "Pollinations.ai"}
MAX_IMAGE_BYTES = 40 * 1024 * 1024

# Framing variants used when a long scene needs a second image and the script gave one prompt.
VARIANTS = ("", "close-up detail shot, shallow depth of field", "wide establishing shot, sweeping view")


class AIImageError(RuntimeError):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal          # the backend refused us (bad key, no quota): skip it for the run


def scene_prompts(scene) -> list[str]:
    """The scene's English prompts: ``visual_prompt`` (string or list) or ``visual.prompt(s)``."""
    return list(getattr(scene.visual, "prompts", []) or [])


def seed_for_prompt(scene_id: str, prompt: str, index: int, salt: int = 0) -> int:
    """Stable seed per scene/prompt/image; ``salt`` > 0 asks for a new picture of the same prompt."""
    text = f"{scene_id}|{prompt}|{index}" + (f"|regen{salt}" if salt else "")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_000_000_000


POSTPROCESS_VERSION = 1      # bump when the stored image's clean-up changes (re-applied to cached images)


def _border_run(lines, limit: int, margin: int = 0) -> int:
    """Leading lines (rows or columns, as 1-D luminance arrays) of a painted frame: flat (uniform
    along their whole length) and near white or black. A single such line is just removed; a
    real frame (2+ lines) also takes up to 2 near-flat anti-aliased lines after it, or ``margin``
    lines when given (the soft, marked transition from a painted "photo print" frame)."""
    run = 0
    for line in lines[:limit]:
        if line.std() < 6.0 and (line.mean() > 200 or line.mean() < 22):
            run += 1
        else:
            break
    if run < 2:
        return run
    if margin:
        return min(limit, run + margin)
    edge = 0
    for line in lines[run:min(limit, run + 2)]:
        if line.std() < 20.0:
            edge += 1
        else:
            break
    return run + edge


def trim_borders(im: Image.Image, max_fraction: float = 0.08,
                 margin_fraction: float = 0.02) -> tuple[Image.Image, list[int]]:
    """Cut the flat frame some models paint around a picture (a white "photo print" border, black
    bars), which would show as a line at the frame edge once the still is scaled to the canvas.
    At most ``max_fraction`` of a side is removed; pictures without a frame are left untouched.

    The bottom and right edges, where the anonymous Pollinations logo sits, lose only flat lines
    (plus 2 near-flat edge lines), so the logo is never cut: a line that crosses it is not flat.
    The top and left edges also lose a ``margin_fraction`` safety margin after a frame.
    Returns the image and the ``[left, top, right, bottom]`` pixels removed."""
    import numpy as np

    a = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = a.shape
    top = _border_run(a, int(h * max_fraction), margin=max(2, round(h * margin_fraction)))
    left = _border_run(a.T, int(w * max_fraction), margin=max(2, round(w * margin_fraction)))
    bottom = _border_run(a[::-1], int(h * max_fraction))
    right = _border_run(a.T[::-1], int(w * max_fraction))
    cut = [left, top, right, bottom]
    if not any(cut):
        return im, cut
    return im.crop((left, top, w - right, h - bottom)), cut


def check_image(data: bytes) -> tuple[int, int]:
    """Reject anything that is not a real picture (error pages, blank or tiny images)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            size = im.size
            spread = max(ImageStat.Stat(im.resize((64, 64))).stddev)
    except Exception as exc:  # PIL raises many types for corrupt data
        raise AIImageError(f"response is not a valid image ({exc})") from exc
    if min(size) < 256:
        raise AIImageError(f"image too small ({size[0]}x{size[1]})")
    if spread < 4.0:
        raise AIImageError("image is blank (uniform colour)")
    return size


@register_visual_provider
class AIImageProvider(VisualProvider):
    name = "ai"

    def __init__(self, backend: str | None = None, hf_token: str | None = None,
                 pollinations_key: str | None = None, pollinations_base: str | None = None,
                 hf_base: str | None = None, gemini_key: str | None = None, gemini_base: str | None = None):
        self.backend_choice = backend
        self.gemini_key = (gemini_key if gemini_key is not None
                           else os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        self.gemini_base = (gemini_base or os.environ.get("GEMINI_API_BASE") or GEMINI_API).rstrip("/")
        self._backend_disabled: dict[str, str] = {}
        self.hf_token = (hf_token if hf_token is not None
                         else os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_TOKEN") or "").strip()
        self.pollinations_key = (pollinations_key if pollinations_key is not None
                                 else os.environ.get("POLLINATIONS_API_KEY", "")).strip()
        self.pollinations_base = (pollinations_base or os.environ.get("POLLINATIONS_API_BASE") or "").rstrip("/")
        self.hf_base = (hf_base or os.environ.get("HF_INFERENCE_BASE") or HF_API).rstrip("/")
        self._disabled_reason = ""
        self._failures = 0
        self._last_request = 0.0

    # ------------------------------------------------------------------ selection
    def chain(self, cfg=None) -> list[str]:
        """Backends to try for each image, best first (those refused earlier in the run are skipped)."""
        choice = self.backend_choice or (cfg.providers.ai.backend if cfg is not None else "auto")
        if choice == "auto":
            order = [b for b, ok in (("gemini", self.gemini_key), ("huggingface", self.hf_token)) if ok]
            order.append("pollinations")
        else:
            fallback = cfg.providers.ai.fallback if cfg is not None else True
            order = [choice] + (["pollinations"] if fallback and choice != "pollinations" else [])
        return [b for b in order if b not in self._backend_disabled and self._has_key(b)]

    def _has_key(self, backend: str) -> bool:
        return {"gemini": bool(self.gemini_key), "huggingface": bool(self.hf_token)}.get(backend, True)

    def backend(self, cfg=None) -> str:
        chain = self.chain(cfg)
        return chain[0] if chain else "pollinations"

    def available(self) -> tuple[bool, str]:
        if self._disabled_reason:
            return False, self._disabled_reason
        if self.backend_choice == "huggingface" and not self.hf_token:
            return False, "HF_TOKEN is not set"
        if self.backend_choice == "gemini" and not self.gemini_key:
            return False, "GEMINI_API_KEY is not set"
        if not self.chain():
            return False, "; ".join(f"{b}: {r}" for b, r in self._backend_disabled.items()) or "no backend"
        return True, ""

    def describe(self, cfg=None) -> str:
        parts = []
        for backend in self.chain(cfg):
            if backend == "gemini":
                parts.append("Gemini Nano Banana (GEMINI_API_KEY)")
            elif backend == "huggingface":
                parts.append("Hugging Face Inference (HF_TOKEN)")
            else:
                parts.append("Pollinations.ai (" + ("API key" if self.pollinations_key
                                                    else "anonymous tier, ~1024x576 with logo") + ")")
        return " -> ".join(parts) or "none"

    # ------------------------------------------------------------------ provider API
    def wants(self, scene, ctx: ProviderContext) -> bool:
        return bool(scene_prompts(scene)) and ctx.cfg.providers.ai.enabled and self.available()[0]

    def find(self, scene, ctx: ProviderContext) -> list[Shot]:
        acfg = ctx.cfg.providers.ai
        ok, _ = self.available()
        prompts = scene_prompts(scene)
        if not ok or not acfg.enabled or not prompts:
            return []
        budget = ctx.budget if ctx.budget else 1
        jobs = [(p, i) for i, p in enumerate(prompts)]
        seconds = scene.segment_end - scene.segment_start
        if acfg.variants and len(prompts) == 1 and budget > 1 and seconds >= acfg.variant_min_seconds:
            jobs.append((prompts[0], 1))                    # a second framing of the same idea
        shots: list[Shot] = []
        for prompt, index in jobs[:max(1, budget)]:
            if self._disabled_reason:
                break
            variant = VARIANTS[index % len(VARIANTS)] if len(prompts) == 1 else ""
            try:
                shot = self.generate(scene.id, prompt, index, variant, ctx,
                                     salt=int((ctx.seed_salt or {}).get(scene.id, 0)))
            except AIImageError as exc:
                ctx.degradations.append(f"[{scene.id}] AI image failed: {exc}")
                log.warning("[%s] AI image failed: %s", scene.id, exc)
                self._failures += 1
                if self._failures >= acfg.max_failures:
                    self._disabled_reason = f"disabled after {self._failures} failed requests ({exc})"
                    log.warning("AI images %s", self._disabled_reason)
                continue
            self._failures = 0
            shots.append(shot)
        return shots

    def generate(self, scene_id: str, prompt: str, index: int, variant: str, ctx: ProviderContext,
                 salt: int = 0) -> Shot:
        """One image, from the first backend of the chain that delivers (cached images win)."""
        chain = self.chain(ctx.cfg)
        if not chain:
            raise AIImageError(self.available()[1] or "no image backend available")
        errors = []
        for n, backend in enumerate(chain):
            try:
                return self._generate_with(backend, scene_id, prompt, index, variant, ctx, salt)
            except AIImageError as exc:
                if exc.fatal:
                    self._backend_disabled[backend] = str(exc)
                errors.append(f"{backend}: {exc}")
                if n + 1 < len(chain):
                    ctx.degradations.append(f"[{scene_id}] {BACKEND_LABELS[backend]} failed ({exc}); "
                                            f"trying {BACKEND_LABELS[chain[n + 1]]}")
                    log.warning("[%s] %s failed (%s); falling back to %s", scene_id, backend, exc, chain[n + 1])
        raise AIImageError("; ".join(errors))

    def _generate_with(self, backend: str, scene_id: str, prompt: str, index: int, variant: str,
                       ctx: ProviderContext, salt: int = 0) -> Shot:
        acfg = ctx.cfg.providers.ai
        full_prompt = ", ".join(p for p in (prompt.strip().rstrip("."), variant, acfg.style.strip()) if p)
        seed = seed_for_prompt(scene_id, prompt, index, salt)
        model = {"huggingface": acfg.hf_model, "gemini": acfg.gemini_model}.get(backend, acfg.pollinations_model)
        keyed = backend in ("huggingface", "gemini") or bool(self.pollinations_key)
        width, height = int(acfg.width), int(acfg.height)
        key = hashlib.sha256(json.dumps([backend, model, keyed, full_prompt, acfg.negative_prompt, width, height,
                                         seed], ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
        cache = ctx.cache_dir / "ai"
        path = cache / f"ai_{scene_id}_{key}.jpg"
        meta_path = path.with_suffix(".json")
        if path.is_file() and meta_path.is_file():
            meta = read_json(meta_path)
            log.info("[%s] AI image from cache (%s)", scene_id, path.name)
            if meta.get("post") != POSTPROCESS_VERSION:   # cached before the current clean-up
                with Image.open(path) as im:             # read fully, so the file can be replaced
                    cached = im.convert("RGB")
                self._store(path, cached, meta)
                atomic_write_json(meta_path, meta)
        else:
            started = time.monotonic()
            if backend == "gemini":
                data, served_model = self._gemini(full_prompt, model, width, height, seed, acfg)
            elif backend == "huggingface":
                data, served_model = self._huggingface(full_prompt, model, width, height, seed, acfg)
            else:
                data, served_model = self._pollinations(full_prompt, model, width, height, seed, acfg)
            size = check_image(data)
            meta = {"backend": backend, "model": served_model or model, "prompt": full_prompt,
                    "scene_prompt": prompt, "seed": seed, "salt": salt, "size": list(size), "keyed": keyed,
                    "seconds": round(time.monotonic() - started, 1)}
            with Image.open(io.BytesIO(data)) as im:
                self._store(path, im, meta)
            atomic_write_json(meta_path, meta)
            log.info("[%s] AI image generated in %.1fs: %dx%d (%s %s)", scene_id, meta["seconds"], size[0],
                     size[1], backend, meta["model"])
        if any(meta.get("trim") or []):
            log.info("[%s] AI image: removed a flat border (l/t/r/b %s px)", scene_id, meta["trim"])
        shot = inspect_media(path, "ai")
        backend = meta["backend"]
        shot.credit = {
            "provider": BACKEND_LABELS.get(backend, backend), "kind": "ai-image", "backend": backend,
            "model": meta["model"], "prompt": meta["prompt"], "seed": meta["seed"],
            "url": {"pollinations": "https://pollinations.ai", "gemini": "https://ai.google.dev/gemini-api"}.get(
                backend, f"https://huggingface.co/{meta['model']}"),
            "note": "AI-generated illustration, not a historical photograph" + (
                "; Google states that Gemini images carry an invisible SynthID watermark" if backend == "gemini"
                else ""),
            "source": {"pollinations": "pollinations.ai", "gemini": "Google Gemini"}.get(backend, "Hugging Face"),
        }
        return shot

    @staticmethod
    def _store(path, im: Image.Image, meta: dict) -> None:
        """Clean up (flat borders) and store as a baseline JPEG; records what was done in ``meta``."""
        img, cut = trim_borders(im.convert("RGB"))
        if any(cut) or not path.is_file():           # an untouched cached file keeps its bytes
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=95, subsampling=0)
            atomic_write_bytes(path, buf.getvalue())
        meta.update({"size": list(img.size), "trim": cut, "post": POSTPROCESS_VERSION})

    # ------------------------------------------------------------------ backends
    def _wait_turn(self, min_interval: float) -> None:
        wait = self._last_request + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def _request(self, request: urllib.request.Request, acfg, interval: float,
                 expect: str = "image") -> tuple[bytes, dict]:
        last: Exception | None = None
        for attempt in range(int(acfg.retries) + 1):
            self._wait_turn(interval)
            try:
                with urllib.request.urlopen(request, timeout=acfg.timeout) as resp:
                    ctype = resp.headers.get("Content-Type", "")
                    data = resp.read(MAX_IMAGE_BYTES + 1)
                    self._last_request = time.monotonic()      # free tiers count from the end of a job
                    if len(data) > MAX_IMAGE_BYTES:
                        raise AIImageError("image exceeds the size limit")
                    if not ctype.startswith("image/" if expect == "image" else "application/json"):
                        raise AIImageError(f"unexpected response type '{ctype}': {data[:160]!r}")
                    return data, dict(resp.headers)
            except urllib.error.HTTPError as exc:
                ctype = exc.headers.get("Content-Type", "") if exc.headers else ""
                body = "" if ctype.startswith("image/") or not exc.fp else exc.read(300).decode("utf-8", "replace")
                detail = f"HTTP {exc.code}" + (f": {body.strip()[:160]}" if body.strip() else "")
                if exc.code in (401, 403):
                    raise AIImageError(f"request refused ({detail})", fatal=True) from exc
                if exc.code == 400 and ("API_KEY_INVALID" in body or "API key not valid" in body):
                    raise AIImageError(f"API key rejected ({detail})", fatal=True) from exc
                if exc.code in (400, 404, 413, 422):
                    raise AIImageError(detail) from exc
                if exc.code == 429 and ("limit: 0" in body or "billing" in body.lower()):
                    raise AIImageError(f"no quota for this model on this key ({detail})", fatal=True) from exc
                # 402 / 429 (free-tier rate limit), 5xx: wait and try again
                last = AIImageError(detail)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if attempt < int(acfg.retries):
                    if retry_after and retry_after.strip().isdigit():
                        delay = float(retry_after)
                    else:
                        delay = acfg.rate_limit_wait * (attempt + 1) if exc.code in (402, 429) else 3.0 * 2 ** attempt
                    log.info("AI image service busy (%s); retrying in %.0fs", detail, min(90.0, delay))
                    time.sleep(min(90.0, delay))
                    continue
                break
            except AIImageError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last = exc
            if attempt < int(acfg.retries):
                time.sleep(min(20.0, 3.0 * 2 ** attempt))
        raise AIImageError(str(last))

    def _pollinations(self, prompt: str, model: str, width: int, height: int, seed: int, acfg) -> tuple[bytes, str]:
        headers = {"User-Agent": f"DocuForge-AR/{__version__}", "Accept": "image/*"}
        params = {"width": width, "height": height, "seed": seed, "model": model, "enhance": "false"}
        if self.pollinations_key:
            base = self.pollinations_base or POLLINATIONS_API
            url_path = "/image/"
            params["nologo"] = "true"                  # a keyed account may turn the logo off
            headers["Authorization"] = f"Bearer {self.pollinations_key}"
        else:
            base = self.pollinations_base or POLLINATIONS_ANON
            url_path = "/prompt/"
        url = f"{base}{url_path}{urllib.parse.quote(prompt, safe='')}?{urllib.parse.urlencode(params)}"
        interval = acfg.min_interval if self.pollinations_key else max(acfg.min_interval, acfg.anonymous_interval)
        data, resp_headers = self._request(urllib.request.Request(url, headers=headers), acfg, interval)
        served = next((v for k, v in resp_headers.items() if k.lower() == "x-model-used"), "") or model
        return data, served

    def _gemini(self, prompt: str, model: str, width: int, height: int, seed: int, acfg) -> tuple[bytes, str]:
        """Gemini REST generateContent with an image-only response (``gemini-2.5-flash-image``)."""
        if not self.gemini_key:
            raise AIImageError("GEMINI_API_KEY is not set", fatal=True)
        ratio = "16:9" if width >= height else "9:16"
        text = (f"Create one photorealistic cinematic {ratio} image for a documentary film: {prompt}."
                + (f" Avoid: {acfg.negative_prompt}." if acfg.negative_prompt else ""))
        body = {"contents": [{"parts": [{"text": text}]}],
                "generationConfig": {"responseModalities": ["IMAGE"], "seed": seed,
                                     "imageConfig": {"aspectRatio": ratio}}}
        request = urllib.request.Request(
            f"{self.gemini_base}/{model}:generateContent", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"x-goog-api-key": self.gemini_key, "Content-Type": "application/json",
                     "User-Agent": f"DocuForge-AR/{__version__}"})
        raw, _ = self._request(request, acfg, max(acfg.min_interval, acfg.gemini_interval), expect="json")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise AIImageError(f"Gemini returned invalid JSON ({exc})") from exc
        candidates = payload.get("candidates") or []
        for cand in candidates:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data") or {}
                mime = inline.get("mimeType") or inline.get("mime_type") or ""
                if inline.get("data") and mime.startswith("image/"):
                    try:
                        return base64.b64decode(inline["data"]), payload.get("modelVersion") or model
                    except ValueError as exc:
                        raise AIImageError(f"Gemini image data is not base64 ({exc})") from exc
        reason = ((payload.get("promptFeedback") or {}).get("blockReason")
                  or next((c.get("finishReason") for c in candidates if c.get("finishReason")), None) or "no image part")
        raise AIImageError(f"Gemini returned no image ({reason})")

    def _huggingface(self, prompt: str, model: str, width: int, height: int, seed: int, acfg) -> tuple[bytes, str]:
        if not self.hf_token:
            raise AIImageError("HF_TOKEN is not set")
        w16, h16 = (width + 15) // 16 * 16, (height + 15) // 16 * 16    # diffusion models want multiples of 16
        body = {"inputs": prompt, "parameters": {"width": w16, "height": h16, "seed": seed}}
        if acfg.negative_prompt:
            body["parameters"]["negative_prompt"] = acfg.negative_prompt
        request = urllib.request.Request(
            f"{self.hf_base}/{model}", data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.hf_token}", "Content-Type": "application/json",
                     "Accept": "image/jpeg", "User-Agent": f"DocuForge-AR/{__version__}"})
        data, _ = self._request(request, acfg, acfg.min_interval)
        return data, model

