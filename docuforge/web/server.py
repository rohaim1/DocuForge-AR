"""DocuForge-AR web dashboard (FastAPI): ``python -m docuforge web``.

A mobile-first single page (Arabic, RTL) on top of the same engines as the command line:

1. Input & sync - paste a script (JSON or plain narration, split into scenes by the director),
   choose automatic TTS or upload a ready narration (same as ``--voiceover``), save API keys.
2. Preview & approval - each scene's picture (edit its prompt, regenerate only that scene),
   the cinematic sound design per scene, individual sounds and the full mix before rendering.
3. Final render - 1080p and/or Shorts, live progress and stage, resumable, download link.

Security: by default the server listens on 127.0.0.1 only. With ``--host 0.0.0.0`` (to open it
from a phone on the same network) every request needs a random access token, printed at start
(open the printed link once; a cookie keeps you signed in). API keys are written to ``.env``
with owner-only permissions and are never sent back to the browser (only "set ...ab12").
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import socket
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from docuforge import __version__
from docuforge.audio.assets import AUDIO_EXTENSIONS, AssetLibrary
from docuforge.audio.config import MOOD_PRESETS, build_config
from docuforge.audio.script import ScriptError, load_script, parse_script
from docuforge.audio.sound_design import (AMBIENCE_LABELS, BEAT_LABELS, CATEGORY_LABELS, MUSIC_LABELS, PROFILES,
                                          preview_design)
from docuforge.core.env import SECRET_KEYS, key_status, load_dotenv, save_dotenv_values
from docuforge.core.ffmpeg import FFmpegError, ffmpeg_bin, run_ffmpeg
from docuforge.core.fsutil import atomic_write_json, read_json

from .director import direct
from .jobs import JobManager

log = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"
FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_UPLOAD = 500 * 1024 * 1024
VOICES = {"ar-EG-ShakirNeural": "شاكر (مصري، رجل)", "ar-EG-SalmaNeural": "سلمى (مصرية، امرأة)",
          "ar-SA-HamedNeural": "حامد (سعودي، رجل)", "ar-SA-ZariyahNeural": "زارية (سعودية، امرأة)"}
TRANSITIONS = ("whoosh", "whoosh_soft", "whoosh_fast", "sweep", "riser", "reverse_impact", "falling", "swell")
MICRO_SOUNDS = ("footsteps", "water_drip", "door", "machine", "fire", "heartbeat")
BED_SOUNDS = ("drone_low", "pulse", "metallic", "tension", "pad", "piano")
FORMATS = {"landscape": "final_video.mp4", "vertical": "final_video_vertical.mp4"}
COOKIE = "docuforge_token"


def _settings_path(project: Path) -> Path:
    return project / "web" / "settings.json"


def _settings(project: Path) -> dict:
    defaults = {"narration": "tts", "voice": "ar-EG-ShakirNeural", "voiceover": None,
                "formats": ["landscape", "vertical"]}
    path = _settings_path(project)
    if path.is_file():
        try:
            defaults.update(read_json(path))
        except (OSError, ValueError):
            pass
    return defaults


def _save_settings(project: Path, values: dict) -> dict:
    settings = {**_settings(project), **values}
    atomic_write_json(_settings_path(project), settings)
    return settings


def create_app(projects_dir: Path = Path("projects"), token: str | None = None,
               env_path: Path | None = None) -> FastAPI:
    load_dotenv()
    projects_dir = Path(projects_dir).resolve()
    projects_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="DocuForge-AR", version=__version__, docs_url=None, redoc_url=None)
    app.state.token = token
    jobs = JobManager()
    app.state.jobs = jobs
    assets = AssetLibrary()

    # ------------------------------------------------------------------ access
    @app.middleware("http")
    async def guard(request: Request, call_next):
        if token and not request.url.path.startswith("/static/"):
            given = (request.headers.get("x-docuforge-token") or request.cookies.get(COOKIE)
                     or request.query_params.get("token") or "")
            if not secrets.compare_digest(given, token):
                if request.url.path == "/":
                    return HTMLResponse("<h3 dir='rtl'>افتح الرابط الذي طبعه الخادم (فيه رمز الدخول).</h3>",
                                        status_code=401)
                return JSONResponse({"detail": "access token required"}, status_code=401)
            if request.url.path == "/" and request.query_params.get("token"):
                response = RedirectResponse("/", status_code=303)
                response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=30 * 86400)
                return response
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def project_dir(name: str, must_exist: bool = True) -> Path:
        if not NAME_RE.match(name or ""):
            raise HTTPException(400, "اسم المشروع: حروف إنجليزية وأرقام و - _ فقط")
        path = projects_dir / name
        if must_exist and not (path / "script.json").is_file():
            raise HTTPException(404, f"لا يوجد مشروع باسم {name}")
        return path

    def scene_or_404(project: Path, scene_id: str):
        script = load_script(project / "script.json")
        for scene in script.scenes:
            if scene.id == scene_id:
                return script, scene
        raise HTTPException(404, f"لا يوجد مشهد {scene_id}")

    # ------------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/fonts/{name}")
    def font(name: str):
        path = FONTS / Path(name).name
        if path.suffix.lower() not in (".ttf", ".otf") or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    # ------------------------------------------------------------------ status & keys
    @app.get("/api/status")
    def status():
        try:
            ffmpeg = ffmpeg_bin()
        except FFmpegError as exc:
            ffmpeg = f"missing: {exc}"
        from docuforge.video.providers.ai import AIImageProvider
        busy = jobs.busy()
        return {"version": __version__, "ffmpeg": ffmpeg, "keys": key_status(),
                "images": AIImageProvider().describe(), "voices": VOICES, "moods": list(MOOD_PRESETS),
                "busy": busy.to_dict() if busy else None}

    @app.post("/api/keys")
    async def keys(request: Request):
        body = await request.json()
        values = {k: str(body[k]).strip() for k in SECRET_KEYS if k in body and body[k] is not None}
        if not values:
            raise HTTPException(400, "no keys given")
        try:
            path = save_dotenv_values(values, env_path)
        except (OSError, ValueError) as exc:
            raise HTTPException(400, f"تعذّر حفظ المفاتيح: {exc}")
        log.info("Saved %d key(s) to %s", len(values), path)
        return {"keys": key_status()}

    # ------------------------------------------------------------------ projects
    @app.get("/api/projects")
    def projects():
        out = []
        for path in sorted(projects_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (path / "script.json").is_file() and NAME_RE.match(path.name):
                out.append({"name": path.name, "modified": path.stat().st_mtime,
                            "has_video": (path / "output" / FORMATS["landscape"]).is_file()
                            or (path / "output" / FORMATS["vertical"]).is_file()})
        return {"projects": out}

    @app.post("/api/projects")
    async def create_project(request: Request):
        body = await request.json()
        name = str(body.get("name") or "").strip() or time.strftime("doc-%Y%m%d-%H%M%S")
        project = project_dir(name, must_exist=False)
        raw = str(body.get("script") or "").strip()
        if not raw:
            raise HTTPException(400, "الصق نص السكريبت أولًا")
        try:
            if raw[:1] in "[{":
                try:
                    data = json.loads(raw)
                except ValueError as exc:
                    raise HTTPException(400, f"JSON غير صالح: {exc}")
                parse_script(data)
                director = {"source": "json", "note": ""}
            else:
                data = direct(raw, title=str(body.get("title") or ""))
                director = data.pop("director")
        except ScriptError as exc:
            raise HTTPException(400, str(exc))
        if isinstance(data, list):
            data = {"scenes": data}
        project.mkdir(parents=True, exist_ok=True)
        atomic_write_json(project / "script.json", data)
        _save_settings(project, {k: body[k] for k in ("narration", "voice") if body.get(k)})
        return {"name": name, "director": director, **project_state(project)}

    def images_of(project: Path, scene) -> list[dict]:
        meta_dir = project / "cache" / "ai"
        out = []
        if meta_dir.is_dir():
            from docuforge.video.images import load_salts, prompts_of
            from docuforge.video.providers.ai import seed_for_prompt
            salt = load_salts(project).get(scene.id, 0)
            prompts = prompts_of(scene)
            seeds = {seed_for_prompt(scene.id, p, i, salt): i for i, p in enumerate(prompts)}
            for meta_path in sorted(meta_dir.glob(f"ai_{scene.id}_*.json"), key=lambda p: p.stat().st_mtime):
                try:
                    meta = read_json(meta_path)
                except (OSError, ValueError):
                    continue
                if meta.get("seed") in seeds and meta.get("scene_prompt") in prompts:
                    out.append({"index": seeds[meta["seed"]], "url": f"/media/{project.name}/cache/ai/"
                                f"{meta_path.with_suffix('.jpg').name}?v={int(meta_path.stat().st_mtime)}",
                                "backend": meta.get("backend"), "model": meta.get("model")})
        latest: dict[int, dict] = {}
        for item in out:
            latest[item["index"]] = item           # newest file per prompt wins
        return [latest[k] for k in sorted(latest)]

    def project_state(project: Path) -> dict:
        try:
            script = load_script(project / "script.json")
        except ScriptError as exc:
            raise HTTPException(400, str(exc))
        settings = _settings(project)
        design_path = project / "work" / "sound_design.json"
        master = project / "output" / "master_audio.wav"
        design, estimated = None, True
        if design_path.is_file() and master.is_file() \
                and design_path.stat().st_mtime >= (project / "script.json").stat().st_mtime - 1:
            try:
                design = read_json(design_path)
                estimated = False
            except (OSError, ValueError):
                design = None
        if design is None:
            try:
                cfg = build_config(script.audio_overrides)
                preview = preview_design(script.scenes, cfg)
                design = {"scenes": {s.id: r for s, r in zip(script.scenes, preview["scenes"])},
                          "music_tracks": preview["music_tracks"]}
            except Exception as exc:   # the preview must never break the page
                log.warning("sound design preview failed: %s", exc)
                design = {"scenes": {}}
        scenes = []
        for scene in script.scenes:
            data = scene.to_dict()
            data["images"] = images_of(project, scene)
            data["sound_design"] = (design.get("scenes") or {}).get(scene.id)
            scenes.append(data)
        outputs = {fmt: f"/api/projects/{project.name}/download/{fmt}" for fmt, f in FORMATS.items()
                   if (project / "output" / f).is_file()}
        preview_audio = project / "output" / "master_audio_preview.m4a"
        return {"name": project.name, "title": script.title, "scenes": scenes, "settings": settings,
                "sound_design_estimated": estimated, "music_tracks": design.get("music_tracks", {}),
                "mix_url": f"/media/{project.name}/output/master_audio_preview.m4a?v="
                           f"{int(preview_audio.stat().st_mtime)}" if preview_audio.is_file() else None,
                "videos": outputs, "job": jobs.for_project(project), "category_labels": CATEGORY_LABELS,
                "sound_options": sound_options()}

    def sound_options() -> dict:
        """Choices for the per-scene sound settings (every one maps to a key of the script's "sound")."""
        return {"moods": list(MOOD_PRESETS), "profiles": {k: p.label for k, p in PROFILES.items()},
                "beats": BEAT_LABELS, "music": MUSIC_LABELS,
                "ambience": {n: AMBIENCE_LABELS.get(n, n) for n in assets.names("ambience")},
                "transitions": list(TRANSITIONS), "micro": list(MICRO_SOUNDS), "beds": list(BED_SOUNDS)}

    @app.get("/api/projects/{name}")
    def get_project(name: str):
        return project_state(project_dir(name))

    @app.put("/api/projects/{name}/scenes/{scene_id}")
    async def update_scene(name: str, scene_id: str, request: Request):
        project = project_dir(name)
        body = await request.json()
        data = read_json(project / "script.json")
        scenes = data["scenes"] if isinstance(data, dict) else data
        target = next((s for s in scenes if s.get("id") == scene_id), None)
        if target is None:
            raise HTTPException(404, f"لا يوجد مشهد {scene_id}")
        for key in ("text", "mood", "pause_after", "visual_prompt", "sound"):
            if key in body:
                target[key] = body[key]
        try:
            parse_script(data)
        except ScriptError as exc:
            raise HTTPException(400, str(exc))
        atomic_write_json(project / "script.json", data)
        return project_state(project)

    @app.post("/api/projects/{name}/settings")
    async def settings(name: str, request: Request):
        project = project_dir(name)
        body = await request.json()
        values = {}
        if body.get("narration") in ("tts", "voiceover"):
            values["narration"] = body["narration"]
        if body.get("voice") in VOICES:
            values["voice"] = body["voice"]
        if isinstance(body.get("formats"), list):
            values["formats"] = [f for f in body["formats"] if f in FORMATS] or ["landscape"]
        return {"settings": _save_settings(project, values)}

    @app.post("/api/projects/{name}/voiceover")
    async def upload_voiceover(name: str, file: UploadFile = File(...)):
        project = project_dir(name)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in AUDIO_EXTENSIONS:
            raise HTTPException(400, f"صيغة غير مدعومة؛ المدعوم: {', '.join(AUDIO_EXTENSIONS)}")
        target = project / "input" / f"voiceover{ext}"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(ext + ".part")
        size = 0
        with tmp.open("wb") as fh:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    fh.close()
                    tmp.unlink(missing_ok=True)
                    raise HTTPException(413, "الملف أكبر من 500 ميجابايت")
                fh.write(chunk)
        try:
            from docuforge.core.ffmpeg import probe_audio
            info = probe_audio(tmp)
        except (FFmpegError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            raise HTTPException(400, f"الملف ليس صوتًا صالحًا: {str(exc).splitlines()[0]}")
        for old in (project / "input").glob("voiceover.*"):
            if old != tmp:
                old.unlink()
        tmp.replace(target)
        settings = _save_settings(project, {"narration": "voiceover", "voiceover": f"input/{target.name}"})
        return {"settings": settings, "duration": round(info.duration, 2)}

    # ------------------------------------------------------------------ media
    @app.get("/media/{name}/{path:path}")
    def media(name: str, path: str):
        project = project_dir(name)
        target = (project / path).resolve()
        allowed = [(project / d).resolve() for d in ("cache/ai", "output", "input")]
        if not any(target.is_relative_to(d) for d in allowed) or not target.is_file():
            raise HTTPException(404)
        return FileResponse(target)

    @app.get("/api/projects/{name}/download/{fmt}")
    def download(name: str, fmt: str):
        project = project_dir(name)
        if fmt not in FORMATS or not (project / "output" / FORMATS[fmt]).is_file():
            raise HTTPException(404, "لم يُنتج هذا الفيديو بعد")
        suffix = "" if fmt == "landscape" else "_shorts"
        return FileResponse(project / "output" / FORMATS[fmt], media_type="video/mp4",
                            filename=f"{name}{suffix}.mp4")

    @app.get("/api/sound/{kind}/{sound}")
    def sound(kind: str, sound: str):
        """One sound of the library, as AAC (plays on every phone, including iPhone)."""
        if kind not in ("sfx", "music", "ambience") or not re.match(r"^[A-Za-z0-9_.-]{1,64}$", sound):
            raise HTTPException(404)
        path, _ = assets.resolve(kind, sound)
        if path is None:
            raise HTTPException(404, f"no {kind} '{sound}'")
        out = assets.generated / "preview" / f"{kind}_{sound}_{int(path.stat().st_mtime)}.m4a"
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.m4a")
            try:
                run_ffmpeg(["-i", str(path), "-t", "30", "-c:a", "aac", "-b:a", "128k", str(tmp)],
                           desc="sound preview")
                tmp.replace(out)
            except FFmpegError as exc:
                raise HTTPException(500, str(exc).splitlines()[0])
        return FileResponse(out, media_type="audio/mp4", headers={"Cache-Control": "max-age=3600"})

    # ------------------------------------------------------------------ jobs
    def start(project: Path, kind: str, label: str, work):
        try:
            job = jobs.start(project, kind, label, work)
        except RuntimeError as exc:
            raise HTTPException(409, f"هناك مهمة قيد التشغيل: {exc}")
        return job.to_dict()

    @app.post("/api/projects/{name}/scenes/{scene_id}/image")
    async def scene_image(name: str, scene_id: str, request: Request):
        project = project_dir(name)
        body = await request.json() if (await request.body()) else {}
        if body.get("prompt"):
            data = read_json(project / "script.json")
            for raw in data["scenes"] if isinstance(data, dict) else data:
                if raw.get("id") == scene_id:
                    raw["visual_prompt"] = str(body["prompt"]).strip()
            atomic_write_json(project / "script.json", data)
        _, scene = scene_or_404(project, scene_id)

        def work(job):
            from docuforge.video.images import generate_scene_images
            job.update(stage=f"توليد صورة المشهد {scene_id}", progress=10, force=True)
            result = generate_scene_images(project, scene, regenerate=bool(body.get("new")))
            if not result["images"]:
                raise RuntimeError("; ".join(result["errors"]) or "no image")
            return result
        return start(project, "image", f"صورة {scene_id}", work)

    @app.post("/api/projects/{name}/images")
    def all_images(name: str):
        project = project_dir(name)
        script = load_script(project / "script.json")

        def work(job):
            from docuforge.video.images import generate_scene_images
            done, errors = 0, []
            for i, scene in enumerate(script.scenes):
                job.update(stage=f"توليد صور المشاهد ({i + 1}/{len(script.scenes)})",
                           progress=100 * i / len(script.scenes), force=True)
                result = generate_scene_images(project, scene)
                done += bool(result["images"])
                errors += [f"{scene.id}: {e}" for e in result["errors"]]
                for d in result["degradations"]:
                    job.log.append(d)
            return {"generated": done, "errors": errors}
        return start(project, "images", "صور المشاهد", work)

    def audio_config(project: Path, script, settings: dict):
        overrides = [script.audio_overrides, {"voice": {"voice": settings.get("voice") or "ar-EG-ShakirNeural"}}]
        if settings.get("narration") == "voiceover":
            if not settings.get("voiceover") or not (project / settings["voiceover"]).is_file():
                raise HTTPException(400, "ارفع ملف التعليق الصوتي أولًا، أو اختر التحويل التلقائي إلى صوت")
            overrides.append({"voiceover": str(project / settings["voiceover"])})
        import importlib.util
        if importlib.util.find_spec("faster_whisper") is None:   # e.g. on a phone: TTS boundaries are used
            overrides.append({"whisper": {"enabled": False}})
        return build_config(*overrides)

    def run_audio(project: Path, cfg, script):
        from docuforge.audio import AudioEngine
        result = AudioEngine(project, cfg).run(script)
        preview = project / "output" / "master_audio_preview.m4a"
        tmp = preview.with_suffix(".tmp.m4a")
        run_ffmpeg(["-i", str(result.master_path), "-c:a", "aac", "-b:a", "192k", str(tmp)], desc="mix preview")
        tmp.replace(preview)
        return result

    @app.post("/api/projects/{name}/audio")
    def build_audio(name: str):
        project = project_dir(name)
        script = load_script(project / "script.json")
        cfg = audio_config(project, script, _settings(project))

        def work(job):
            result = run_audio(project, cfg, script)
            return {"duration": round(result.duration, 2), "degradations": result.degradations}
        return start(project, "audio", "مكساج الصوت للمعاينة", work)

    @app.post("/api/projects/{name}/render")
    async def render(name: str, request: Request):
        project = project_dir(name)
        body = await request.json() if (await request.body()) else {}
        settings = _settings(project)
        formats = [f for f in body.get("formats") or settings.get("formats") or [] if f in FORMATS] or ["landscape"]
        _save_settings(project, {"formats": formats})
        script = load_script(project / "script.json")
        cfg = audio_config(project, script, settings)

        def work(job):
            from docuforge.video import VideoEngine
            audio = run_audio(project, cfg, script)
            job.update(stage="بدء محرك الفيديو", progress=40, force=True)
            video = VideoEngine(project, [{"formats": formats}]).run()
            return {"duration": round(video.duration, 2),
                    "videos": {f: f"/api/projects/{name}/download/{f}" for f in video.outputs},
                    "degradations": audio.degradations + video.degradations}
        return start(project, "render", "الإنتاج النهائي", work)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        data = jobs.get(job_id)
        if data is None:
            raise HTTPException(404)
        return data

    @app.get("/api/projects/{name}/job")
    def project_job(name: str):
        return {"job": jobs.for_project(project_dir(name))}

    @app.exception_handler(ScriptError)
    async def script_error(_request: Request, exc: ScriptError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    return app


def _lan_addresses() -> list[str]:
    found = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))      # no packet is sent; picks the LAN interface
            found.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(a for a in found if not a.startswith("127."))


def serve(host: str, port: int, projects_dir: Path, token: str | None = None) -> int:
    import uvicorn

    local_only = host in ("127.0.0.1", "localhost", "::1")
    if not local_only and not token:
        token = secrets.token_urlsafe(18)
    app = create_app(projects_dir, token if not local_only else token)
    if not shutil.which("ffmpeg"):
        log.warning("FFmpeg is not on PATH: previews and renders will fail until it is installed")
    query = f"/?token={token}" if token else "/"
    print("\nDocuForge-AR dashboard")
    print(f"  on this device:  http://127.0.0.1:{port}{query}")
    if not local_only:
        for address in _lan_addresses():
            print(f"  from your phone: http://{address}:{port}{query}")
        print("  keep this link private: it gives full access to the dashboard.")
    print("  stop with Ctrl+C\n", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
