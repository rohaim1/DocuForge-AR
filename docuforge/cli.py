"""Command line interface.

    python -m docuforge audio build examples/demo_script.json
    python -m docuforge audio build my_script.json --project ep01 --whisper-model medium
    python -m docuforge audio build my_script.json --voiceover narration.wav   # your own recording
    python -m docuforge audio assets            # (re)generate placeholder music & SFX
    python -m docuforge audio check FILE.wav    # integrity + loudness report for any file
    python -m docuforge audio providers         # registered TTS providers

    python -m docuforge video build projects/demo [--vertical] [--visuals DIR]
    python -m docuforge video check projects/demo/output/final_video.mp4
    python -m docuforge video providers         # visual providers and their status
    python -m docuforge video image projects/demo --scene s03 [--prompt "..."] [--new]
                                                # (re)generate one scene's AI picture only

    python -m docuforge web [--host 0.0.0.0] [--port 8000]   # mobile dashboard

    python -m docuforge build examples/demo_script.json --project demo   # audio + video
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from docuforge import __version__
from docuforge.core.logging_setup import setup_console_logging

log = logging.getLogger("docuforge.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docuforge", description="DocuForge-AR production pipeline")
    parser.add_argument("--version", action="version", version=f"DocuForge-AR {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug output on the console")
    sub = parser.add_subparsers(dest="group", required=True)

    audio = sub.add_parser("audio", help="Phase 1: audio engine").add_subparsers(dest="command", required=True)

    build = audio.add_parser("build", help="script JSON -> master_audio.wav + timestamps.json")
    build.add_argument("script", type=Path)
    build.add_argument("--project", help="project name (default: script file name)")
    build.add_argument("--projects-dir", type=Path, default=Path("projects"))
    build.add_argument("--config", type=Path, help="JSON file with audio config overrides")
    build.add_argument("--assets", type=Path, help="asset library root (default: <repo>/assets)")
    build.add_argument("--provider", help="TTS provider (default: edge; 'external' with --voiceover)")
    build.add_argument("--voiceover", type=Path, metavar="FILE",
                       help="ready-made narration (wav/mp3/m4a...) instead of TTS; scenes are found with Whisper")
    build.add_argument("--voice", help="voice name (default: ar-EG-ShakirNeural)")
    build.add_argument("--rate", type=int, help="base speaking rate in percent, e.g. -5")
    build.add_argument("--whisper-model", help="faster-whisper model: tiny/base/small/medium/large-v3 or a path")
    build.add_argument("--no-whisper", action="store_true", help="skip Whisper (TTS boundaries are used)")
    build.add_argument("--music", help="music asset name or file")
    build.add_argument("--no-music", action="store_true")
    build.add_argument("--no-sfx", action="store_true")
    build.add_argument("--workers", type=int, help="parallel TTS requests")
    build.add_argument("--force", action="store_true", help="ignore checkpoints and re-render every scene")
    build.add_argument("--force-scene", action="append", default=[], metavar="ID",
                       help="re-render one scene (repeatable)")

    assets = audio.add_parser("assets", help="generate the placeholder music & SFX library")
    assets.add_argument("--assets", type=Path)
    assets.add_argument("--force", action="store_true")

    check = audio.add_parser("check", help="validate an audio file (decode, duration, peaks, loudness)")
    check.add_argument("file", type=Path)

    audio.add_parser("providers", help="list TTS providers")

    video = sub.add_parser("video", help="Phase 2: visual & motion engine").add_subparsers(dest="command", required=True)
    vbuild = video.add_parser("build", help="audio project -> final_video.mp4 (+ vertical, preview, captions)")
    vbuild.add_argument("project", help="project folder (projects/<name>) or project name")
    vbuild.add_argument("--projects-dir", type=Path, default=Path("projects"))
    _video_options(vbuild)

    vcheck = video.add_parser("check", help="verify a video against its master audio (ffprobe)")
    vcheck.add_argument("file", type=Path)
    vcheck.add_argument("--audio", type=Path, help="master_audio.wav (default: next to the video)")
    vcheck.add_argument("--fps", type=float, default=30.0)

    video.add_parser("providers", help="list visual providers and whether they are usable")
    vimage = video.add_parser("image", help="(re)generate the AI picture of one scene, nothing else")
    vimage.add_argument("project", help="project folder (projects/<name>) or project name")
    vimage.add_argument("--projects-dir", type=Path, default=Path("projects"))
    vimage.add_argument("--scene", required=True, metavar="ID")
    vimage.add_argument("--prompt", help="new English prompt (saved into the project's script.json)")
    vimage.add_argument("--new", action="store_true", help="a new picture of the same prompt (new seed)")
    vimage.add_argument("--backend", choices=("auto", "gemini", "huggingface", "pollinations"))

    web = sub.add_parser("web", help="mobile-first web dashboard (FastAPI)")
    web.add_argument("--host", default="127.0.0.1",
                     help="127.0.0.1 (this device only) or 0.0.0.0 (phones on your network; asks for a token)")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--projects-dir", type=Path, default=Path("projects"))
    web.add_argument("--token", help="access token for --host 0.0.0.0 (default: a random one, printed)")

    full = sub.add_parser("build", help="audio + video in one go: script JSON -> final_video.mp4")
    full.add_argument("script", type=Path)
    full.add_argument("--project", help="project name (default: script file name)")
    full.add_argument("--projects-dir", type=Path, default=Path("projects"))
    full.add_argument("--audio-config", type=Path, help="JSON file with audio config overrides")
    full.add_argument("--no-whisper", action="store_true")
    full.add_argument("--voiceover", type=Path, metavar="FILE",
                      help="ready-made narration (wav/mp3/m4a...) instead of TTS; scenes are found with Whisper")
    _video_options(full)
    return parser


def _video_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--script", dest="video_script", type=Path,
                   help="script with visual hints (default: the project's script.json)")
    p.add_argument("--config", dest="video_config", type=Path, help="JSON file with video config overrides")
    p.add_argument("--visuals", type=Path, action="append", default=[], metavar="DIR",
                   help="extra folder with <scene_id>.jpg/.mp4 files (repeatable, searched first)")
    p.add_argument("--vertical", action="store_true", help="also render the 1080x1920 Shorts version")
    p.add_argument("--vertical-only", action="store_true", help="render only the vertical version")
    p.add_argument("--captions", choices=["phrase", "word", "off"])
    p.add_argument("--no-highlight", action="store_true", help="captions without the spoken-word highlight")
    p.add_argument("--no-hud", action="store_true")
    p.add_argument("--no-cards", action="store_true")
    p.add_argument("--no-pexels", action="store_true", help="never call the Pexels API")
    p.add_argument("--no-ai", action="store_true", help="no AI image generation (local files, Pexels, procedural)")
    p.add_argument("--grade", help="documentary | warm_archive | cold_mystery | neutral | none")
    p.add_argument("--transition", choices=["dissolve", "dip", "cut"])
    p.add_argument("--preset", help="x264 preset (ultrafast ... veryslow)")
    p.add_argument("--crf", type=int)
    p.add_argument("--workers", dest="video_workers", type=int, help="scenes rendered in parallel")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--force-video", action="store_true", help="ignore video checkpoints")


def _video_overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    if args.vertical_only:
        o["formats"] = ["vertical"]
    elif args.vertical:
        o["formats"] = ["landscape", "vertical"]
    captions: dict = {}
    if args.captions:
        captions["mode"] = args.captions
        if args.captions == "off":
            captions["enabled"] = False
    if args.no_highlight:
        captions["highlight"] = False
    if captions:
        o["captions"] = captions
    if args.no_hud:
        o["hud"] = {"enabled": False}
    if args.no_cards:
        o["cards"] = {"enabled": False}
    if args.no_pexels:
        o.setdefault("providers", {})["pexels"] = {"enabled": False}
    if args.no_ai:
        o.setdefault("providers", {})["ai"] = {"enabled": False}
    if args.grade:
        o["grade"] = {"preset": args.grade}
    if args.transition:
        o["transition"] = {"kind": args.transition}
    encoder = {k: v for k, v in (("preset", args.preset), ("crf", args.crf)) if v is not None}
    if encoder:
        o["encoder"] = encoder
    if args.video_workers:
        o["workers"] = args.video_workers
    if args.no_preview:
        o["preview"] = {"enabled": False}
    return o


def _project_dir(value: str, projects_dir: Path) -> Path:
    path = Path(value)
    if path.is_dir() or len(path.parts) > 1:
        return path
    return projects_dir / value


def _run_video(project_dir: Path, args: argparse.Namespace) -> int:
    from docuforge.core.env import load_dotenv
    from docuforge.video import TimelineError, VideoEngine, VideoError, load_video_config_file

    loaded = load_dotenv()
    if loaded:
        log.info("Loaded %d variable(s) from .env: %s", len(loaded), ", ".join(loaded))
    try:
        overrides = [load_video_config_file(args.video_config), _video_overrides(args)]
        engine = VideoEngine(project_dir, overrides, script_path=args.video_script, visuals_dirs=args.visuals)
        result = engine.run(force=args.force_video)
    except (TimelineError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 2
    except VideoError as exc:
        log.error("%s", exc)
        return 1
    fmt_reports = result.report.get("formats", {})
    print(json.dumps({
        "videos": {k: str(v) for k, v in result.outputs.items()},
        "previews": {k: str(v) for k, v in result.previews.items()},
        "report": str(result.report_path),
        "duration_seconds": round(result.duration, 3),
        "checks": {fmt: {c["name"]: c["ok"] for c in r.get("checks", [])} for fmt, r in fmt_reports.items()},
        "degradations": result.degradations,
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_video_build(args: argparse.Namespace) -> int:
    return _run_video(_project_dir(args.project, args.projects_dir), args)


def _cmd_video_check(args: argparse.Namespace) -> int:
    from fractions import Fraction

    from docuforge.audio.voiceover import video_rate
    from docuforge.core.ffmpeg import FFmpegError, probe_json
    from docuforge.video.qa import check_video, probe_video

    audio = args.audio or args.file.parent / "master_audio.wav"
    try:
        p = probe_video(args.file)
        if audio.is_file():
            stream = probe_json(audio, "-select_streams", "a:0", "-show_entries", "stream=duration_ts,sample_rate")
            stream = stream["streams"][0]
            sr, samples = int(stream["sample_rate"]), int(stream["duration_ts"])
            duration = samples / sr
        else:
            sr, duration = int(p["audio"].get("sample_rate") or 48000), float(p["audio"].get("duration") or 0)
        fps = video_rate(args.fps)
        frames = int(p["video"].get("nb_frames") or round(float(p["video"].get("duration") or 0) * fps))
        checks, stats = check_video(args.file, width=int(p["video"].get("width") or 0),
                                    height=int(p["video"].get("height") or 0), fps=Fraction(fps),
                                    total_frames=frames, audio_duration=duration, sample_rate=sr)
    except (FFmpegError, KeyError, IndexError, ValueError) as exc:
        log.error("%s", exc)
        return 1
    print(json.dumps({"file": str(args.file), "master_audio": str(audio) if audio.is_file() else None,
                      "checks": [c.to_dict() for c in checks], "probe": stats}, ensure_ascii=False, indent=2))
    return 0 if all(c.ok or not c.fatal for c in checks) else 1


def _cmd_video_providers(_args: argparse.Namespace) -> int:
    from docuforge.core.env import load_dotenv
    from docuforge.video.providers import create_visual_provider, visual_provider_names

    load_dotenv()
    for name in visual_provider_names():
        provider = create_visual_provider(name)
        ok, reason = provider.available()
        detail = reason or (provider.describe() if hasattr(provider, "describe") else "")
        print(f"{name:11} {'available' if ok else 'unavailable'}{f'  ({detail})' if detail else ''}")
    return 0


def _cmd_video_image(args: argparse.Namespace) -> int:
    from docuforge.audio.script import ScriptError, load_script
    from docuforge.core.env import load_dotenv
    from docuforge.core.fsutil import atomic_write_json, read_json
    from docuforge.video.config import build_video_config
    from docuforge.video.images import generate_scene_images

    load_dotenv()
    project_dir = _project_dir(args.project, args.projects_dir)
    script_path = project_dir / "script.json"
    try:
        script = load_script(script_path)
    except ScriptError as exc:
        log.error("%s", exc)
        return 2
    scene = next((s for s in script.scenes if s.id == args.scene), None)
    if scene is None:
        log.error("No scene '%s' in %s", args.scene, script_path)
        return 2
    if args.prompt:
        data = read_json(script_path)
        for raw in data["scenes"]:
            if raw.get("id") == args.scene:
                raw["visual_prompt"] = args.prompt.strip()
        atomic_write_json(script_path, data)
        scene = next(s for s in load_script(script_path).scenes if s.id == args.scene)
    cfg = build_video_config({"providers": {"ai": {"backend": args.backend}}} if args.backend else None)
    result = generate_scene_images(project_dir, scene, cfg, regenerate=args.new)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["images"] else 1


def _cmd_web(args: argparse.Namespace) -> int:
    try:
        from docuforge.web.server import serve
    except ImportError as exc:
        log.error("The web dashboard needs FastAPI and Uvicorn: pip install -r requirements.txt (%s)", exc)
        return 2
    return serve(args.host, args.port, args.projects_dir, args.token)


def _cmd_full_build(args: argparse.Namespace) -> int:
    from docuforge.audio import AudioEngine, EngineError, ScriptError, build_config, load_script
    from docuforge.audio.config import load_config_file

    try:
        script = load_script(args.script)
        cfg = build_config(load_config_file(args.audio_config), script.audio_overrides,
                           {"whisper": {"enabled": False}} if args.no_whisper else {},
                           {"voiceover": str(args.voiceover)} if args.voiceover else {})
    except (ScriptError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 2
    project_dir = args.projects_dir / (args.project or args.script.stem)
    try:
        AudioEngine(project_dir, cfg).run(script)
    except EngineError as exc:
        log.error("%s", exc)
        return 1
    if args.video_script is None:
        args.video_script = args.script
    return _run_video(project_dir, args)


def _cli_overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    voice = {k: v for k, v in (("provider", args.provider), ("voice", args.voice), ("rate", args.rate)) if v is not None}
    if voice:
        o["voice"] = voice
    whisper: dict = {}
    if args.whisper_model:
        whisper["model"] = args.whisper_model
    if args.no_whisper:
        whisper["enabled"] = False
    if whisper:
        o["whisper"] = whisper
    if args.music:
        o["music"] = args.music
    if args.no_music:
        o["music"] = None
    if args.no_sfx:
        o["sfx_enabled"] = False
    if args.workers:
        o["tts_workers"] = args.workers
    if args.voiceover:
        o["voiceover"] = str(args.voiceover)
    return o


def _cmd_build(args: argparse.Namespace) -> int:
    from docuforge.audio import AudioEngine, EngineError, ScriptError, build_config, load_script
    from docuforge.audio.assets import AssetLibrary
    from docuforge.audio.config import load_config_file

    try:
        script = load_script(args.script)
        cfg = build_config(load_config_file(args.config), script.audio_overrides, _cli_overrides(args))
    except (ScriptError, ValueError, OSError) as exc:
        log.error("%s", exc)
        return 2
    project = args.project or args.script.stem
    engine = AudioEngine(args.projects_dir / project, cfg, assets=AssetLibrary(args.assets) if args.assets else None)
    try:
        result = engine.run(script, force=args.force, force_scenes=tuple(args.force_scene))
    except EngineError as exc:
        log.error("%s", exc)
        return 1
    print(json.dumps({
        "master_audio": str(result.master_path),
        "timestamps": str(result.timestamps_path),
        "report": str(result.report_path),
        "duration_seconds": round(result.duration, 3),
        "degradations": result.degradations,
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_assets(args: argparse.Namespace) -> int:
    from docuforge.audio.assets import PLACEHOLDERS, AssetLibrary

    library = AssetLibrary(args.assets) if args.assets else AssetLibrary()
    for name, path in library.generate_all(force=args.force).items():
        print(f"{PLACEHOLDERS[name].kind:5}  {name:10}  {path}  - {PLACEHOLDERS[name].description}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from docuforge.core.ffmpeg import FFmpegError, measure_loudness, probe_audio

    try:
        info = probe_audio(args.file)
        loud = measure_loudness(args.file)
    except FFmpegError as exc:
        log.error("%s", exc)
        return 1
    print(json.dumps({"probe": info.to_dict(), "loudness": loud.to_dict()}, ensure_ascii=False, indent=2))
    return 0


def _cmd_providers(_args: argparse.Namespace) -> int:
    from docuforge.audio.tts import available_providers

    print("\n".join(available_providers()))
    print("external  (a ready-made narration file: --voiceover FILE)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    setup_console_logging(args.verbose)
    handlers = {
        ("audio", "build"): _cmd_build, ("audio", "assets"): _cmd_assets, ("audio", "check"): _cmd_check,
        ("audio", "providers"): _cmd_providers, ("video", "build"): _cmd_video_build,
        ("video", "check"): _cmd_video_check, ("video", "providers"): _cmd_video_providers,
        ("video", "image"): _cmd_video_image, ("web", None): _cmd_web,
        ("build", None): _cmd_full_build,
    }
    try:
        return handlers[(args.group, getattr(args, "command", None))](args)
    except KeyboardInterrupt:
        log.error("Interrupted. Finished scenes/segments are checkpointed; re-run to resume.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
