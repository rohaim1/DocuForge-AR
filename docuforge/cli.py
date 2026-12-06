"""Command line interface.

    python -m docuforge audio build examples/demo_script.json
    python -m docuforge audio build my_script.json --project ep01 --whisper-model medium
    python -m docuforge audio assets            # (re)generate placeholder music & SFX
    python -m docuforge audio check FILE.wav    # integrity + loudness report for any file
    python -m docuforge audio providers         # registered TTS providers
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
    build.add_argument("--provider", help="TTS provider (default: edge)")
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
    return parser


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
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    setup_console_logging(args.verbose)
    handlers = {"build": _cmd_build, "assets": _cmd_assets, "check": _cmd_check, "providers": _cmd_providers}
    try:
        return handlers[args.command](args)
    except KeyboardInterrupt:
        log.error("Interrupted. Finished scenes are checkpointed; re-run to resume.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
