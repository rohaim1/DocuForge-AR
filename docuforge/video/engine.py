"""VideoEngine: Phase 1 outputs in, ``final_video.mp4`` (+ vertical, preview, captions) out.

1. Timeline       timestamps.json + script visual hints -> frame-exact scenes
2. Visuals        local files -> Pexels (optional) -> procedural, per scene
3. Overlays       captions / cards / HUD as one ASS document per format
4. Segments       one checkpointed H.264 segment per scene, rendered in parallel
5. Assembly       stream-copy concat + AAC master audio, faststart MP4
6. QA             ffprobe/ffmpeg checks against master_audio.wav  -> video_report.json
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from docuforge import __version__
from docuforge.audio.state import StateStore, utc_now
from docuforge.core.ffmpeg import FFmpegError, ffmpeg_bin, ffmpeg_version, probe_json
from docuforge.core.fsutil import atomic_write_json, read_json, sha256_file
from docuforge.core.logging_setup import attach_project_logs, detach_handlers

from .assemble import assemble, make_preview
from .config import VideoConfig, build_video_config
from .motion import SourceError
from .overlays import OverlayBuilder, shot_labels, write_srt
from .providers import ProceduralProvider, ProviderContext, Shot, VisualProvider, create_visual_provider
from .qa import check_video
from .render import (Compositor, RenderContext, Segment, copy_if_changed, encode_segment, h264_encoder,
                     has_filter, plan_track, segment_fingerprint)
from .timeline import VideoTimeline, load_timeline, script_video_section

log = logging.getLogger(__name__)

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
OUTPUT_NAMES = {"landscape": "final_video.mp4", "vertical": "final_video_vertical.mp4"}
PREVIEW_NAMES = {"landscape": "preview.mp4", "vertical": "preview_vertical.mp4"}


class VideoError(RuntimeError):
    """The video could not be produced (message says why and what to do)."""


@dataclass
class VideoResult:
    project_dir: Path
    outputs: dict[str, Path]
    previews: dict[str, Path]
    report_path: Path
    duration: float
    degradations: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)


def default_assets_root() -> Path:
    from docuforge.audio.assets import _default_root

    return _default_root()


class VideoEngine:
    def __init__(self, project_dir: Path, overrides: list[dict] | None = None, *, script_path: Path | None = None,
                 visuals_dirs: list[Path] | None = None, assets_root: Path | None = None,
                 providers: list[VisualProvider] | None = None, font_dir: Path | None = None):
        self.project_dir = Path(project_dir)
        self.overrides = [o for o in (overrides or []) if o]
        self.script_path = Path(script_path) if script_path else None
        self.visuals_dirs = [Path(d) for d in visuals_dirs or []]
        self.assets_root = Path(assets_root) if assets_root else default_assets_root()
        self._providers = providers
        self.font_dir = Path(font_dir) if font_dir else FONT_DIR
        self.output_dir = self.project_dir / "output"
        self.work_root = self.project_dir / "work" / "video"
        self.cfg: VideoConfig | None = None

    # ------------------------------------------------------------------ public
    def run(self, *, force: bool = False) -> VideoResult:
        handlers = attach_project_logs(self.project_dir / "logs")
        started = time.monotonic()
        degradations: list[str] = []
        stages: dict[str, float] = {}
        try:
            log.info("DocuForge-AR %s | video engine | project '%s'", __version__, self.project_dir.name)
            cfg = self.cfg = build_video_config(script_video_section(self.project_dir, self.script_path),
                                                *self.overrides)
            t = time.monotonic()
            tl, warnings = load_timeline(self.project_dir, cfg.fps, self.script_path)
            for w in warnings:
                log.warning("%s", w)
            degradations += [w for w in warnings if "not a whole number of frames" in w]
            log.info("Timeline: %d scenes, %.3fs = %d frames @ %s fps (audio %d samples @ %d Hz, %s)",
                     len(tl.scenes), tl.duration, tl.total_frames, tl.fps, tl.samples, tl.sample_rate,
                     "frame-aligned" if tl.frame_aligned else "NOT frame-aligned")
            self._preflight()
            stages["timeline"] = time.monotonic() - t

            t = time.monotonic()
            shots, providers_info = self._resolve_visuals(tl, cfg, degradations)
            stages["visuals"] = time.monotonic() - t

            state = StateStore(self.project_dir / "video_state.json", sections=("segments",))
            outputs: dict[str, Path] = {}
            previews: dict[str, Path] = {}
            format_reports: dict[str, dict] = {}
            all_checks = []
            for fmt in cfg.formats:
                t = time.monotonic()
                out, fmt_report, checks = self._render_format(fmt, tl, cfg, shots, state, force, degradations)
                outputs[fmt] = out
                format_reports[fmt] = fmt_report
                all_checks += [(fmt, c) for c in checks]
                stages[f"render_{fmt}"] = time.monotonic() - t
                if cfg.preview.enabled:
                    t = time.monotonic()
                    try:
                        target = Fraction(tl.total_frames) / tl.fps * tl.sample_rate
                        previews[fmt] = make_preview(
                            out, self.output_dir / PREVIEW_NAMES[fmt], cfg, fmt, audio_path=tl.audio_path,
                            samples=int(target) if target.denominator == 1 else None,
                            sample_rate=tl.sample_rate, fps=tl.fps)
                    except FFmpegError as exc:
                        degradations.append(f"{fmt} preview failed: {str(exc).splitlines()[0]}")
                        log.error("Preview failed: %s", exc)
                    stages[f"preview_{fmt}"] = time.monotonic() - t

            credits = [s.credit for scene_shots in shots.values() for s in scene_shots if s.credit]
            if credits:
                atomic_write_json(self.output_dir / "visual_credits.json", credits)
            fatal = [(f, c) for f, c in all_checks if not c.ok and c.fatal]
            report = {
                "status": "ok" if not fatal else "failed_validation",
                "docuforge_version": __version__,
                "finished_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "stage_seconds": {k: round(v, 2) for k, v in stages.items()},
                "ffmpeg": {"path": ffmpeg_bin(), "version": ffmpeg_version()},
                "audio": {"path": str(tl.audio_path), "duration": tl.duration, "samples": tl.samples,
                          "sample_rate": tl.sample_rate, "frame_aligned": tl.frame_aligned},
                "timeline": {"fps": str(tl.fps), "total_frames": tl.total_frames,
                             "scenes": [{"id": s.id, "frames": [s.frame_start, s.frame_end],
                                         "seconds": [round(s.segment_start, 3), round(s.segment_end, 3)],
                                         "shots": [sh.to_dict() for sh in shots[s.id]],
                                         "cards": len(s.visual.cards)} for s in tl.scenes]},
                "providers": providers_info,
                "formats": format_reports,
                "previews": {k: str(v) for k, v in previews.items()},
                "credits": credits,
                "warnings": warnings,
                "degradations": degradations,
                "config": cfg.to_dict(),
            }
            report_path = self.output_dir / "video_report.json"
            atomic_write_json(report_path, report)
            state.add_run({"at": utc_now(), "status": report["status"], "formats": list(outputs),
                           "elapsed": report["elapsed_seconds"], "degradations": len(degradations)})
            for fmt, c in all_checks:
                log.info("QA %-9s %-22s %s  %s", fmt, c.name, "PASS" if c.ok else ("FAIL" if c.fatal else "WARN"),
                         c.detail)
            if fatal:
                raise VideoError("Video failed validation: " + "; ".join(f"{f}/{c.name}: {c.detail}" for f, c in fatal))
            log.info("Done in %.1fs -> %s", time.monotonic() - started, ", ".join(str(p) for p in outputs.values()))
            if degradations:
                log.warning("Finished with %d degradation(s); see video_report.json", len(degradations))
            return VideoResult(self.project_dir, outputs, previews, report_path, tl.duration, degradations, report)
        except Exception:
            log.exception("Video engine run failed")
            raise
        finally:
            detach_handlers(handlers)

    # ------------------------------------------------------------------ stages
    def _preflight(self) -> None:
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        leftovers = [*self.work_root.rglob("*.part.mp4"), *self.work_root.rglob("*.part.png"),
                     *self.output_dir.glob("*.tmp*.mp4")]
        for leftover in leftovers:
            try:
                leftover.unlink()
                log.debug("removed leftover %s", leftover)
            except OSError:
                pass
        h264_encoder(self.cfg.encoder.codec)  # fail early with a clear message

    def _provider_instances(self, cfg: VideoConfig) -> list[VisualProvider]:
        if self._providers is not None:
            return list(self._providers)
        instances = []
        for name in cfg.providers.order:
            try:
                instances.append(create_visual_provider(name))
            except KeyError as exc:
                log.warning("%s", exc)
        return instances

    def _resolve_visuals(self, tl: VideoTimeline, cfg: VideoConfig, degradations: list[str]):
        providers = self._provider_instances(cfg)
        info = {}
        for p in providers:
            ok, reason = p.available()
            info[p.name] = {"available": ok, "reason": reason}
            log.info("Visual provider %-10s %s%s", p.name, "available" if ok else "unavailable",
                     f" ({reason})" if reason else "")
        base_dirs = [d for d in (self.script_path.parent if self.script_path else None, Path.cwd(),
                                 self.project_dir) if d]
        search = [*self.visuals_dirs, *(Path(d) for d in cfg.providers.visuals_dirs),
                  self.project_dir / "visuals", self.assets_root / "visuals"]
        from .images import load_salts
        ctx = ProviderContext(cfg=cfg, project_dir=self.project_dir, search_dirs=search, base_dirs=base_dirs,
                              cache_dir=self.project_dir / "cache", degradations=degradations,
                              seed_salt=load_salts(self.project_dir))
        shots: dict[str, list[Shot]] = {}
        for scene in tl.scenes:
            chosen = self._scene_shots(scene, providers, ctx, cfg, degradations)
            forced = scene.visual.provider
            if forced and not chosen and forced != "procedural":
                degradations.append(f"[{scene.id}] forced provider '{forced}' returned nothing; procedural used")
            shots[scene.id] = chosen or [procedural_shot(scene)]
            log.info("[%s] visual: %s", scene.id, ", ".join(
                f"{s.kind}:{s.path.name if s.path else s.style} ({s.origin})" for s in shots[scene.id]))
        return shots, info

    @staticmethod
    def _scene_shots(scene, providers: list[VisualProvider], ctx: ProviderContext, cfg: VideoConfig,
                     degradations: list[str]) -> list[Shot]:
        """Your own files win outright. Otherwise generated images and stock footage share the
        scene's shot budget (about one shot per ``shot_seconds``), each later source that wants
        the scene keeping at least one slot, so a scene can open on its AI illustration and cut
        to real B-roll. Procedural plates are used only when nothing else delivered."""
        seconds = scene.segment_end - scene.segment_start
        budget = max(1, min(int(cfg.providers.max_shots), int(seconds // float(cfg.providers.shot_seconds))))
        forced = scene.visual.provider
        candidates = [p for p in providers if (not forced or p.name == forced) and p.available()[0]]
        chosen: list[Shot] = []

        def ask(p: VisualProvider, slots: int) -> list[Shot]:
            ctx.budget = slots
            try:
                return p.find(scene, ctx) or []
            except Exception as exc:  # a provider bug must never stop the render
                degradations.append(f"[{scene.id}] provider {p.name} failed: {exc}")
                log.exception("[%s] provider %s failed", scene.id, p.name)
                return []
            finally:
                ctx.budget = 0

        for i, p in enumerate(candidates):
            if p.name in SHARED_PROVIDERS:
                later = [q for q in candidates[i + 1:] if q.name in SHARED_PROVIDERS and q.wants(scene, ctx)]
                slots = budget - len(chosen)
                if slots <= 0:
                    break
                chosen += ask(p, max(1, slots - len(later)))[:slots]
                continue
            if chosen:
                break                    # exclusive sources (local, procedural, custom) never mix in
            got = ask(p, budget)
            if got:
                return got
        return chosen

    def _render_format(self, fmt: str, tl: VideoTimeline, cfg: VideoConfig, shots: dict[str, list[Shot]],
                       state: StateStore, force: bool, degradations: list[str]):
        W, H = cfg.size(fmt)
        fmt_dir = self.work_root / fmt
        fmt_dir.mkdir(parents=True, exist_ok=True)
        fonts = self.work_root / "fonts"
        for font in sorted(self.font_dir.glob("*.ttf")) + sorted(self.font_dir.glob("*.otf")):
            copy_if_changed(font, fonts / font.name)
        lut_name = lut_sha = None
        if cfg.grade.lut:
            lut = Path(cfg.grade.lut)
            if lut.is_file() and has_filter("lut3d"):
                copy_if_changed(lut, self.work_root / "grade.cube")
                lut_name, lut_sha = "grade.cube", sha256_file(lut)
            else:
                degradations.append(f"LUT {cfg.grade.lut} not usable (missing file or lut3d filter); skipped")

        use_overlay = has_filter("ass")
        if not use_overlay:
            degradations.append("FFmpeg has no 'ass' filter (libass): captions, cards and HUD skipped")
        codec = h264_encoder(cfg.encoder.codec)
        if codec != cfg.encoder.codec:
            degradations.append(f"{cfg.encoder.codec} unavailable; encoded with {codec}")

        shots = {k: list(v) for k, v in shots.items()}
        rendered = reused = 0
        speeds: list[float] = []
        for attempt in range(4):
            procedural = {sid: s[0].style for sid, s in shots.items() if s and s[0].kind == "procedural"}
            entries = plan_track(tl, shots, cfg)
            overlay = OverlayBuilder(tl, cfg, fmt, procedural, shot_labels(entries, tl, cfg)).build()
            overlay_rel = None
            if use_overlay:
                (fmt_dir / "overlay.ass").write_text(overlay.document(), encoding="utf-8")
                overlay_rel = f"{fmt}/overlay.ass"
            ctx = RenderContext(cfg=cfg, fmt=fmt, canvas=(W, H), fps=tl.fps, plate_dir=self.work_root / "plates")
            segments = []
            for i, scene in enumerate(tl.scenes):
                seg = Segment(i, scene.id, scene.frame_start, scene.frame_end, fmt_dir / "segments" / f"seg_{i:04d}.mp4",
                              first=i == 0, last=i + 1 == len(tl.scenes))
                digest = overlay.digest(tl.seconds(seg.g0), tl.seconds(seg.g1)) if overlay_rel else None
                seg.fingerprint = segment_fingerprint(seg, entries, ctx, digest, lut_sha, codec)
                segments.append(seg)
            todo = [s for s in segments if force or not self._segment_ok(state, fmt, s)]
            reused += len(segments) - len(todo)
            if todo:
                log.info("[%s] rendering %d/%d scene segment(s) at %dx%d (%d worker(s))",
                         fmt, len(todo), len(segments), W, H, min(cfg.workers, len(todo)))
            failure = None
            with ThreadPoolExecutor(max_workers=min(cfg.workers, max(1, len(todo))),
                                    thread_name_prefix=f"render-{fmt}") as pool:
                futures = {pool.submit(self._render_segment, seg, entries, ctx, overlay_rel, lut_name, codec): seg
                           for seg in todo}
                for fut in as_completed(futures):
                    seg = futures[fut]
                    try:
                        speed = fut.result()
                    except (SourceError, FFmpegError) as exc:
                        failure = failure or (seg, exc)
                        continue
                    speeds.append(speed)
                    rendered += 1
                    state.put("segments", f"{fmt}:{seg.index}", {
                        "fingerprint": seg.fingerprint, "file": seg.path.name, "frames": seg.frames,
                        "size": seg.path.stat().st_size, "scene": seg.scene_id})
                    log.info("[%s] scene %s: %d frames encoded (%.1f fps)", fmt, seg.scene_id, seg.frames, speed)
            if failure is None:
                break
            seg, exc = failure
            if isinstance(exc, SourceError):
                bad = str(exc).split(":", 1)[0]
                scene_id = bad.split("#", 1)[0]
                scene = next((s for s in tl.scenes if s.id == scene_id), None)
                if scene is None or shots.get(scene_id, [None])[0].kind == "procedural":
                    raise VideoError(f"Rendering scene {seg.scene_id} ({fmt}) failed: {exc}") from exc
                degradations.append(f"[{scene_id}] visual failed while rendering ({exc}); procedural background used")
                log.error("[%s] visual failed while rendering: %s -> procedural fallback", scene_id, exc)
                shots[scene_id] = [procedural_shot(scene)]
            elif overlay_rel and ("ass" in str(exc).lower() or "subtitle" in str(exc).lower()) and use_overlay:
                degradations.append(f"[{fmt}] overlay rendering failed; captions/cards/HUD skipped: "
                                    f"{str(exc).splitlines()[0]}")
                log.error("Overlay rendering failed, retrying without overlays: %s", exc)
                use_overlay = False
            else:
                raise VideoError(f"Rendering scene {seg.scene_id} ({fmt}) failed: {exc}") from exc
        else:
            raise VideoError(f"Rendering {fmt} kept failing; see logs/errors.log")

        if fmt == cfg.formats[0] and cfg.captions.export_srt and overlay.captions:
            write_srt(overlay.captions, self.output_dir / "captions.srt")
            if overlay_rel:
                copy_if_changed(fmt_dir / "overlay.ass", self.output_dir / "captions.ass")

        out = self.output_dir / OUTPUT_NAMES[fmt]
        seg_paths = [s.path for s in segments]
        common = dict(total_frames=tl.total_frames, fps=tl.fps, samples=tl.samples, sample_rate=tl.sample_rate,
                      title=tl.title)
        assemble(seg_paths, fmt_dir / "segments.ffconcat", tl.audio_path, out, cfg, **common)
        qa_args = dict(width=W, height=H, fps=tl.fps, total_frames=tl.total_frames, audio_duration=tl.duration,
                       sample_rate=tl.sample_rate, fade_in=cfg.transition.fade_in, fade_out=cfg.transition.fade_out,
                       exact_master=tl.frame_aligned)
        checks, stats = check_video(out, **qa_args)
        mode = "stream copy"
        if any(not c.ok and c.fatal and c.name in ("frame_count", "full_decode", "video_duration") for c in checks):
            log.warning("[%s] stream-copy assembly failed QA; re-encoding the concatenation", fmt)
            degradations.append(f"[{fmt}] concat stream copy failed QA; final re-encode used")
            assemble(seg_paths, fmt_dir / "segments.ffconcat", tl.audio_path, out, cfg, reencode=codec,
                     size=(W, H), **common)
            checks, stats = check_video(out, **qa_args)
            mode = "re-encode"
        report = {
            "file": str(out), "size": [W, H], "segments": {"total": len(segments), "rendered": rendered,
                                                          "from_checkpoint": reused},
            "render_fps": round(sum(speeds) / len(speeds), 1) if speeds else None,
            "assembly": mode, "encoder": codec, "overlays": bool(overlay_rel),
            "captions": len(overlay.captions), "overlay_events": len(overlay.events),
            "probe": stats, "checks": [c.to_dict() for c in checks],
        }
        return out, report, checks

    def _segment_ok(self, state: StateStore, fmt: str, seg: Segment) -> bool:
        record = state.get("segments", f"{fmt}:{seg.index}")
        if not record or record.get("fingerprint") != seg.fingerprint or not seg.path.is_file():
            return False
        if seg.path.stat().st_size != record.get("size"):
            log.warning("[%s] segment %s changed on disk; re-rendering", fmt, seg.path.name)
            return False
        try:
            info = probe_json(seg.path, "-select_streams", "v:0", "-show_entries", "stream=nb_frames")
            frames = int((info.get("streams") or [{}])[0].get("nb_frames") or 0)
        except FFmpegError:
            frames = -1
        if frames != seg.frames:
            log.warning("[%s] segment %s is damaged (%d frames); re-rendering", fmt, seg.path.name, frames)
            return False
        return True

    @staticmethod
    def _render_segment(seg: Segment, entries, ctx: RenderContext, overlay_rel, lut_name, codec) -> float:
        compositor = Compositor(entries, ctx)
        return encode_segment(seg, compositor.frames(seg.g0, seg.g1), ctx, ctx.plate_dir.parent,
                              overlay_rel, lut_name, codec)


SHARED_PROVIDERS = ("ai", "pexels")   # generated images and stock footage can share a scene


def procedural_shot(scene) -> Shot:
    return ProceduralProvider().find(scene, None)[0]


def load_report(project_dir: Path) -> dict | None:
    path = Path(project_dir) / "output" / "video_report.json"
    return read_json(path) if path.is_file() else None
